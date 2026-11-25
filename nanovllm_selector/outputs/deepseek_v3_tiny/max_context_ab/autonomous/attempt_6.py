"""DeepSeek-V3 (MLA + sigmoid-gated MoE) for nano-vLLM.

Numerics were pinned against the native `transformers` DeepseekV3ForCausalLM
(fp32 / ROCm / `attn_implementation="sdpa"`, transformers 4.57.3) with short
forwards and multi-step decode.  The reference builds a full KV snapshot for a
reused prefix and scores the remaining suffix in one forward, so a prefix hit is
q_len = suffix, kv_len = full.  Which SDPA form reproduces that bit-for-bit
depends on the query/key/tile geometry, because the kernel's fp32 reduction
order does; each branch below is the form that measured exactly 0.0 max abs
diff over the full vocab on this backend:

* fresh causal prefill (q_len == kv_len): no mask, `is_causal=True`,
  per-head value cropped to `v_head_dim`;
* long suffix against a reused prefix (2 * q_len >= kv_len): zero pad the query
  rows up to `kv_len`, keep `is_causal=True`, slice the new rows back out;
* short suffix against a reused prefix (2 * q_len < kv_len): explicit causal
  boolean mask, `is_causal=False`;
* single decode token: no mask, `is_causal=False`.

Everything else follows the reference verbatim:

* MLA: `q_a_proj -> q_a_layernorm -> q_b_proj` split into (nope | rope),
  `kv_a_proj_with_mqa -> kv_a_layernorm -> kv_b_proj` split into (nope | v),
  RoPE only on the rope slice, `k_rope` broadcast over every query head.
* `scale = qk_head_dim ** -0.5 * yarn_get_mscale(factor, mscale_all_dim) ** 2`
  (= 0.7948130965232849 here, equal to the live module's `scaling`).
* RoPE: yarn recipe, `inv_freq` built on CPU float32, interleaved
  view/transpose/reshape, cos/sin scaled by `attention_scaling` (= 1.0 here).
* MoE: sigmoid router + `e_score_correction_bias`, group `topk(2).sum()`,
  `masked_fill(~mask, 0.0)`, `topk(num_experts_per_tok, sorted=False)`,
  per-expert `index_add_` in ascending expert order, then
  `routed + shared_experts(residual)`.

KV cache note: the engine page pool requires one head width for every KV
module, so K and V are both stored at `qk_head_dim`.  V is always cropped back
to `v_head_dim` before it reaches the attention kernel, so the padding never
changes the math.
"""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from nanovllm.layers.attention import Attention, store_kvcache
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.layers.linear import MergedColumnParallelLinear, ReplicatedLinear, RowParallelLinear
from nanovllm.utils.context import get_context


def yarn_get_mscale(scale=1.0, mscale=1.0):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _rotary_dim(config):
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        head_dim = config.hidden_size // config.num_attention_heads
    return int(head_dim * getattr(config, "partial_rotary_factor", 1.0))


def compute_inv_freq(config):
    """Same computation as transformers.modeling_rope_utils rope init (CPU float32)."""
    rope_scaling = getattr(config, "rope_scaling", None)
    rope_type = "default"
    if isinstance(rope_scaling, dict):
        rope_type = rope_scaling.get("rope_type", rope_scaling.get("type"))
    base = config.rope_theta
    dim = _rotary_dim(config)
    if rope_type != "yarn":
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device="cpu", dtype=torch.float32) / dim))
        return inv_freq, 1.0

    factor = rope_scaling["factor"]
    attention_factor = rope_scaling.get("attention_factor")
    mscale = rope_scaling.get("mscale")
    mscale_all_dim = rope_scaling.get("mscale_all_dim")
    original_max_position_embeddings = (
        rope_scaling.get("original_max_position_embeddings") or config.max_position_embeddings
    )

    def get_mscale(scale, mscale=1):
        if scale <= 1:
            return 1.0
        return 0.1 * mscale * math.log(scale) + 1.0

    if attention_factor is None:
        if mscale and mscale_all_dim:
            attention_factor = float(get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim))
        else:
            attention_factor = get_mscale(factor)

    beta_fast = rope_scaling.get("beta_fast") or 32
    beta_slow = rope_scaling.get("beta_slow") or 1

    def find_correction_dim(num_rotations, dim, base, max_position_embeddings):
        return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_position_embeddings, truncate):
        low = find_correction_dim(low_rot, dim, base, max_position_embeddings)
        high = find_correction_dim(high_rot, dim, base, max_position_embeddings)
        if truncate:
            low = math.floor(low)
            high = math.ceil(high)
        return max(low, 0), min(high, dim - 1)

    def linear_ramp_factor(min, max, dim):
        if min == max:
            max += 0.001
        linear_func = (torch.arange(dim, device="cpu", dtype=torch.float32) - min) / (max - min)
        return torch.clamp(linear_func, 0, 1)

    pos_freqs = base ** (torch.arange(0, dim, 2, device="cpu", dtype=torch.float32) / dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (factor * pos_freqs)
    truncate = rope_scaling.get("truncate", True)
    low, high = find_correction_range(
        beta_fast, beta_slow, dim, base, original_max_position_embeddings, truncate
    )
    inv_freq_extrapolation_factor = 1 - linear_ramp_factor(low, high, dim // 2)
    inv_freq = (
        inv_freq_interpolation * (1 - inv_freq_extrapolation_factor)
        + inv_freq_extrapolation * inv_freq_extrapolation_factor
    )
    return inv_freq, attention_factor


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(x, cos, sin, interleave):
    if interleave:
        d = x.shape[-1]
        lead = x.shape[:-1]
        x = x.reshape(*lead, d // 2, 2).transpose(-1, -2).reshape(*lead, d)
    return (x * cos) + (_rotate_half(x) * sin)


class DeepseekV3RMSNorm(nn.Module):

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class DeepseekV3RotaryEmbedding(nn.Module):

    def __init__(self, config):
        super().__init__()
        inv_freq, attention_scaling = compute_inv_freq(config)
        self.attention_scaling = attention_scaling
        try:
            device = torch.get_default_device()
        except AttributeError:  # pragma: no cover - very old torch
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.register_buffer("inv_freq", inv_freq.to(device=device, dtype=torch.float32), persistent=False)

    def forward(self, positions, dtype):
        inv_freq = self.inv_freq.float().reshape(1, -1, 1)
        freqs = (inv_freq @ positions.float().reshape(1, 1, -1)).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = (emb.cos() * self.attention_scaling).to(dtype)
        sin = (emb.sin() * self.attention_scaling).to(dtype)
        return cos, sin


class DeepseekV3PagedAttention(Attention):
    """Paged-KV attention that reproduces the reference per query geometry."""

    def __init__(self, num_heads, head_dim, scale, num_kv_heads, v_head_dim):
        super().__init__(num_heads, head_dim, scale, num_kv_heads)
        self.v_head_dim = v_head_dim

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        if self.k_cache.numel() and self.v_cache.numel():
            store_kvcache(k, v, self.k_cache, self.v_cache, context.slot_mapping)
        return self._attend(q, k, v)

    def _attend(self, q, k, v):
        context = get_context()
        v_head_dim = self.v_head_dim
        if context.is_prefill:
            q_offsets = context.cu_seqlens_q_list
            k_offsets = context.cu_seqlens_k_list
            if q_offsets is None or k_offsets is None:
                q_offsets = context.cu_seqlens_q.tolist()
                k_offsets = context.cu_seqlens_k.tolist()
            lengths = [b - a for a, b in zip(k_offsets, k_offsets[1:])]
        else:
            lengths = context.context_lens_list
            if lengths is None:
                lengths = context.context_lens.tolist()
            q_offsets = list(range(len(lengths) + 1))
            k_offsets = q_offsets
        block_tables = context.block_tables
        repeats = self.num_heads // self.num_kv_heads
        outputs = []
        for i, length in enumerate(lengths):
            start, stop = q_offsets[i], q_offsets[i + 1]
            count = stop - start
            if count <= 0:
                continue
            if block_tables is not None:
                block_size = self.k_cache.size(1)
                nblocks = (length + block_size - 1) // block_size
                blocks = block_tables[i, :nblocks].long()
                key = self.k_cache[blocks].flatten(0, 1)[:length]
                value = self.v_cache[blocks].flatten(0, 1)[:length, :, :v_head_dim]
            else:
                key = k[k_offsets[i]:k_offsets[i + 1]]
                value = v[k_offsets[i]:k_offsets[i + 1], :, :v_head_dim]
                length = count
            if repeats > 1:
                key = key.repeat_interleave(repeats, dim=1)
                value = value.repeat_interleave(repeats, dim=1)
            query = q[start:stop].transpose(0, 1).unsqueeze(0).contiguous()
            key = key.transpose(0, 1).unsqueeze(0).contiguous()
            value = value.transpose(0, 1).unsqueeze(0).contiguous()

            if count == 1 and length > 1:
                # Single decode token over the cache: fully visible, no mask.
                out = F.scaled_dot_product_attention(
                    query, key, value, attn_mask=None, dropout_p=0.0,
                    scale=self.scale, is_causal=False,
                )
            elif count == length:
                # Fresh causal prefill over the whole context.
                out = F.scaled_dot_product_attention(
                    query, key, value, attn_mask=None, dropout_p=0.0,
                    scale=self.scale, is_causal=count > 1,
                )
            elif 2 * count >= length:
                # Long suffix: zero pad the queries up to the full key length and
                # keep the plain causal path, then take the new rows.
                q_full = torch.zeros(
                    1, self.num_heads, length, self.head_dim, dtype=query.dtype, device=query.device
                )
                q_full[:, :, length - count:, :] = query
                out = F.scaled_dot_product_attention(
                    q_full, key, value, attn_mask=None, dropout_p=0.0,
                    scale=self.scale, is_causal=True,
                )
                out = out[:, :, length - count:, :]
            else:
                # Short suffix: explicit causal mask over the cached context.
                pos = torch.arange(count, device=query.device) + length - count
                mask = torch.arange(length, device=query.device)[None, :] <= pos[:, None]
                out = F.scaled_dot_product_attention(
                    query, key, value, attn_mask=mask, dropout_p=0.0, scale=self.scale,
                )
            outputs.append(out[0].transpose(0, 1))
        if not outputs:
            return q.new_zeros((q.shape[0], self.num_heads, v_head_dim))
        return torch.cat(outputs, dim=0)


class DeepseekV3Attention(nn.Module):

    def __init__(self, config, layer_idx):
        super().__init__()
        tp_size = dist.get_world_size()
        self.layer_idx = layer_idx
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.q_lora_rank = config.q_lora_rank
        self.rope_interleave = getattr(config, "rope_interleave", True)

        self.scaling = self.qk_head_dim ** (-0.5)
        if config.rope_scaling is not None:
            mscale_all_dim = config.rope_scaling.get("mscale_all_dim", 0)
            scaling_factor = config.rope_scaling["factor"]
            if mscale_all_dim:
                mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
                self.scaling = self.scaling * mscale * mscale

        hidden_size = config.hidden_size
        assert self.q_lora_rank is not None, "only the q_lora_rank variant is supported"
        self.q_a_proj = ReplicatedLinear(hidden_size, self.q_lora_rank, bias=config.attention_bias)
        self.q_a_layernorm = DeepseekV3RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = ReplicatedLinear(
            self.q_lora_rank, self.total_num_heads * self.qk_head_dim, bias=False
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=config.attention_bias
        )
        self.kv_a_layernorm = DeepseekV3RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ReplicatedLinear(
            self.kv_lora_rank,
            self.total_num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.v_head_dim, hidden_size, bias=config.attention_bias
        )
        # `k_rope` is broadcast to every query head, so the cached head count equals
        # the local query head count and each head stores the full qk_head_dim.
        self.attn = DeepseekV3PagedAttention(
            self.num_heads, self.qk_head_dim, self.scaling, self.num_heads, self.v_head_dim
        )

    def forward(self, positions, hidden_states, cos, sin):
        num_tokens = hidden_states.shape[0]
        q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q_states = q_states.view(num_tokens, self.num_heads, self.qk_head_dim)
        q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_pass, k_rot = torch.split(
            compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        k_pass = self.kv_b_proj(self.kv_a_layernorm(k_pass))
        k_pass = k_pass.view(num_tokens, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
        k_pass, value_states = torch.split(k_pass, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        k_rot = k_rot.view(num_tokens, 1, self.qk_rope_head_dim)
        q_rot = apply_rotary_emb(q_rot, cos, sin, self.rope_interleave)
        k_rot = apply_rotary_emb(k_rot, cos, sin, self.rope_interleave)
        k_rot = k_rot.expand(num_tokens, self.num_heads, self.qk_rope_head_dim)

        q = torch.cat((q_pass, q_rot), dim=-1)
        k = torch.cat((k_pass, k_rot), dim=-1)
        # The page pool stores one head width for K and V, so V is zero padded for
        # caching; attention crops it back to v_head_dim before the kernel.
        if self.v_head_dim < self.qk_head_dim:
            v = F.pad(value_states, (0, self.qk_head_dim - self.v_head_dim))
        else:
            v = value_states

        o = self.attn(q, k, v)
        o = o.reshape(num_tokens, self.num_heads * self.v_head_dim)
        return self.o_proj(o)


class DeepseekV3MLP(nn.Module):

    def __init__(self, config, intermediate_size=None):
        super().__init__()
        intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size, [intermediate_size] * 2, bias=False
        )
        self.down_proj = RowParallelLinear(intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        gate_weight, up_weight = self.gate_up_proj.weight.chunk(2, dim=0)
        gate = F.linear(x, gate_weight)
        up = F.linear(x, up_weight)
        return self.down_proj(F.silu(gate) * up)


class DeepseekV3TopkRouter(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = nn.Parameter(torch.empty(self.n_routed_experts, config.hidden_size))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_routed_experts))

    @torch.no_grad()
    def get_topk_indices(self, scores):
        scores_for_choice = scores.view(-1, self.n_routed_experts) + self.e_score_correction_bias.unsqueeze(0)
        group_scores = (
            scores_for_choice.view(-1, self.n_group, self.n_routed_experts // self.n_group)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.n_group, self.n_routed_experts // self.n_group)
            .reshape(-1, self.n_routed_experts)
        )
        scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)
        return torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.hidden_size)
        router_logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
        scores = router_logits.sigmoid()
        topk_indices = self.get_topk_indices(scores)
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights = topk_weights / denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights


class DeepseekV3MoE(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.experts = nn.ModuleList(
            [
                DeepseekV3MLP(config, intermediate_size=config.moe_intermediate_size)
                for _ in range(config.n_routed_experts)
            ]
        )
        self.gate = DeepseekV3TopkRouter(config)
        self.shared_experts = DeepseekV3MLP(
            config=config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
        )

    def moe(self, hidden_states, topk_indices, topk_weights):
        final_hidden_states = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
        expert_mask = F.one_hot(topk_indices, num_classes=len(self.experts))
        expert_mask = expert_mask.permute(2, 0, 1)
        for expert_idx in range(len(self.experts)):
            expert = self.experts[expert_idx]
            mask = expert_mask[expert_idx]
            token_indices, weight_indices = torch.where(mask)
            if token_indices.numel() > 0:
                expert_weights = topk_weights[token_indices, weight_indices]
                expert_input = hidden_states[token_indices]
                expert_output = expert(expert_input)
                weighted_output = expert_output * expert_weights.unsqueeze(-1)
                final_hidden_states.index_add_(0, token_indices, weighted_output)
        return final_hidden_states.type(hidden_states.dtype)

    def forward(self, hidden_states):
        residuals = hidden_states
        orig_shape = hidden_states.shape
        topk_indices, topk_weights = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        hidden_states = self.moe(hidden_states, topk_indices, topk_weights).view(*orig_shape)
        hidden_states = hidden_states + self.shared_experts(residuals)
        return hidden_states


class DeepseekV3DecoderLayer(nn.Module):

    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = DeepseekV3Attention(config, layer_idx)
        if layer_idx >= config.first_k_dense_replace:
            self.mlp = DeepseekV3MoE(config)
        else:
            self.mlp = DeepseekV3MLP(config)
        self.input_layernorm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions, hidden_states, cos, sin):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states, cos, sin)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class DeepseekV3Model(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DeepseekV3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = DeepseekV3RotaryEmbedding(config)

    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(positions, hidden_states.dtype)
        cos = cos.reshape(positions.shape[0], 1, -1)
        sin = sin.reshape(positions.shape[0], 1, -1)
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states, cos, sin)
        return self.norm(hidden_states)


class DeepseekV3ForCausalLM(nn.Module):
    packed_modules_mapping = {
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, config):
        super().__init__()
        self.model = DeepseekV3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states)
