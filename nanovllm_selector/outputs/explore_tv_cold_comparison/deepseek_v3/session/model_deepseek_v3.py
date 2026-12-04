import math

import torch
import torch.nn.functional as F
from torch import nn

from nanovllm.layers.attention import Attention, store_kvcache
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.utils.context import get_context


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


def yarn_get_mscale(scale=1, mscale=1):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary(x, cos, sin, interleave):
    t, h, d = x.shape
    if interleave:
        x = x.reshape(t, h, d // 2, 2).transpose(2, 3).reshape(t, h, d)
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (x * cos) + (_rotate_half(x) * sin)


class DeepseekV3RotaryEmbedding(nn.Module):

    def __init__(self, config):
        super().__init__()
        base = float(config.rope_theta)
        rope_scaling = getattr(config, "rope_scaling", None)
        if not isinstance(rope_scaling, dict):
            rope_scaling = None
        rope_type = "default"
        if rope_scaling is not None:
            rope_type = rope_scaling.get("rope_type", rope_scaling.get("type"))
        partial_rotary_factor = float(getattr(config, "partial_rotary_factor", 1.0))
        head_dim = getattr(config, "head_dim", None)
        if head_dim is None:
            head_dim = config.hidden_size // config.num_attention_heads
        dim = int(head_dim * partial_rotary_factor)
        self.attention_scaling = 1.0

        if rope_type == "yarn":
            factor = float(rope_scaling["factor"])
            mscale = rope_scaling.get("mscale")
            mscale_all_dim = rope_scaling.get("mscale_all_dim")
            original_max_position_embeddings = (
                rope_scaling.get("original_max_position_embeddings") or config.max_position_embeddings
            )

            def get_mscale(scale, mscale_value=1.0):
                if scale <= 1:
                    return 1.0
                return 0.1 * mscale_value * math.log(scale) + 1.0

            attention_factor = rope_scaling.get("attention_factor")
            if attention_factor is None:
                if mscale and mscale_all_dim:
                    attention_factor = float(get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim))
                else:
                    attention_factor = get_mscale(factor)
            self.attention_scaling = attention_factor

            beta_fast = rope_scaling.get("beta_fast") or 32
            beta_slow = rope_scaling.get("beta_slow") or 1

            def find_correction_dim(num_rotations, dim_value, base_value, max_position):
                return (dim_value * math.log(max_position / (num_rotations * 2 * math.pi))) / (
                    2 * math.log(base_value)
                )

            def find_correction_range(low_rot, high_rot, dim_value, base_value, max_position, truncate):
                low = find_correction_dim(low_rot, dim_value, base_value, max_position)
                high = find_correction_dim(high_rot, dim_value, base_value, max_position)
                if truncate:
                    low = math.floor(low)
                    high = math.ceil(high)
                return max(low, 0), min(high, dim_value - 1)

            def linear_ramp_factor(min_value, max_value, dim_value):
                if min_value == max_value:
                    max_value += 0.001
                linear_func = (
                    torch.arange(dim_value, device="cpu", dtype=torch.float32) - min_value
                ) / (max_value - min_value)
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
        else:
            inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device="cpu", dtype=torch.float32) / dim))

        default_device = torch.empty(0).device
        self.register_buffer("inv_freq", inv_freq.to(default_device), persistent=False)

    def forward(self, positions, dtype):
        pos = positions.float().view(1, 1, -1)
        freqs = (self.inv_freq.view(1, -1, 1) @ pos)[0].T
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype), sin.to(dtype)


class _TorchAttention(Attention):

    def forward(self, q, k, v):
        ctx = get_context()
        if self.k_cache.numel() and self.v_cache.numel():
            store_kvcache(k, v, self.k_cache, self.v_cache, ctx.slot_mapping)
        if ctx.is_prefill:
            return self._prefill(q, k, v, ctx)
        return self._decode(q, ctx)

    def _gather(self, index, length, ctx):
        block_size = self.k_cache.size(1)
        num_blocks = (length + block_size - 1) // block_size
        blocks = ctx.block_tables[index, :num_blocks].long()
        key = self.k_cache[blocks].flatten(0, 1)[:length]
        value = self.v_cache[blocks].flatten(0, 1)[:length]
        return key, value

    def _expand(self, key, value):
        if self.num_heads != self.num_kv_heads:
            repeats = self.num_heads // self.num_kv_heads
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)
        return key.transpose(0, 1).unsqueeze(0), value.transpose(0, 1).unsqueeze(0)

    def _prefill(self, q, k, v, ctx):
        q_offsets = ctx.cu_seqlens_q_list
        k_offsets = ctx.cu_seqlens_k_list
        if q_offsets is None:
            q_offsets = ctx.cu_seqlens_q.tolist()
        if k_offsets is None:
            k_offsets = ctx.cu_seqlens_k.tolist()
        outputs = []
        for index in range(len(q_offsets) - 1):
            query = q[q_offsets[index]:q_offsets[index + 1]]
            count = query.size(0)
            length = k_offsets[index + 1] - k_offsets[index]
            if ctx.block_tables is not None:
                key, value = self._gather(index, length, ctx)
            else:
                key = k[k_offsets[index]:k_offsets[index + 1]]
                value = v[k_offsets[index]:k_offsets[index + 1]]
            value = value[..., : self.v_head_dim]
            key, value = self._expand(key, value)
            query = query.transpose(0, 1).unsqueeze(0)
            if count == length:
                output = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=None,
                    is_causal=count > 1,
                    scale=self.scale,
                )
            else:
                positions = torch.arange(count, device=q.device) + (length - count)
                mask = torch.arange(length, device=q.device)[None, :] <= positions[:, None]
                output = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=mask,
                    is_causal=False,
                    scale=self.scale,
                )
            outputs.append(output.squeeze(0).transpose(0, 1))
        return torch.cat(outputs, dim=0)

    def _decode(self, q, ctx):
        lengths = ctx.context_lens_list
        if lengths is not None:
            outputs = []
            for index, length in enumerate(lengths):
                key, value = self._gather(index, length, ctx)
                value = value[..., : self.v_head_dim]
                key, value = self._expand(key, value)
                query = q[index:index + 1].view(1, self.num_heads, 1, self.head_dim)
                output = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=None,
                    is_causal=False,
                    scale=self.scale,
                )
                outputs.append(output)
            if outputs:
                return torch.cat(outputs, dim=0)

        block_tables = ctx.block_tables
        bs = q.size(0)
        if block_tables is None or not self.k_cache.numel():
            return q.view(bs, self.num_heads, 1, self.head_dim)

        block_size = self.k_cache.size(1)
        blocks = block_tables.long().clamp_min(0)
        total = blocks.size(1) * block_size

        key = self.k_cache[blocks].reshape(bs, total, self.num_kv_heads, self.head_dim)
        value = self.v_cache[blocks].reshape(bs, total, self.num_kv_heads, self.head_dim)
        value = value[..., : self.v_head_dim]

        lens = ctx.context_lens.to(torch.int64)
        valid = torch.arange(total, device=q.device)[None, :] < lens[:, None]
        valid_4d = valid[:, :, None, None]
        zero = torch.zeros((), device=key.device, dtype=key.dtype)
        key = torch.where(valid_4d, key, zero)
        value = torch.where(valid_4d, value, zero)

        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        if self.num_heads != self.num_kv_heads:
            repeats = self.num_heads // self.num_kv_heads
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)

        return F.scaled_dot_product_attention(
            q.view(bs, self.num_heads, 1, self.head_dim),
            key,
            value,
            attn_mask=valid[:, None, None, :],
            scale=self.scale,
        )


class DeepseekV3Attention(nn.Module):

    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.q_lora_rank = config.q_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.rope_interleave = getattr(config, "rope_interleave", True)
        self.is_causal = True

        hidden_size = config.hidden_size
        attention_bias = config.attention_bias
        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(hidden_size, self.num_heads * self.qk_head_dim, bias=False)
        else:
            self.q_a_proj = nn.Linear(hidden_size, self.q_lora_rank, bias=attention_bias)
            self.q_a_layernorm = DeepseekV3RMSNorm(self.q_lora_rank, eps=1e-6)
            self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(
            hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=attention_bias
        )
        self.kv_a_layernorm = DeepseekV3RMSNorm(self.kv_lora_rank, eps=1e-6)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False
        )
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, hidden_size, bias=attention_bias)

        self.scaling = self.qk_head_dim ** (-0.5)
        rope_scaling = config.rope_scaling
        if rope_scaling is not None:
            mscale_all_dim = rope_scaling.get("mscale_all_dim", 0)
            scaling_factor = rope_scaling["factor"]
            if mscale_all_dim:
                mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
                self.scaling = self.scaling * mscale * mscale

        self.attn = _TorchAttention(self.num_heads, self.qk_head_dim, self.scaling, self.num_kv_heads)
        self.attn.v_head_dim = self.v_head_dim

    def forward(self, hidden_states, cos, sin):
        if self.q_lora_rank is None:
            q_states = self.q_proj(hidden_states)
        else:
            q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q_states = q_states.view(-1, self.num_heads, self.qk_head_dim)
        q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)

        k_pass = self.kv_b_proj(self.kv_a_layernorm(k_pass))
        k_pass = k_pass.view(-1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
        k_pass, value_states = torch.split(k_pass, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        k_rot = k_rot.view(-1, 1, self.qk_rope_head_dim)
        q_rot = _apply_rotary(q_rot, cos, sin, self.rope_interleave)
        k_rot = _apply_rotary(k_rot, cos, sin, self.rope_interleave)
        k_rot = k_rot.expand(-1, self.num_heads, -1)

        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states = torch.cat((k_pass, k_rot), dim=-1)
        value_states = F.pad(value_states, [0, self.qk_head_dim - self.v_head_dim])

        attn_output = self.attn(query_states, key_states, value_states)
        attn_output = attn_output[..., : self.v_head_dim]
        attn_output = attn_output.reshape(-1, self.num_heads * self.v_head_dim)
        return self.o_proj(attn_output)


class DeepseekV3MLP(nn.Module):

    def __init__(self, config, hidden_size=None, intermediate_size=None):
        super().__init__()
        self.hidden_size = config.hidden_size if hidden_size is None else hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class DeepseekV3TopkRouter(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob

        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, config.hidden_size)))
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
        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        return topk_indices

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.config.hidden_size)
        router_logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
        scores = router_logits.sigmoid()
        topk_indices = self.get_topk_indices(scores)
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights /= denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights


class DeepseekV3MoE(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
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
            token_indices, weight_indices = torch.where(mask.bool())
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
        self.hidden_size = config.hidden_size
        self.self_attn = DeepseekV3Attention(config=config, layer_idx=layer_idx)
        if layer_idx >= config.first_k_dense_replace:
            self.mlp = DeepseekV3MoE(config)
        else:
            self.mlp = DeepseekV3MLP(config)
        self.input_layernorm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, cos, sin):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, cos, sin)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class DeepseekV3Model(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.padding_idx = getattr(config, "pad_token_id", None)
        self.vocab_size = config.vocab_size
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DeepseekV3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = DeepseekV3RotaryEmbedding(config=config)

    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(positions, hidden_states.dtype)
        for layer in self.layers:
            hidden_states = layer(hidden_states, cos, sin)
        hidden_states = self.norm(hidden_states)
        return hidden_states


class DeepseekV3ForCausalLM(nn.Module):

    packed_modules_mapping = {}

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = DeepseekV3Model(config)
        self.vocab_size = config.vocab_size
        self.num_hidden_layers = config.num_hidden_layers
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states)
