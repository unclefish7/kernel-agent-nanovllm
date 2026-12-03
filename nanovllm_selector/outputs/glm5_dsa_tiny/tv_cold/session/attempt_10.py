import torch
from torch import nn
import torch.nn.functional as F

from nanovllm.layers.attention import store_kvcache
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.layers.request_state import (
    RequestStateSpec,
    read_request_state,
    write_request_state,
)
from nanovllm.utils.context import get_context

_CHUNK = 1024


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x, cos, sin):
    return (x * cos) + (_rotate_half(x) * sin)


class GlmMoeDsaRMSNorm(nn.Module):

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(input_dtype)


class GlmMoeDsaRotaryEmbedding(nn.Module):

    def __init__(self, dim, base):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, dim, 2, dtype=torch.int64, device="cpu").to(dtype=torch.float)
                / dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions):
        inv_freq = self.inv_freq.to(device=positions.device, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", positions.to(torch.float32), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * 1.0
        sin = emb.sin() * 1.0
        return cos, sin


class GlmMoeDsaIndexer(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.nope_head_dim = self.head_dim - self.qk_rope_head_dim
        self.index_topk = config.index_topk
        self.softmax_scale = self.head_dim**-0.5

        self.wq_b = nn.Linear(config.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)

    def query(self, q_resid, cos, sin):
        q = self.wq_b(q_resid).view(-1, self.n_heads, self.head_dim)
        q_pe, q_nope = torch.split(q, [self.qk_rope_head_dim, self.nope_head_dim], dim=-1)
        q_pe = _apply_rope(q_pe, cos, sin)
        return torch.cat((q_pe, q_nope), dim=-1)

    def key(self, hidden_states, cos, sin):
        k = self.k_norm(self.wk(hidden_states))
        k_pe, k_nope = torch.split(k, [self.qk_rope_head_dim, self.nope_head_dim], dim=-1)
        k_pe = _apply_rope(k_pe.unsqueeze(1), cos, sin).squeeze(1)
        return torch.cat((k_pe, k_nope), dim=-1)

    def weights(self, hidden_states):
        return self.weights_proj(hidden_states).float() * (self.n_heads**-0.5)


class GlmMoeDsaAttention(nn.Module):

    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_attention_heads
        self.qk_head_dim = config.qk_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.q_lora_rank = config.q_lora_rank
        self.v_head_dim = config.v_head_dim
        self.scaling = self.qk_head_dim**-0.5

        self.q_a_proj = nn.Linear(config.hidden_size, self.q_lora_rank, bias=config.attention_bias)
        self.q_a_layernorm = GlmMoeDsaRMSNorm(self.q_lora_rank, eps=1e-6)
        self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=config.attention_bias,
        )
        self.kv_a_layernorm = GlmMoeDsaRMSNorm(self.kv_lora_rank, eps=1e-6)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.indexer = GlmMoeDsaIndexer(config)

        self.head_dim = 1 << (self.qk_head_dim - 1).bit_length()
        self.pad_width = self.head_dim - self.v_head_dim
        self.num_pad_heads = (self.indexer.head_dim + self.pad_width - 1) // self.pad_width
        assert self.num_pad_heads <= self.num_kv_heads
        assert (self.num_kv_heads * self.head_dim) & (self.num_kv_heads * self.head_dim - 1) == 0
        self.k_cache = torch.tensor([])
        self.v_cache = torch.tensor([])
        self.request_state_specs = {"steps": RequestStateSpec((), torch.int64)}

    def _index_keys(self, values):
        parts = [values[:, j, self.v_head_dim :] for j in range(self.num_pad_heads)]
        keys = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        return keys[:, : self.indexer.head_dim]

    def forward(self, hidden_states, cos, sin):
        ctx = get_context()
        if ctx.request_slots is not None:
            steps = read_request_state(self, "steps")
            write_request_state(self, "steps", steps + 1)

        num_heads = self.num_heads
        kv_head_dim = self.head_dim
        rows = hidden_states.shape[0]

        q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        q = self.q_b_proj(q_resid).view(rows, num_heads, self.qk_head_dim)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q = torch.cat((q_nope, _apply_rope(q_pe, cos, sin)), dim=-1)

        compressed = self.kv_a_proj_with_mqa(hidden_states)
        k_compressed, k_pe = torch.split(
            compressed, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        k_compressed = self.kv_a_layernorm(k_compressed)
        kv = self.kv_b_proj(k_compressed).view(
            rows, num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope, value = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_pe = _apply_rope(k_pe.view(rows, 1, self.qk_rope_head_dim), cos, sin)
        k = torch.cat((k_nope, k_pe.expand(rows, num_heads, -1)), dim=-1)

        index_key = self.indexer.key(hidden_states, cos, sin)
        index_q = self.indexer.query(q_resid, cos, sin)
        index_w = self.indexer.weights(hidden_states)

        k_stored = torch.zeros(rows, num_heads, kv_head_dim, dtype=k.dtype, device=k.device)
        k_stored[:, :, : self.qk_head_dim] = k
        v_stored = torch.zeros(
            rows, num_heads, kv_head_dim, dtype=value.dtype, device=value.device
        )
        v_stored[:, :, : self.v_head_dim] = value
        for j in range(self.num_pad_heads):
            lo = self.v_head_dim + j * self.pad_width
            v_stored[:, j, lo : lo + self.pad_width] = index_key[
                :, j * self.pad_width : (j + 1) * self.pad_width
            ]

        if self.k_cache.numel() and self.v_cache.numel():
            store_kvcache(k_stored, v_stored, self.k_cache, self.v_cache, ctx.slot_mapping)

        block_size = self.k_cache.size(1) if self.k_cache.numel() else 0
        if ctx.is_prefill:
            q_offsets = ctx.cu_seqlens_q_list
            k_offsets = ctx.cu_seqlens_k_list
            if q_offsets is None:
                q_offsets = ctx.cu_seqlens_q.tolist()
            if k_offsets is None:
                k_offsets = ctx.cu_seqlens_k.tolist()
            q_offsets = list(q_offsets)
            k_offsets = list(k_offsets)
            lengths = [b - a for a, b in zip(k_offsets, k_offsets[1:])]
        else:
            lengths = ctx.context_lens_list
            if lengths is None:
                lengths = ctx.context_lens.tolist()
            lengths = list(lengths)
            q_offsets = list(range(len(lengths) + 1))
            k_offsets = None

        top_k = self.indexer.index_topk
        min_val = torch.finfo(q.dtype).min
        outputs = []
        for i, length in enumerate(lengths):
            qs, qe = q_offsets[i], q_offsets[i + 1]
            count = qe - qs
            if count <= 0:
                continue
            if ctx.block_tables is not None:
                blocks = ctx.block_tables[i, : (length + block_size - 1) // block_size].long()
                full_keys = self.k_cache[blocks].flatten(0, 1)[:length]
                full_values = self.v_cache[blocks].flatten(0, 1)[:length]
            else:
                if ctx.is_prefill:
                    ks, ke = k_offsets[i], k_offsets[i + 1]
                else:
                    ks, ke = qs, qe
                full_keys = k_stored[ks:ke]
                full_values = v_stored[ks:ke]

            keys = full_keys[:, :, : self.qk_head_dim]
            values = full_values[:, :, : self.v_head_dim]
            keys_t = keys.transpose(0, 1).contiguous().unsqueeze(0)
            if ctx.block_tables is None and ctx.is_prefill:
                values_t = values.transpose(0, 1).unsqueeze(0)
            else:
                values_t = values.transpose(0, 1).contiguous().unsqueeze(0)
            repeats = num_heads // self.num_kv_heads
            if repeats > 1:
                keys_t = keys_t.repeat_interleave(repeats, dim=1)
                values_t = values_t.repeat_interleave(repeats, dim=1)

            past = length - count
            key_pos = torch.arange(length, device=q.device)
            index_keys = None
            if length > top_k:
                index_keys = self._index_keys(full_values).float().unsqueeze(0)

            for s0 in range(0, count, _CHUNK):
                s1 = min(s0 + _CHUNK, count)
                cl = s1 - s0
                qpos = torch.arange(s0, s1, device=q.device) + past
                causal = key_pos[None, :] <= qpos[:, None]
                if index_keys is None:
                    allow = causal
                else:
                    q_index = index_q[qs + s0 : qs + s1].unsqueeze(0).float()
                    w_index = index_w[qs + s0 : qs + s1].unsqueeze(0)
                    scores = (
                        torch.einsum("bshd,btd->bsht", q_index, index_keys)
                        * self.indexer.softmax_scale
                    )
                    index_scores = torch.einsum("bsht,bsh->bst", scores, w_index)
                    index_scores = index_scores.masked_fill(~causal.unsqueeze(0), min_val)
                    topk_indices = torch.topk(index_scores, top_k, dim=-1).indices[0]
                    allow = torch.zeros(cl, length, dtype=torch.bool, device=q.device)
                    allow.scatter_(1, topk_indices, True)
                    allow &= causal

                query = q[qs + s0 : qs + s1].transpose(0, 1).contiguous().unsqueeze(0)
                mask = torch.zeros(cl, length, dtype=query.dtype, device=q.device)
                mask.masked_fill_(~allow, min_val)
                attn_weights = torch.matmul(query, keys_t.transpose(2, 3)) * self.scaling
                attn_weights = attn_weights + mask.unsqueeze(0).unsqueeze(0)
                attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
                attn_output = torch.matmul(attn_weights, values_t)
                attn_output = attn_output.transpose(1, 2).contiguous()
                outputs.append(attn_output.view(cl, num_heads * self.v_head_dim))

        o = torch.cat(outputs, dim=0)
        return self.o_proj(o)


class GlmMoeDsaMLP(nn.Module):

    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.intermediate_size = (
            config.intermediate_size if intermediate_size is None else intermediate_size
        )
        self.gate_proj = nn.Linear(config.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GlmMoeDsaTopkRouter(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.hidden_size = config.hidden_size
        self.weight = nn.Parameter(torch.empty(self.n_routed_experts, self.hidden_size))
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(self.n_routed_experts, dtype=torch.float32), requires_grad=False
        )

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.hidden_size)
        return F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))


class GlmMoeDsaMoE(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.top_k = config.num_experts_per_tok
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.experts = nn.ModuleList(
            [GlmMoeDsaMLP(config, config.moe_intermediate_size) for _ in range(self.num_experts)]
        )
        self.gate = GlmMoeDsaTopkRouter(config)
        self.shared_experts = GlmMoeDsaMLP(
            config, config.moe_intermediate_size * config.n_shared_experts
        )
        self.register_buffer(
            "packed_gate_up_proj",
            torch.zeros(self.num_experts, 2 * self.intermediate_size, self.hidden_size),
            persistent=False,
        )
        self.register_buffer(
            "packed_down_proj",
            torch.zeros(self.num_experts, self.hidden_size, self.intermediate_size),
            persistent=False,
        )
        self.packed_ready = False

    def pack_expert_weights(self):
        with torch.no_grad():
            for expert_id, expert in enumerate(self.experts):
                self.packed_gate_up_proj[expert_id, : self.intermediate_size] = (
                    expert.gate_proj.weight
                )
                self.packed_gate_up_proj[expert_id, self.intermediate_size :] = expert.up_proj.weight
                self.packed_down_proj[expert_id] = expert.down_proj.weight
        self.packed_ready = True

    def route_tokens_to_experts(self, router_logits):
        router_logits = router_logits.sigmoid()
        router_logits_for_choice = router_logits + self.gate.e_score_correction_bias
        group_scores = (
            router_logits_for_choice.view(-1, self.n_group, self.num_experts // self.n_group)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.n_group, self.num_experts // self.n_group)
            .reshape(-1, self.num_experts)
        )
        scores_for_choice = router_logits_for_choice.masked_fill(~score_mask.bool(), 0.0)
        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        topk_weights = router_logits.gather(1, topk_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights /= denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights

    def experts_forward(self, hidden_states, top_k_index, top_k_weights):
        num_tokens = hidden_states.shape[0]
        weighted_out = torch.zeros(
            num_tokens,
            self.top_k,
            self.hidden_size,
            dtype=torch.float32,
            device=hidden_states.device,
        )
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = int(expert_idx[0])
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate_up_out = F.linear(current_state, self.packed_gate_up_proj[expert_idx])
            gate, up = gate_up_out.chunk(2, dim=-1)
            current_hidden_states = F.silu(gate) * up
            down_proj_out = F.linear(current_hidden_states, self.packed_down_proj[expert_idx])
            weighted_out[token_idx, top_k_pos] = (
                down_proj_out.float() * top_k_weights[token_idx, top_k_pos, None]
            )
        final_hidden_states = weighted_out.sum(dim=1)
        return final_hidden_states.to(hidden_states.dtype)

    def forward(self, hidden_states):
        if not self.packed_ready:
            self.pack_expert_weights()
        residuals = hidden_states
        orig_shape = hidden_states.shape
        router_logits = self.gate(hidden_states)
        topk_indices, topk_weights = self.route_tokens_to_experts(router_logits)
        x = hidden_states.view(-1, hidden_states.shape[-1])
        routed = self.experts_forward(x, topk_indices, topk_weights).view(*orig_shape)
        return routed + self.shared_experts(residuals)


class GlmMoeDsaDecoderLayer(nn.Module):

    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = GlmMoeDsaAttention(config, layer_idx)
        layer_types = getattr(config, "mlp_layer_types", None)
        if layer_types is not None:
            is_sparse = layer_types[layer_idx] == "sparse"
        else:
            is_sparse = (
                layer_idx >= config.first_k_dense_replace
                and layer_idx % config.moe_layer_freq == 0
            )
        if is_sparse:
            self.mlp = GlmMoeDsaMoE(config)
        else:
            self.mlp = GlmMoeDsaMLP(config)
        self.input_layernorm = GlmMoeDsaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = GlmMoeDsaRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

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


class GlmMoeDsaModel(nn.Module):

    def __init__(self, config):
        super().__init__()
        rope_parameters = getattr(config, "rope_parameters", None) or {}
        rope_theta = rope_parameters.get("rope_theta", getattr(config, "rope_theta", 1000000.0))
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                GlmMoeDsaDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = GlmMoeDsaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = GlmMoeDsaRotaryEmbedding(head_dim, rope_theta)

    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(positions)
        cos = cos.to(hidden_states.dtype).unsqueeze(1)
        sin = sin.to(hidden_states.dtype).unsqueeze(1)
        for layer in self.layers:
            hidden_states = layer(hidden_states, cos, sin)
        return self.norm(hidden_states)


class GlmMoeDsaForCausalLM(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.model = GlmMoeDsaModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states)
