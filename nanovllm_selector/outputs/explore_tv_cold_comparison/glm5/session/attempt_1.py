import torch
from torch import nn
from torch.nn import functional as F

from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.utils.context import get_context


def _apply_rotary(x, cos, sin):
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rotated * sin)


class GlmMoeDsaRMSNorm(nn.Module):

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x):
        dtype = x.dtype
        xf = x.float()
        variance = xf.pow(2).mean(-1, keepdim=True)
        xf = xf * torch.rsqrt(variance + self.eps)
        return self.weight * xf.to(dtype)


class GlmMoeDsaRotaryEmbedding(nn.Module):

    def __init__(self, config):
        super().__init__()
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        rope_parameters = getattr(config, "rope_parameters", None)
        if not isinstance(rope_parameters, dict):
            rope_parameters = {
                "rope_theta": getattr(config, "rope_theta", 1000000),
                "rope_type": "default",
            }
        base = rope_parameters.get("rope_theta", getattr(config, "rope_theta", 1000000))
        partial_rotary_factor = rope_parameters.get("partial_rotary_factor", 1.0)
        dim = int(head_dim * partial_rotary_factor)
        self.attention_scaling = 1.0
        self.rotary_dim = dim
        inv_freq = 1.0 / (
            base ** (
                torch.arange(0, dim, 2, dtype=torch.int64, device="cpu").to(
                    device="cpu", dtype=torch.float
                ) / dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, positions):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(1, -1, 1).to(x.device)
        position_ids_expanded = positions.view(1, 1, -1).float()
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos[0].to(x.dtype), sin[0].to(x.dtype)


class GlmMoeDsaIndexer(nn.Module):

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.index_topk = config.index_topk
        self.q_lora_rank = config.q_lora_rank
        self.softmax_scale = self.head_dim ** -0.5

        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(self.hidden_size, self.n_heads, bias=False)


class GlmMoeDsaAttention(nn.Module):

    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_attention_heads
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.v_head_dim = config.v_head_dim
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.scaling = self.qk_head_dim ** -0.5
        self.head_dim = self.qk_head_dim

        self.index_key_dim = config.index_head_dim
        self.pad_width = self.qk_head_dim - self.v_head_dim
        self.pack_heads = 0
        if self.pad_width > 0 and self.num_heads > 0:
            self.pack_heads = min(
                self.num_heads,
                (self.index_key_dim + self.pad_width - 1) // self.pad_width,
            )

        self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
        self.q_a_layernorm = GlmMoeDsaRMSNorm(self.q_lora_rank, eps=1e-6)
        self.q_b_proj = nn.Linear(
            self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False
        )
        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=False
        )
        self.kv_a_layernorm = GlmMoeDsaRMSNorm(self.kv_lora_rank, eps=1e-6)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim, self.hidden_size, bias=False
        )
        self.indexer = GlmMoeDsaIndexer(config, layer_idx)
        self.k_cache = self.v_cache = torch.tensor([])

    def _store_kv(self, key, value, slot_mapping):
        valid = slot_mapping >= 0
        slots = slot_mapping[valid].long()
        if slots.numel() == 0:
            return
        k_cache = self.k_cache.view(-1, key.shape[1], key.shape[2])
        v_cache = self.v_cache.view(-1, value.shape[1], value.shape[2])
        k_cache[slots] = key[valid]
        v_cache[slots] = value[valid]

    def _unpack_index_keys(self, value_all):
        if self.pack_heads <= 0:
            return None
        parts = []
        for head in range(self.pack_heads):
            lo = head * self.pad_width
            hi = min(lo + self.pad_width, self.index_key_dim)
            if lo >= hi:
                break
            parts.append(
                value_all[:, head, self.v_head_dim:self.v_head_dim + (hi - lo)]
            )
        if not parts:
            return None
        return torch.cat(parts, dim=-1)

    def forward(self, positions, hidden_states, cos, sin):
        ctx = get_context()
        num_tokens = hidden_states.shape[0]
        num_heads = self.num_heads
        qk_head_dim = self.qk_head_dim
        v_head_dim = self.v_head_dim
        indexer = self.indexer

        q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        q = self.q_b_proj(q_resid).view(num_tokens, num_heads, qk_head_dim)
        q_nope, q_pe = torch.split(
            q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )
        q_pe = _apply_rotary(q_pe, cos.unsqueeze(1), sin.unsqueeze(1))
        q = torch.cat((q_nope, q_pe), dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_compressed, k_pe = torch.split(
            compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        k_compressed = self.kv_a_layernorm(k_compressed)
        kv = self.kv_b_proj(k_compressed).view(
            num_tokens, num_heads, self.qk_nope_head_dim + v_head_dim
        )
        k_nope, value = torch.split(kv, [self.qk_nope_head_dim, v_head_dim], dim=-1)
        k_pe = _apply_rotary(
            k_pe.view(num_tokens, 1, self.qk_rope_head_dim),
            cos.unsqueeze(1),
            sin.unsqueeze(1),
        )
        k_pe = k_pe.expand(num_tokens, num_heads, self.qk_rope_head_dim)
        key = torch.cat((k_nope, k_pe), dim=-1)

        idx_q = indexer.wq_b(q_resid).view(num_tokens, indexer.n_heads, indexer.head_dim)
        idx_q_pe, idx_q_nope = torch.split(
            idx_q,
            [self.qk_rope_head_dim, indexer.head_dim - self.qk_rope_head_dim],
            dim=-1,
        )
        idx_q_pe = _apply_rotary(idx_q_pe, cos.unsqueeze(1), sin.unsqueeze(1))
        idx_q = torch.cat((idx_q_pe, idx_q_nope), dim=-1)

        idx_k = indexer.k_norm(indexer.wk(hidden_states))
        idx_k_pe, idx_k_nope = torch.split(
            idx_k,
            [self.qk_rope_head_dim, indexer.head_dim - self.qk_rope_head_dim],
            dim=-1,
        )
        idx_k_pe = _apply_rotary(idx_k_pe, cos, sin)
        idx_k = torch.cat((idx_k_pe, idx_k_nope), dim=-1)

        idx_w = indexer.weights_proj(hidden_states).float() * (indexer.n_heads ** -0.5)

        value_store = value.new_zeros(num_tokens, num_heads, qk_head_dim)
        value_store[:, :, :v_head_dim] = value
        if self.pack_heads > 0:
            for head in range(self.pack_heads):
                lo = head * self.pad_width
                hi = min(lo + self.pad_width, self.index_key_dim)
                if lo >= hi:
                    break
                value_store[:, head, v_head_dim:v_head_dim + (hi - lo)] = idx_k[:, lo:hi]

        if self.k_cache.numel() and self.v_cache.numel():
            self._store_kv(key, value_store, ctx.slot_mapping)

        if ctx.is_prefill:
            q_offsets = ctx.cu_seqlens_q_list
            k_offsets = ctx.cu_seqlens_k_list
            if q_offsets is None or k_offsets is None:
                q_offsets = ctx.cu_seqlens_q.tolist()
                k_offsets = ctx.cu_seqlens_k.tolist()
            num_seqs = len(q_offsets) - 1
        else:
            lengths = ctx.context_lens_list
            if lengths is None:
                lengths = ctx.context_lens.tolist()
            num_seqs = len(lengths)

        block_table = ctx.block_tables
        device = q.device
        outputs = []

        for i in range(num_seqs):
            if ctx.is_prefill:
                qs, qe = q_offsets[i], q_offsets[i + 1]
                ks, ke = k_offsets[i], k_offsets[i + 1]
                length = ke - ks
            else:
                qs, qe = i, i + 1
                length = int(lengths[i])
            nq = qe - qs
            if nq <= 0 or length <= 0:
                continue

            if block_table is None:
                ki = key[ks:ke]
                vi = value_store[ks:ke]
                iki = idx_k[ks:ke]
            else:
                block_size = self.k_cache.size(1)
                blocks = block_table[i, :(length + block_size - 1) // block_size].long()
                k_all = self.k_cache[blocks].flatten(0, 1)[:length]
                v_all = self.v_cache[blocks].flatten(0, 1)[:length]
                ki = k_all
                vi = v_all
                iki = self._unpack_index_keys(v_all)

            qr = q[qs:qe].transpose(0, 1).unsqueeze(0)
            kr = ki.transpose(0, 1).unsqueeze(0)
            vr = vi[..., :v_head_dim].transpose(0, 1).unsqueeze(0)

            qpos = positions[qs:qe].to(torch.int64)
            key_pos = torch.arange(length, device=device, dtype=torch.int64)
            allowed = key_pos.unsqueeze(0) <= qpos.unsqueeze(1)

            if iki is not None and length > indexer.index_topk:
                scores = torch.einsum(
                    "nhd,td->nht", idx_q[qs:qe].float(), iki.float()
                ) * indexer.softmax_scale
                index_scores = torch.einsum("nht,nh->nt", scores, idx_w[qs:qe])
                index_scores = index_scores + torch.where(
                    allowed, 0.0, float("-inf")
                )
                topk = min(indexer.index_topk, length)
                topk_indices = index_scores.topk(topk, dim=-1).indices
                selected = torch.zeros_like(allowed)
                selected.scatter_(-1, topk_indices, True)
                allowed = selected & allowed

            mask = torch.zeros(nq, length, dtype=q.dtype, device=device)
            mask.masked_fill_(~allowed, float("-inf"))
            mask = mask.unsqueeze(0).unsqueeze(0)

            attn_weights = torch.matmul(qr, kr.transpose(2, 3)) * self.scaling
            attn_weights = attn_weights + mask
            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(qr.dtype)
            attn_output = torch.matmul(attn_weights, vr)
            attn_output = attn_output.transpose(1, 2).reshape(
                nq, num_heads * v_head_dim
            )
            outputs.append(attn_output)

        o = torch.cat(outputs, dim=0)
        return self.o_proj(o)


class GlmMoeDsaMLP(nn.Module):

    def __init__(self, config, intermediate_size=None):
        super().__init__()
        hidden_size = config.hidden_size
        intermediate_size = (
            config.intermediate_size if intermediate_size is None else intermediate_size
        )
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GlmMoeDsaTopkRouter(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.n_routed_experts = config.n_routed_experts
        self.weight = nn.Parameter(
            torch.empty(self.n_routed_experts, config.hidden_size)
        )
        self.register_buffer(
            "e_score_correction_bias",
            torch.zeros(self.n_routed_experts, dtype=torch.float32),
        )

    def forward(self, hidden_states):
        return F.linear(hidden_states.float(), self.weight.float())


class GlmMoeDsaMoE(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.n_routed_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.routed_scaling_factor
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob

        self.experts = nn.ModuleList(
            [
                GlmMoeDsaMLP(config, config.moe_intermediate_size)
                for _ in range(self.n_routed_experts)
            ]
        )
        self.gate = GlmMoeDsaTopkRouter(config)
        self.shared_experts = GlmMoeDsaMLP(
            config, config.moe_intermediate_size * config.n_shared_experts
        )

    def route_tokens_to_experts(self, router_logits):
        probs = router_logits.sigmoid()
        scores_for_choice_all = probs + self.gate.e_score_correction_bias
        group_scores = (
            scores_for_choice_all.view(
                -1, self.n_group, self.n_routed_experts // self.n_group
            )
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(
            group_scores, k=self.topk_group, dim=-1, sorted=False
        )[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.n_group, self.n_routed_experts // self.n_group)
            .reshape(-1, self.n_routed_experts)
        )
        scores_for_choice = scores_for_choice_all.masked_fill(~score_mask.bool(), 0.0)
        topk_indices = torch.topk(
            scores_for_choice, k=self.top_k, dim=-1, sorted=False
        )[1]
        topk_weights = probs.gather(1, topk_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights = topk_weights / denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights

    def forward(self, hidden_states):
        residuals = hidden_states
        orig_shape = hidden_states.shape
        router_logits = self.gate(hidden_states)
        topk_indices, topk_weights = self.route_tokens_to_experts(router_logits)
        x = hidden_states.view(-1, hidden_states.shape[-1])
        final_hidden_states = torch.zeros_like(x)
        for expert_idx in range(self.n_routed_experts):
            token_idx, top_k_pos = torch.where(topk_indices == expert_idx)
            if token_idx.numel() == 0:
                continue
            current_state = x[token_idx]
            current_hidden_states = self.experts[expert_idx](current_state)
            current_hidden_states = current_hidden_states * topk_weights[
                token_idx, top_k_pos, None
            ]
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )
        final_hidden_states = final_hidden_states.view(*orig_shape)
        return final_hidden_states + self.shared_experts(residuals)


class GlmMoeDsaDecoderLayer(nn.Module):

    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = GlmMoeDsaAttention(config, layer_idx)
        layer_types = getattr(config, "mlp_layer_types", None)
        if layer_types is not None:
            is_sparse = layer_types[layer_idx] == "sparse"
        else:
            is_sparse = layer_idx >= getattr(
                config, "first_k_dense_replace", config.num_hidden_layers
            )
        if is_sparse:
            self.mlp = GlmMoeDsaMoE(config)
        else:
            self.mlp = GlmMoeDsaMLP(config)
        self.input_layernorm = GlmMoeDsaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = GlmMoeDsaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(self, positions, hidden_states, cos, sin):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states, cos, sin)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class GlmMoeDsaModel(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        self.layers = nn.ModuleList(
            [
                GlmMoeDsaDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = GlmMoeDsaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = GlmMoeDsaRotaryEmbedding(config)

    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(hidden_states, positions)
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states, cos, sin)
        return self.norm(hidden_states)


class GlmMoeDsaForCausalLM(nn.Module):

    packed_modules_mapping = {}

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = GlmMoeDsaModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states)
