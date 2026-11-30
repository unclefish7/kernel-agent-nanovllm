import torch
from torch import nn
import torch.nn.functional as F

from nanovllm.layers.attention import Attention, store_kvcache
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.utils.context import get_context


# 每批最多一次算多少行 query（只影响显存，不改变逐行结果）
_QUERY_CHUNK = 128


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # 与原生一致：先各自 bf16 乘，再相加
    return (x * cos) + (_rotate_half(x) * sin)


class GlmMoeDsaRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class GlmMoeDsaRotaryEmbedding(nn.Module):
    """按原生公式在 CPU 上建频率，再在目标设备上算相位。"""

    def __init__(self, head_dim: int, base: float) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, head_dim, 2, dtype=torch.int64, device="cpu").to(
                    device="cpu", dtype=torch.float
                )
                / head_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        inv_freq = self.inv_freq.to(device=positions.device, dtype=torch.float32)
        freqs = (inv_freq.view(1, -1, 1) @ positions.float().view(1, 1, -1))[0].T
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


class GlmMoeDsaMLP(nn.Module):
    def __init__(self, config, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GlmMoeDsaTopkRouter(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.n_routed_experts = config.n_routed_experts
        self.weight = nn.Parameter(torch.empty(self.n_routed_experts, config.hidden_size))
        self.register_buffer(
            "e_score_correction_bias",
            torch.zeros(self.n_routed_experts, dtype=torch.float32),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        return F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))


class GlmMoeDsaMoE(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.n_routed_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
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
        # 原生把各专家拼成一个 (2*inter, hidden) 权重做一次 linear 再 chunk；
        # 这里按需拼同一个形状，保证 GEMM 形状与切分位置一致。
        self._gate_up = [None] * self.n_routed_experts

    def route_tokens_to_experts(self, router_logits: torch.Tensor):
        router_logits = router_logits.sigmoid()
        router_logits_for_choice = router_logits + self.gate.e_score_correction_bias
        group_scores = (
            router_logits_for_choice.view(
                -1, self.n_group, self.n_routed_experts // self.n_group
            )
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
        scores_for_choice = router_logits_for_choice.masked_fill(~score_mask.bool(), 0.0)
        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        topk_weights = router_logits.gather(1, topk_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights = topk_weights / denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights

    def _packed_gate_up(self, expert_idx: int) -> torch.Tensor:
        weight = self._gate_up[expert_idx]
        if weight is None:
            expert = self.experts[expert_idx]
            weight = torch.cat((expert.gate_proj.weight, expert.up_proj.weight), dim=0)
            self._gate_up[expert_idx] = weight
        return weight

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states
        router_logits = self.gate(hidden_states)
        topk_indices, topk_weights = self.route_tokens_to_experts(router_logits)
        x = hidden_states.view(-1, hidden_states.shape[-1])
        final_hidden_states = torch.zeros_like(x)
        for expert_idx in range(self.n_routed_experts):
            expert_mask = topk_indices == expert_idx
            if not bool(expert_mask.any()):
                continue
            token_idx, top_k_pos = torch.where(expert_mask)
            current_state = x[token_idx]
            gate_up = F.linear(current_state, self._packed_gate_up(expert_idx))
            gate, up = gate_up.chunk(2, dim=-1)
            current_hidden_states = F.silu(gate) * up
            current_hidden_states = F.linear(
                current_hidden_states, self.experts[expert_idx].down_proj.weight
            )
            current_hidden_states = current_hidden_states * topk_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )
        final_hidden_states = final_hidden_states.view_as(hidden_states)
        return final_hidden_states + self.shared_experts(residuals)


class GlmMoeDsaIndexer(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.index_topk = config.index_topk
        self.softmax_scale = self.head_dim**-0.5
        self.wq_b = nn.Linear(config.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)

    def forward(self, hidden_states, q_resid, cos, sin):
        q = self.wq_b(q_resid).view(-1, self.n_heads, self.head_dim)
        q_pe, q_nope = torch.split(
            q, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1
        )
        q_pe = _apply_rope(q_pe, cos.unsqueeze(1), sin.unsqueeze(1))
        q = torch.cat((q_pe, q_nope), dim=-1)

        k = self.k_norm(self.wk(hidden_states))
        k_pe, k_nope = torch.split(
            k, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1
        )
        k_pe = _apply_rope(k_pe, cos, sin)
        k = torch.cat((k_pe, k_nope), dim=-1)

        weights = self.weights_proj(hidden_states).to(torch.float32) * (self.n_heads**-0.5)
        return q, k, weights


class GlmMoeDsaAttention(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.qk_head_dim = config.qk_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.q_lora_rank = config.q_lora_rank
        self.scaling = self.qk_head_dim**-0.5
        attention_bias = bool(getattr(config, "attention_bias", False))

        self.q_a_proj = nn.Linear(config.hidden_size, self.q_lora_rank, bias=attention_bias)
        self.q_a_layernorm = GlmMoeDsaRMSNorm(self.q_lora_rank, eps=1e-6)
        self.q_b_proj = nn.Linear(
            self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False
        )
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=attention_bias,
        )
        self.kv_a_layernorm = GlmMoeDsaRMSNorm(self.kv_lora_rank, eps=1e-6)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim, config.hidden_size, bias=attention_bias
        )
        self.indexer = GlmMoeDsaIndexer(config)

        # 分页缓存：K 存满 48 列，V 前 32 列是有效值，其余列放索引器的 key
        self.cache_head_dim = self.qk_head_dim + (self.indexer.head_dim - self.v_head_dim)
        self.attn = Attention(
            self.num_heads, self.cache_head_dim, self.scaling, self.num_heads
        )

    # ---- 索引器 key 的跨步存放（复用分页 V 缓存的空闲列） ----
    def _dsa_mask(self, index_q, index_w, index_keys, keylen, base_pos, device):
        n_q = index_q.shape[0]
        q_pos = torch.arange(base_pos, base_pos + n_q, device=device)
        causal = torch.arange(keylen, device=device)[None, :] <= q_pos[:, None]
        selected = torch.zeros(n_q, keylen, dtype=torch.bool, device=device)
        topk = min(self.indexer.index_topk, keylen)
        for start in range(0, n_q, _QUERY_CHUNK):
            stop = min(start + _QUERY_CHUNK, n_q)
            scores = torch.einsum(
                "qhd,td->qht", index_q[start:stop].float(), index_keys.float()
            ) * self.indexer.softmax_scale
            index_scores = torch.einsum("qht,qh->qt", scores, index_w[start:stop])
            index_scores = index_scores.masked_fill(~causal[start:stop], float("-inf"))
            selected[start:stop].scatter_(1, index_scores.topk(topk, dim=-1).indices, True)
        return causal & selected

    def forward(self, positions, hidden_states, cos, sin):
        context = get_context()
        num_tokens = hidden_states.shape[0]
        num_heads = self.num_heads
        device = hidden_states.device

        q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        q = self.q_b_proj(q_resid).view(num_tokens, num_heads, self.qk_head_dim)
        q_nope, q_pe = torch.split(
            q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )
        q_pe = _apply_rope(q_pe, cos.unsqueeze(1), sin.unsqueeze(1))
        q = torch.cat((q_nope, q_pe), dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_compressed, k_pe = torch.split(
            compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        k_compressed = self.kv_a_layernorm(k_compressed)
        kv = self.kv_b_proj(k_compressed).view(
            num_tokens, num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope, value = torch.split(
            kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
        k_pe = _apply_rope(k_pe, cos, sin).unsqueeze(1).expand(
            num_tokens, num_heads, self.qk_rope_head_dim
        )
        key = torch.cat((k_nope, k_pe), dim=-1)

        index_q, index_k, index_w = self.indexer(hidden_states, q_resid, cos, sin)

        k_cache, v_cache = self.attn.k_cache, self.attn.v_cache
        has_cache = k_cache.numel() > 0 and v_cache.numel() > 0
        if has_cache:
            k_store = F.pad(key, (0, self.cache_head_dim - self.qk_head_dim))
            v_store = torch.zeros(
                num_tokens, num_heads, self.cache_head_dim, dtype=value.dtype, device=device
            )
            v_store[:, :, : self.v_head_dim] = value
            v_store[:, 0, self.v_head_dim :] = index_k
            store_kvcache(k_store, v_store, k_cache, v_cache, context.slot_mapping)

        if context.is_prefill:
            q_offsets = context.cu_seqlens_q_list
            k_offsets = context.cu_seqlens_k_list
            if q_offsets is None:
                q_offsets = context.cu_seqlens_q.tolist()
            if k_offsets is None:
                k_offsets = context.cu_seqlens_k.tolist()
            key_lens = [b - a for a, b in zip(k_offsets, k_offsets[1:])]
        else:
            q_offsets = list(range(len(context.context_lens_list or []) + 1))
            key_lens = context.context_lens_list
            if key_lens is None:
                key_lens = context.context_lens.tolist()
            q_offsets = list(range(len(key_lens) + 1))
            k_offsets = q_offsets

        use_cache = has_cache and context.block_tables is not None
        block_tables = context.block_tables
        outputs = []
        for i, key_len in enumerate(key_lens):
            q_start, q_stop = q_offsets[i], q_offsets[i + 1]
            n_q = q_stop - q_start
            if use_cache:
                block_size = k_cache.size(1)
                blocks = block_tables[i, : (key_len + block_size - 1) // block_size].long()
                cached_k = k_cache[blocks].flatten(0, 1)[:key_len, :, : self.qk_head_dim]
                cached_v = v_cache[blocks].flatten(0, 1)[:key_len]
                keys = cached_k
                values = cached_v[:, :, : self.v_head_dim]
                index_keys = cached_v[:, 0, self.v_head_dim :]
                base_pos = key_len - n_q
            else:
                start = k_offsets[i]
                key_len = n_q
                keys = key[start : start + key_len]
                values = value[start : start + key_len]
                index_keys = index_k[start : start + key_len]
                base_pos = 0

            if key_len > self.indexer.index_topk:
                allowed = self._dsa_mask(
                    index_q[q_start:q_stop], index_w[q_start:q_stop], index_keys,
                    key_len, base_pos, device,
                )
            else:
                q_pos = torch.arange(base_pos, base_pos + n_q, device=device)
                allowed = (
                    torch.arange(key_len, device=device)[None, :] <= q_pos[:, None]
                )

            keys_t = keys.transpose(0, 1).unsqueeze(0)
            values_t = values.transpose(0, 1).unsqueeze(0).contiguous()
            queries = q[q_start:q_stop].transpose(0, 1).unsqueeze(0)
            for start in range(0, n_q, _QUERY_CHUNK):
                stop = min(start + _QUERY_CHUNK, n_q)
                query = queries[:, :, start:stop]
                attn_weights = torch.matmul(query, keys_t.transpose(2, 3)) * self.scaling
                mask = torch.zeros(
                    stop - start, key_len, dtype=attn_weights.dtype, device=device
                ).masked_fill_(~allowed[start:stop], float("-inf"))
                attn_weights = attn_weights + mask[None, None]
                attn_weights = F.softmax(
                    attn_weights, dim=-1, dtype=torch.float32
                ).to(query.dtype)
                attn_output = torch.matmul(attn_weights, values_t)
                outputs.append(
                    attn_output.transpose(1, 2).reshape(stop - start, -1)
                )
        attn_output = torch.cat(outputs, dim=0)
        return self.o_proj(attn_output)


class GlmMoeDsaDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = GlmMoeDsaAttention(config)
        self.mlp_layer_types = list(getattr(config, "mlp_layer_types", []) or [])
        if layer_idx < len(self.mlp_layer_types):
            sparse = self.mlp_layer_types[layer_idx] == "sparse"
        else:
            sparse = layer_idx >= config.first_k_dense_replace
        if sparse:
            self.mlp = GlmMoeDsaMoE(config)
        else:
            self.mlp = GlmMoeDsaMLP(config, config.intermediate_size)
        self.input_layernorm = GlmMoeDsaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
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
        return residual + hidden_states


class GlmMoeDsaModel(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                GlmMoeDsaDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = GlmMoeDsaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        rope_params = getattr(config, "rope_parameters", None) or {}
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        rope_dim = int(head_dim * rope_params.get("partial_rotary_factor", 1.0))
        base = rope_params.get("rope_theta", getattr(config, "rope_theta", 10000))
        self.rotary_emb = GlmMoeDsaRotaryEmbedding(rope_dim, base)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(positions, hidden_states.dtype)
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states, cos, sin)
        return self.norm(hidden_states)


class GlmMoeDsaForCausalLM(nn.Module):
    packed_modules_mapping: dict = {}

    def __init__(self, config) -> None:
        super().__init__()
        self.model = GlmMoeDsaModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)
