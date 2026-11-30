import torch
from torch import nn
import torch.nn.functional as F

from nanovllm.layers.attention import Attention, store_kvcache
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.utils.context import get_context

# 只影响分块与显存，不改变逐行结果；取足够大以免在验收长度上切分归约
_QUERY_CHUNK = 4096
_DECODE_CHUNK = 64


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # 与原生 apply_rotary_pos_emb 相同：split-half，先各自乘再相加
    return (x * cos) + (_rotate_half(x) * sin)


def _finite(x: torch.Tensor) -> torch.Tensor:
    """把未初始化缓存页里的 nan/inf 归零；这些位置随后都会被掩码，不影响有效列。"""
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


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
    """频率在 CPU 上以 fp32 建表，相位在目标设备用 fp32 算，再转回 Q/K 类型。"""

    def __init__(self, dim: int, base: float) -> None:
        super().__init__()
        self.attention_scaling = 1.0
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, dim, 2, dtype=torch.int64).to(
                    device="cpu", dtype=torch.float
                )
                / dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        inv_freq = self.inv_freq.float().to(device=positions.device)
        freqs = (inv_freq.view(1, -1, 1) @ positions.float().view(1, 1, -1))[0].T
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype), sin.to(dtype)


class GlmMoeDsaMLP(nn.Module):
    def __init__(self, config, intermediate_size: int | None = None) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = (
            config.intermediate_size if intermediate_size is None else intermediate_size
        )
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GlmMoeDsaTopkRouter(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob

        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, config.hidden_size)))
        self.register_buffer(
            "e_score_correction_bias",
            torch.zeros((self.n_routed_experts), dtype=torch.float32),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.view(-1, self.config.hidden_size)
        return F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))


class _GlmMoeDsaExpert(nn.Module):
    """单个专家；参数名与 checkpoint 的 experts.{i}.gate_proj/up_proj/down_proj 对齐。"""

    def __init__(self, config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.moe_intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.moe_intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.moe_intermediate_size, config.hidden_size, bias=False
        )


class GlmMoeDsaNaiveMoe(nn.ModuleList):
    """专家集合。原生把 gate/up 合成一次 GEMM 再 chunk；
    这里在 forward 内拼接权重复现同一次计算，装载仍按 checkpoint 的逐专家名字。"""

    def __init__(self, config) -> None:
        super().__init__(
            [_GlmMoeDsaExpert(config) for _ in range(config.n_routed_experts)]
        )
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        # 专家加权贡献以 FP32 累加，合并后再舍入到隐藏向量的类型。
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            expert = self[expert_idx]
            gate_up_weight = torch.cat(
                (expert.gate_proj.weight, expert.up_proj.weight), dim=0
            )
            gate, up = F.linear(current_state, gate_up_weight).chunk(2, dim=-1)
            current_hidden_states = F.silu(gate) * up
            current_hidden_states = F.linear(
                current_hidden_states, expert.down_proj.weight
            )
            current_hidden_states = current_hidden_states * top_k_weights[
                token_idx, top_k_pos, None
            ]
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )

        return final_hidden_states.to(hidden_states.dtype)


class GlmMoeDsaMoE(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.experts = GlmMoeDsaNaiveMoe(config)
        self.gate = GlmMoeDsaTopkRouter(config)
        self.shared_experts = GlmMoeDsaMLP(
            config, config.moe_intermediate_size * config.n_shared_experts
        )
        self.n_routed_experts = config.n_routed_experts
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.top_k = config.num_experts_per_tok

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
            topk_weights /= denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states
        orig_shape = hidden_states.shape
        router_logits = self.gate(hidden_states)
        topk_indices, topk_weights = self.route_tokens_to_experts(router_logits)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        hidden_states = self.experts(hidden_states, topk_indices, topk_weights).view(
            *orig_shape
        )
        hidden_states = hidden_states + self.shared_experts(residuals)
        return hidden_states


class GlmMoeDsaIndexer(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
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
    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.q_lora_rank = config.q_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.attention_bias = config.attention_bias

        self.q_a_proj = nn.Linear(
            config.hidden_size, config.q_lora_rank, bias=config.attention_bias
        )
        self.q_a_layernorm = GlmMoeDsaRMSNorm(config.q_lora_rank)
        self.q_b_proj = nn.Linear(
            config.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False
        )
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            config.kv_lora_rank + self.qk_rope_head_dim,
            bias=config.attention_bias,
        )
        self.kv_a_layernorm = GlmMoeDsaRMSNorm(config.kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            config.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.scaling = self.qk_head_dim ** -0.5
        self.indexer = GlmMoeDsaIndexer(config)

        # 分页缓存布局（每头 64 列，K/V 同宽以共用页池）：
        #   K: [0 : qk_head_dim]         = [k_nope | k_pe]
        #   V: [0 : v_head_dim]          = value
        #      [v_head_dim : index_end]  = 索引器 key（只写 head 0，32 列）
        self.cache_head_dim = self.v_head_dim + self.indexer.head_dim
        self.index_end = self.v_head_dim + self.indexer.head_dim
        assert self.cache_head_dim >= self.qk_head_dim
        self.attn = Attention(
            self.num_heads, self.cache_head_dim, self.scaling, self.num_key_value_heads
        )

    # ---------------- DSA 打分 / top-k ----------------
    def _dsa_selected(self, q, w, k, causal):
        """q[B,S,H,Di], w[B,S,H] fp32, k[B,T,Di], causal[B,S,T] bool -> 选中的 mask。"""
        total = causal.shape[-1]
        topk = min(self.indexer.index_topk, total)
        selected = torch.zeros_like(causal)
        rows = q.shape[1]
        for start in range(0, rows, _QUERY_CHUNK):
            stop = min(start + _QUERY_CHUNK, rows)
            scores = (
                torch.einsum("bshd,btd->bsht", q[:, start:stop].float(), k.float())
                * self.indexer.softmax_scale
            )
            index_scores = torch.einsum("bsht,bsh->bst", scores, w[:, start:stop])
            index_scores = index_scores.masked_fill(~causal[:, start:stop], float("-inf"))
            selected[:, start:stop].scatter_(
                2, index_scores.topk(topk, dim=-1).indices, True
            )
        return selected

    def _attend(self, query, keys, values, allowed):
        """query[1,H,S,D]、keys[1,H,T,D]、values[1,H,T,V]、allowed[1,S,T] -> [S, H*V]"""
        dtype = query.dtype
        mask = torch.zeros(allowed.shape[1:], dtype=dtype, device=query.device)
        mask = mask.masked_fill(~allowed[0], float("-inf"))
        outputs = []
        total_q = query.shape[2]
        for start in range(0, total_q, _QUERY_CHUNK):
            stop = min(start + _QUERY_CHUNK, total_q)
            chunk = query[:, :, start:stop]
            weights = torch.matmul(chunk, keys.transpose(2, 3)) * self.scaling
            weights = weights + mask[None, None, start:stop]
            weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(dtype)
            weights = weights.masked_fill(~allowed[:, None, start:stop], 0.0)
            out = torch.matmul(weights, values)
            outputs.append(out.transpose(1, 2).reshape(stop - start, -1))
        return torch.cat(outputs, dim=0)

    # ---------------- forward ----------------
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        context = get_context()
        num_tokens = hidden_states.shape[0]
        num_heads = self.num_heads
        device = hidden_states.device

        # ===== Query =====
        q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query_states = self.q_b_proj(q_resid).view(num_tokens, num_heads, self.qk_head_dim)
        q_nope, q_pe = torch.split(
            query_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )
        q_pe = _apply_rotary(q_pe, cos.unsqueeze(1), sin.unsqueeze(1))
        query_states = torch.cat((q_nope, q_pe), dim=-1)

        # ===== KV =====
        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_compressed, k_pe = torch.split(
            compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        k_compressed = self.kv_a_layernorm(k_compressed)
        kv_expanded = self.kv_b_proj(k_compressed).view(
            num_tokens, num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope, value_states = torch.split(
            kv_expanded, [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
        k_pe = _apply_rotary(k_pe, cos, sin).unsqueeze(1).expand(
            num_tokens, num_heads, self.qk_rope_head_dim
        )
        key_states = torch.cat((k_nope, k_pe), dim=-1)

        # ===== Indexer =====
        indexer = self.indexer
        q_idx = indexer.wq_b(q_resid).view(num_tokens, indexer.n_heads, indexer.head_dim)
        qi_pe, qi_nope = torch.split(
            q_idx,
            [indexer.qk_rope_head_dim, indexer.head_dim - indexer.qk_rope_head_dim],
            dim=-1,
        )
        qi_pe = _apply_rotary(qi_pe, cos.unsqueeze(1), sin.unsqueeze(1))
        q_idx = torch.cat((qi_pe, qi_nope), dim=-1)

        k_idx = indexer.k_norm(indexer.wk(hidden_states))
        ki_pe, ki_nope = torch.split(
            k_idx,
            [indexer.qk_rope_head_dim, indexer.head_dim - indexer.qk_rope_head_dim],
            dim=-1,
        )
        ki_pe = _apply_rotary(ki_pe, cos, sin)
        k_idx = torch.cat((ki_pe, ki_nope), dim=-1)

        index_weights = indexer.weights_proj(hidden_states).float() * (
            indexer.n_heads ** -0.5
        )

        # ===== 写分页缓存 =====
        k_cache, v_cache = self.attn.k_cache, self.attn.v_cache
        has_cache = k_cache.numel() > 0 and v_cache.numel() > 0
        if has_cache:
            width = self.cache_head_dim
            k_store = torch.zeros(
                num_tokens, num_heads, width, dtype=key_states.dtype, device=device
            )
            k_store[:, :, : self.qk_head_dim] = key_states
            v_store = torch.zeros(
                num_tokens, num_heads, width, dtype=value_states.dtype, device=device
            )
            v_store[:, :, : self.v_head_dim] = value_states
            v_store[:, 0, self.v_head_dim : self.index_end] = k_idx
            store_kvcache(k_store, v_store, k_cache, v_cache, context.slot_mapping)

        use_cache = has_cache and context.block_tables is not None
        block_size = k_cache.size(1) if has_cache else 1
        outputs = []

        # ===================== prefill =====================
        if context.is_prefill:
            q_offsets = getattr(context, "cu_seqlens_q_list", None)
            k_offsets = getattr(context, "cu_seqlens_k_list", None)
            if q_offsets is None:
                q_offsets = context.cu_seqlens_q.tolist()
            if k_offsets is None:
                k_offsets = context.cu_seqlens_k.tolist()

            for i in range(len(q_offsets) - 1):
                q_start, q_stop = q_offsets[i], q_offsets[i + 1]
                n_q = q_stop - q_start
                if n_q <= 0:
                    continue
                key_len = k_offsets[i + 1] - k_offsets[i]

                if use_cache:
                    n_blocks = (key_len + block_size - 1) // block_size
                    blocks = context.block_tables[i, :n_blocks].long()
                    kk = k_cache[blocks].flatten(0, 1)[:key_len]
                    vv = v_cache[blocks].flatten(0, 1)[:key_len]
                    keys = kk[:, :, : self.qk_head_dim].contiguous()
                    values = vv[:, :, : self.v_head_dim].contiguous()
                    index_keys = vv[:, 0, self.v_head_dim : self.index_end].contiguous()
                else:
                    k_start = k_offsets[i]
                    keys = key_states[k_start : k_start + key_len].contiguous()
                    values = value_states[k_start : k_start + key_len].contiguous()
                    index_keys = k_idx[k_start : k_start + key_len].contiguous()

                q_pos = positions[q_start:q_stop]
                causal = torch.arange(key_len, device=device)[None, :] <= q_pos[:, None]
                if key_len > indexer.index_topk:
                    causal = causal & self._dsa_selected(
                        q_idx[q_start:q_stop].unsqueeze(0),
                        index_weights[q_start:q_stop].unsqueeze(0),
                        index_keys.unsqueeze(0),
                        causal.unsqueeze(0),
                    )[0]

                query = query_states[q_start:q_stop].transpose(0, 1).unsqueeze(0)
                k_expand = keys.transpose(0, 1).unsqueeze(0)
                v_expand = values.transpose(0, 1).unsqueeze(0)
                outputs.append(
                    self._attend(
                        query.contiguous(),
                        k_expand.contiguous(),
                        v_expand.contiguous(),
                        causal.unsqueeze(0),
                    )
                )

        # ===================== decode =====================
        else:
            context_lens = context.context_lens
            batch = context_lens.shape[0]
            cur = context_lens.long()
            if use_cache:
                total_len = context.block_tables.shape[1] * block_size
            else:
                total_len = 1
            key_pos = torch.arange(total_len, device=device)[None, :]

            for start in range(0, batch, _DECODE_CHUNK):
                stop = min(start + _DECODE_CHUNK, batch)
                rows = stop - start
                if use_cache:
                    blocks = context.block_tables[start:stop].long().clamp_(min=0)
                    kk = _finite(k_cache[blocks].flatten(1, 2))
                    vv = _finite(v_cache[blocks].flatten(1, 2))
                    keys = kk[..., : self.qk_head_dim].contiguous()
                    values = vv[..., : self.v_head_dim].contiguous()
                    index_keys = vv[:, :, 0, self.v_head_dim : self.index_end].contiguous()
                else:
                    keys = key_states[start:stop].unsqueeze(1).contiguous()
                    values = value_states[start:stop].unsqueeze(1).contiguous()
                    index_keys = k_idx[start:stop].unsqueeze(1).contiguous()

                allowed = key_pos <= (cur[start:stop, None] - 1)
                if total_len > indexer.index_topk:
                    allowed = allowed & self._dsa_selected(
                        q_idx[start:stop].unsqueeze(1),
                        index_weights[start:stop].unsqueeze(1),
                        index_keys,
                        allowed.unsqueeze(1),
                    )[:, 0]

                query = query_states[start:stop].unsqueeze(2).contiguous()
                k_expand = keys.transpose(1, 2).contiguous()
                v_expand = values.transpose(1, 2).contiguous()
                mask = torch.zeros(rows, total_len, dtype=query.dtype, device=device)
                mask = mask.masked_fill(~allowed, float("-inf"))
                weights = torch.matmul(query, k_expand.transpose(2, 3)) * self.scaling
                weights = weights + mask[:, None, None]
                weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
                weights = weights.masked_fill(~allowed[:, None, None], 0.0)
                out = torch.matmul(weights, v_expand)
                outputs.append(out[:, :, 0, :].reshape(rows, -1))

        attn_output = torch.cat(outputs, dim=0)
        return self.o_proj(attn_output)


class GlmMoeDsaDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = GlmMoeDsaAttention(config, layer_idx)

        layer_types = list(getattr(config, "mlp_layer_types", None) or [])
        if layer_idx < len(layer_types):
            is_sparse = layer_types[layer_idx] == "sparse"
        else:
            is_sparse = layer_idx >= getattr(config, "first_k_dense_replace", 0)
        if is_sparse:
            self.mlp = GlmMoeDsaMoE(config)
        else:
            self.mlp = GlmMoeDsaMLP(config)

        self.input_layernorm = GlmMoeDsaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = GlmMoeDsaRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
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
        self.norm = GlmMoeDsaRMSNorm(config.hidden_size, config.rms_norm_eps)

        rope_params = getattr(config, "rope_parameters", None) or {}
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        partial_rotary_factor = rope_params.get("partial_rotary_factor", 1.0)
        dim = int(head_dim * partial_rotary_factor)
        base = rope_params.get("rope_theta", getattr(config, "rope_theta", 10000.0))
        self.rotary_emb = GlmMoeDsaRotaryEmbedding(dim, base)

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
