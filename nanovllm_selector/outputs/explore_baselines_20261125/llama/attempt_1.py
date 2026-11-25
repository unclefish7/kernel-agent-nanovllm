import math

import torch
from torch import nn
from torch.nn import functional as F

from nanovllm.layers.attention import store_kvcache
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.utils.context import get_context


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # cos/sin are [1, L, D]; HF inserts the head dimension at dim 1.
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _compute_rope_inv_freq(config):
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        head_dim = config.hidden_size // config.num_attention_heads
    base = config.rope_theta

    # HF builds the reference frequency table on CPU in float32.
    inv_freq = 1.0 / (
        base
        ** (
            torch.arange(0, head_dim, 2, dtype=torch.int64, device="cpu").to(
                dtype=torch.float
            )
            / head_dim
        )
    )

    scaling = getattr(config, "rope_scaling", None)
    if isinstance(scaling, dict):
        rope_type = scaling.get("rope_type", scaling.get("type"))
    else:
        rope_type = "default"

    attention_scaling = 1.0
    if rope_type == "llama3":
        factor = scaling["factor"]
        low_freq_factor = scaling["low_freq_factor"]
        high_freq_factor = scaling["high_freq_factor"]
        old_context_len = scaling["original_max_position_embeddings"]

        low_freq_wavelen = old_context_len / low_freq_factor
        high_freq_wavelen = old_context_len / high_freq_factor
        wavelen = 2 * math.pi / inv_freq

        inv_freq_llama = torch.where(
            wavelen > low_freq_wavelen, inv_freq / factor, inv_freq
        )
        smooth_factor = (old_context_len / wavelen - low_freq_factor) / (
            high_freq_factor - low_freq_factor
        )
        smoothed_inv_freq = (
            (1 - smooth_factor) * inv_freq_llama / factor
            + smooth_factor * inv_freq_llama
        )
        is_medium_freq = ~(wavelen < high_freq_wavelen) * ~(
            wavelen > low_freq_wavelen
        )
        inv_freq = torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)

    return inv_freq, attention_scaling


class LlamaRotaryEmbedding(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        inv_freq, self.attention_scaling = _compute_rope_inv_freq(config)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        inv_freq = self.inv_freq.to(positions.device)
        inv_freq_expanded = inv_freq[None, :, None].float().expand(1, -1, 1)
        position_ids_expanded = positions.reshape(1, 1, -1).float()

        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype), sin.to(dtype)


class LlamaRMSNorm(nn.Module):

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(
            variance + self.variance_epsilon
        )
        return self.weight * hidden_states.to(input_dtype)


class LlamaMLP(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        mlp_bias = getattr(config, "mlp_bias", False)
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=mlp_bias
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=mlp_bias
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=mlp_bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LlamaAttention(nn.Module):

    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.head_dim = getattr(config, "head_dim", None)
        if self.head_dim is None:
            self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_kv_heads = self.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = self.head_dim ** -0.5

        attention_bias = getattr(config, "attention_bias", False)
        self.q_proj = nn.Linear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            bias=attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            bias=attention_bias,
        )

        # The engine binds paged KV cache tensors to these two attributes.
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_len: int,
        block_table: torch.Tensor | None,
        slot_mapping: torch.Tensor | None,
    ) -> torch.Tensor:
        length = hidden_states.shape[0]

        q = self.q_proj(hidden_states).view(
            1, length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = self.k_proj(hidden_states).view(
            1, length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(hidden_states).view(
            1, length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        k_cache, v_cache = self.k_cache, self.v_cache

        if (
            k_cache.numel()
            and v_cache.numel()
            and slot_mapping is not None
            and slot_mapping.numel() == length
        ):
            # store_kvcache wants [tokens, kv_heads, head_dim].
            k_store = k[0].transpose(0, 1).contiguous()
            v_store = v[0].transpose(0, 1).contiguous()
            store_kvcache(k_store, v_store, k_cache, v_cache, slot_mapping)

        if block_table is not None and k_cache.numel():
            block_size = k_cache.size(1)
            num_blocks = (kv_len + block_size - 1) // block_size
            blocks = block_table[:num_blocks].long()
            key = k_cache[blocks].flatten(0, 1)[:kv_len]
            value = v_cache[blocks].flatten(0, 1)[:kv_len]
            key = key.transpose(0, 1).unsqueeze(0).contiguous()
            value = value.transpose(0, 1).unsqueeze(0).contiguous()
        else:
            key, value = k, v
            kv_len = length

        if length > 1 and kv_len > length:
            # Chunked prefill / prefix continuation: HF materializes a bool
            # causal mask and repeats KV instead of using is_causal/enable_gqa.
            kv_idx = torch.arange(kv_len, device=q.device)
            mask = (kv_idx[None, :] <= positions[:, None])[None, None]
            key = repeat_kv(key, self.num_key_value_groups)
            value = repeat_kv(value, self.num_key_value_groups)
            output = F.scaled_dot_product_attention(
                q,
                key,
                value,
                attn_mask=mask,
                dropout_p=0.0,
                scale=self.scaling,
                is_causal=False,
            )
        else:
            output = F.scaled_dot_product_attention(
                q,
                key,
                value,
                attn_mask=None,
                dropout_p=0.0,
                scale=self.scaling,
                is_causal=length > 1,
                enable_gqa=True,
            )

        output = output.transpose(1, 2).contiguous().reshape(length, -1)
        return self.o_proj(output)


class LlamaDecoderLayer(nn.Module):

    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = LlamaAttention(config, layer_idx)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = LlamaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_len: int,
        block_table: torch.Tensor | None,
        slot_mapping: torch.Tensor | None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states, positions, cos, sin, kv_len, block_table, slot_mapping
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class LlamaModel(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        self.layers = nn.ModuleList(
            [
                LlamaDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        ctx = get_context()
        input_ids = input_ids.reshape(-1)
        positions = positions.reshape(-1)

        if ctx.is_prefill:
            q_offsets = ctx.cu_seqlens_q_list
            if q_offsets is None:
                q_offsets = ctx.cu_seqlens_q.tolist()
            k_offsets = ctx.cu_seqlens_k_list
            if k_offsets is None:
                k_offsets = ctx.cu_seqlens_k.tolist()
            lengths_q = [
                q_offsets[i + 1] - q_offsets[i]
                for i in range(len(q_offsets) - 1)
            ]
            lengths_k = [
                k_offsets[i + 1] - k_offsets[i]
                for i in range(len(k_offsets) - 1)
            ]
        else:
            lengths_k = ctx.context_lens_list
            if lengths_k is None:
                lengths_k = ctx.context_lens.tolist()
            lengths_q = [1] * len(lengths_k)

        outputs = []
        start = 0
        for i, q_len in enumerate(lengths_q):
            end = start + q_len

            hidden_states = self.embed_tokens(input_ids[start:end])
            request_positions = positions[start:end]
            cos, sin = self.rotary_emb(request_positions, hidden_states.dtype)

            block_table = None
            if ctx.block_tables is not None:
                block_table = ctx.block_tables[i]

            slot_mapping = None
            if ctx.slot_mapping is not None:
                slot_mapping = ctx.slot_mapping[start:end]

            for layer in self.layers:
                hidden_states = layer(
                    hidden_states,
                    request_positions,
                    cos,
                    sin,
                    lengths_k[i],
                    block_table,
                    slot_mapping,
                )

            outputs.append(self.norm(hidden_states))
            start = end

        return torch.cat(outputs, dim=0)


class LlamaForCausalLM(nn.Module):
    packed_modules_mapping = {}

    def __init__(self, config) -> None:
        super().__init__()
        self.model = LlamaModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)
