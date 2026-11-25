import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from transformers import Qwen3Config

from nanovllm.layers.attention import Attention, store_kvcache
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from nanovllm.utils.context import get_context


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class Qwen3RMSNorm(nn.Module):
    """transformers.models.qwen3.modeling_qwen3.Qwen3RMSNorm 的原样实现（不走编译路径）。"""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(input_dtype)


class Qwen3RotaryEmbedding(nn.Module):
    """与 Qwen3RotaryEmbedding 一致：CPU 建频率，fp32 相位，cos/sin 再降到模型类型。"""

    def __init__(self, head_dim: int, max_position: int, base: float) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_position = max_position
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, head_dim, 2, dtype=torch.int64, device="cpu").to(
                    dtype=torch.float
                )
                / head_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        inv_freq = self.inv_freq.to(device=positions.device, dtype=torch.float32)
        inv_freq_expanded = inv_freq[None, :, None].float()
        position_ids_expanded = positions.reshape(1, 1, -1).to(dtype=torch.float32)
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()
        sin = emb.sin()
        return cos[0].to(dtype), sin[0].to(dtype)


class Qwen3PagedAttention(Attention):
    """写引擎分页 KV，读回后按原生 sdpa 的调用形状算注意力。"""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        if self.k_cache.numel() and self.v_cache.numel():
            store_kvcache(k, v, self.k_cache, self.v_cache, context.slot_mapping)
        return self.forward_torch(q, k, v)

    def forward_torch(self, q, k, v):
        context = get_context()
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
            k_offsets = None

        repeats = self.num_heads // self.num_kv_heads
        outputs = []
        for i, length in enumerate(lengths):
            qi = q[q_offsets[i]:q_offsets[i + 1]]
            count = qi.shape[0]
            if context.block_tables is not None:
                block_size = self.k_cache.size(1)
                blocks = context.block_tables[i, : (length + block_size - 1) // block_size].long()
                ki = self.k_cache[blocks].flatten(0, 1)[:length]
                vi = self.v_cache[blocks].flatten(0, 1)[:length]
            else:
                ki = k[k_offsets[i]:k_offsets[i + 1]][:length]
                vi = v[k_offsets[i]:k_offsets[i + 1]][:length]

            query = qi.transpose(0, 1).unsqueeze(0)
            key = ki.transpose(0, 1).unsqueeze(0)
            value = vi.transpose(0, 1).unsqueeze(0)

            if count > 1 and count < length:
                # 分段续算：带显式因果遮罩，等价于原生的 4D bool 遮罩分支
                pos = torch.arange(count, device=qi.device) + (length - count)
                mask = torch.arange(length, device=qi.device)[None, :] <= pos[:, None]
                key = key.repeat_interleave(repeats, dim=1)
                value = value.repeat_interleave(repeats, dim=1)
                out = F.scaled_dot_product_attention(
                    query, key, value,
                    attn_mask=mask[None, None],
                    dropout_p=0.0,
                    scale=self.scale,
                )
            else:
                out = F.scaled_dot_product_attention(
                    query, key, value,
                    attn_mask=None,
                    dropout_p=0.0,
                    scale=self.scale,
                    is_causal=count > 1 and count == length,
                    enable_gqa=True,
                )
            outputs.append(out[0].transpose(0, 1))

        result = torch.cat(outputs, dim=0)
        return result if context.is_prefill else result.unsqueeze(1)


class Qwen3Attention(nn.Module):

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // self.total_num_heads
        )
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.qkv_bias = bool(getattr(config, "attention_bias", False))

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=self.qkv_bias,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=self.qkv_bias,
        )
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn = Qwen3PagedAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        widths = (self.q_size, self.kv_size, self.kv_size)
        weights = self.qkv_proj.weight.split(widths, dim=0)
        if self.qkv_proj.bias is not None:
            biases = self.qkv_proj.bias.split(widths, dim=0)
        else:
            biases = (None, None, None)
        q, k, v = (
            F.linear(hidden_states, w, b) for w, b in zip(weights, biases)
        )

        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)

        cos = cos[:, None, :]
        sin = sin[:, None, :]
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)

        o = self.attn(q, k, v)
        return self.o_proj(o.flatten(1, -1))


class Qwen3MLP(nn.Module):

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        assert config.hidden_act == "silu"
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_w, up_w = self.gate_up_proj.weight.chunk(2, dim=0)
        if self.gate_up_proj.bias is not None:
            gate_b, up_b = self.gate_up_proj.bias.chunk(2, dim=0)
        else:
            gate_b, up_b = None, None
        gate = F.linear(x, gate_w, gate_b)
        up = F.linear(x, up_w, up_b)
        return self.down_proj(F.silu(gate) * up)


class Qwen3DecoderLayer(nn.Module):

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3Attention(config)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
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
        hidden_states = residual + hidden_states
        return hidden_states


class Qwen3Model(nn.Module):

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        self.rotary_emb = Qwen3RotaryEmbedding(
            head_dim,
            config.max_position_embeddings,
            getattr(config, "rope_theta", 1000000),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(positions, hidden_states.dtype)
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states, cos, sin)
        hidden_states = self.norm(hidden_states)
        return hidden_states


class Qwen3ForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)
