import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.layers.attention import Attention
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from nanovllm.layers.linear import (
    QKVParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from nanovllm.utils.context import get_context


class Qwen3RMSNorm(nn.Module):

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


class Qwen3PagedAttention(Attention):
    """Engine paged KV attention with an eager torch path matching HF sdpa."""

    def forward_torch(self, q, k, v):
        ctx = get_context()
        outputs = []
        if ctx.is_prefill:
            q_offsets = ctx.cu_seqlens_q_list
            k_offsets = ctx.cu_seqlens_k_list
            if q_offsets is None:
                q_offsets = ctx.cu_seqlens_q.tolist()
            if k_offsets is None:
                k_offsets = ctx.cu_seqlens_k.tolist()
            for i in range(len(q_offsets) - 1):
                q_start = q_offsets[i]
                q_end = q_offsets[i + 1]
                k_start = k_offsets[i]
                k_end = k_offsets[i + 1]
                q_i = q[q_start:q_end]
                if ctx.block_tables is not None:
                    k_len = int(k_end - k_start)
                    block_size = self.k_cache.size(1)
                    n_blocks = (k_len + block_size - 1) // block_size
                    blocks = ctx.block_tables[i, :n_blocks].long()
                    k_i = self.k_cache[blocks].flatten(0, 1)[:k_len]
                    v_i = self.v_cache[blocks].flatten(0, 1)[:k_len]
                else:
                    k_i = k[k_start:k_end]
                    v_i = v[k_start:k_end]
                outputs.append(self._attend(q_i, k_i, v_i))
            return torch.cat(outputs, dim=0)

        lengths = ctx.context_lens_list
        if lengths is None:
            lengths = ctx.context_lens.tolist()
        for i, length in enumerate(lengths):
            length = int(length)
            q_i = q[i:i + 1]
            if ctx.block_tables is not None:
                block_size = self.k_cache.size(1)
                n_blocks = (length + block_size - 1) // block_size
                blocks = ctx.block_tables[i, :n_blocks].long()
                k_i = self.k_cache[blocks].flatten(0, 1)[:length]
                v_i = self.v_cache[blocks].flatten(0, 1)[:length]
            else:
                k_i = k[i:i + 1]
                v_i = v[i:i + 1]
            outputs.append(self._attend(q_i, k_i, v_i))
        return torch.cat(outputs, dim=0).unsqueeze(1)

    def _attend(self, q_i, k_i, v_i):
        q_len = q_i.size(0)
        k_len = k_i.size(0)
        repeats = self.num_heads // self.num_kv_heads
        if repeats > 1:
            k_h = k_i.repeat_interleave(repeats, dim=1)
            v_h = v_i.repeat_interleave(repeats, dim=1)
        else:
            k_h = k_i
            v_h = v_i
        key = k_h.transpose(0, 1).contiguous().unsqueeze(0)
        value = v_h.transpose(0, 1).contiguous().unsqueeze(0)
        chunk = 128
        outputs = []
        for start in range(0, q_len, chunk):
            q_chunk = q_i[start:start + chunk]
            c_len = q_chunk.size(0)
            query = q_chunk.transpose(0, 1).unsqueeze(0)
            if c_len == 1:
                out = F.scaled_dot_product_attention(
                    query, key, value,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=self.scale,
                    enable_gqa=repeats > 1,
                )
            else:
                positions = torch.arange(start, start + c_len, device=q_i.device) + (k_len - q_len)
                mask = (torch.arange(k_len, device=q_i.device)[None, :] <= positions[:, None])[None, None]
                out = F.scaled_dot_product_attention(
                    query, key, value,
                    attn_mask=mask,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=self.scale,
                    enable_gqa=False,
                )
            outputs.append(out[0].transpose(0, 1))
        return torch.cat(outputs, dim=0)


class Qwen3Attention(nn.Module):

    def __init__(self, config):
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = config.num_attention_heads
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // self.total_num_heads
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

        rope_theta = getattr(config, "rope_theta", 1000000)
        rope_scaling = getattr(config, "rope_scaling", None)
        if isinstance(rope_scaling, dict):
            rope_theta = rope_scaling.get("rope_theta", rope_theta)
        dim = self.head_dim
        inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, dim, 2, dtype=torch.int64, device="cpu").to(dtype=torch.float32) / dim)
        )
        if torch.cuda.is_available():
            rope_device = torch.device("cuda", torch.cuda.current_device())
        else:
            rope_device = torch.device("cpu")
        self.register_buffer("inv_freq", inv_freq.to(rope_device), persistent=False)

    def _apply_rope(self, positions, q, k):
        dtype = q.dtype
        pos = positions.float()
        freqs = (self.inv_freq.view(1, -1, 1) @ pos.view(1, 1, -1))[0].T
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype)[:, None, :]
        sin = emb.sin().to(dtype)[:, None, :]

        def rotate(x):
            x1 = x[..., : x.shape[-1] // 2]
            x2 = x[..., x.shape[-1] // 2 :]
            return (x * cos) + (torch.cat((-x2, x1), dim=-1) * sin)

        return rotate(q), rotate(k)

    def forward(self, positions, hidden_states):
        weight = self.qkv_proj.weight
        bias = self.qkv_proj.bias
        q_weight = weight.narrow(0, 0, self.q_size)
        k_weight = weight.narrow(0, self.q_size, self.kv_size)
        v_weight = weight.narrow(0, self.q_size + self.kv_size, self.kv_size)
        if bias is None:
            q = F.linear(hidden_states, q_weight)
            k = F.linear(hidden_states, k_weight)
            v = F.linear(hidden_states, v_weight)
        else:
            q = F.linear(hidden_states, q_weight, bias.narrow(0, 0, self.q_size))
            k = F.linear(hidden_states, k_weight, bias.narrow(0, self.q_size, self.kv_size))
            v = F.linear(hidden_states, v_weight, bias.narrow(0, self.q_size + self.kv_size, self.kv_size))

        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self._apply_rope(positions, q, k)
        o = self.attn(q, k, v)
        return self.o_proj(o.flatten(1, -1))


class Qwen3MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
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

    def forward(self, x):
        gate_weight, up_weight = self.gate_up_proj.weight.chunk(2, dim=0)
        gate = F.linear(x, gate_weight)
        up = F.linear(x, up_weight)
        return self.down_proj(F.silu(gate) * up)


class Qwen3DecoderLayer(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.self_attn = Qwen3Attention(config)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions, hidden_states):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class Qwen3Model(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states)
        return self.norm(hidden_states)


class Qwen3ForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, config):
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states)
