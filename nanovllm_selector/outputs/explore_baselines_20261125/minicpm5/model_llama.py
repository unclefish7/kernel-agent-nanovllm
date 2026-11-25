import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist

from nanovllm.layers.attention import Attention, store_kvcache
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from nanovllm.utils.context import get_context


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    # 与参考图一致：按最后一维前后两半配对旋转（chunk(2) 写法，不是交错式）
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class LlamaRMSNorm(RMSNorm):
    """HF LlamaRMSNorm 的逐步等价实现。

    父类的 rms_forward 走 torch.compile，且 add_rms_forward 在 fp32 里做残差相加；
    参考图是先以模型类型做 residual + hidden，再转 fp32 求均方。这里覆盖 rms_forward，
    残差加法留在模型 forward 里按 bf16 执行。
    """

    def rms_forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(input_dtype)


class LlamaRotaryEmbedding(nn.Module):
    """按参考图生成 cos/sin：CPU 上算 inv_freq（fp32），移到设备后用 fp32 matmul 取相位，
    cos/sin 转回 Q/K 的类型，旋转本身也在 Q/K 的类型里做。"""

    def __init__(self, head_dim: int, max_position_embeddings: int, base: float) -> None:
        super().__init__()
        self.max_position_embeddings = max_position_embeddings
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.int64)
                                   .to(device="cpu", dtype=torch.float) / head_dim))
        try:
            device = torch.get_default_device()
        except AttributeError:
            device = torch.device("cpu")
        self.register_buffer("inv_freq", inv_freq.to(device=device), persistent=False)

    def forward(self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor):
        dtype = query.dtype
        inv_freq = self.inv_freq.to(device=query.device, dtype=torch.float32)
        freqs = (inv_freq.view(1, -1, 1) @ positions.float().view(1, 1, -1))[0].T
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype).unsqueeze(1)
        sin = emb.sin().to(dtype).unsqueeze(1)
        query = (query * cos) + (rotate_half(query) * sin)
        key = (key * cos) + (rotate_half(key) * sin)
        return query, key


class LlamaPagedAttention(Attention):
    """分页 KV 的读/写入口固定不变，注意力本身逐请求复现参考图的 SDPA 调用。"""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        context = get_context()
        if self.k_cache.numel() and self.v_cache.numel():
            store_kvcache(k, v, self.k_cache, self.v_cache, context.slot_mapping)
        return self.attention_torch(q, k, v, context)

    def attention_torch(self, q, k, v, context):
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
        outputs = []
        for i, length in enumerate(lengths):
            start, stop = q_offsets[i], q_offsets[i + 1]
            count = stop - start
            query = q[start:stop].transpose(0, 1).unsqueeze(0)
            if context.block_tables is None:
                key = k[k_offsets[i]:k_offsets[i + 1]]
                value = v[k_offsets[i]:k_offsets[i + 1]]
            else:
                block_size = self.k_cache.size(1)
                blocks = context.block_tables[i, :(length + block_size - 1) // block_size].long()
                key = self.k_cache[blocks].flatten(0, 1)[:length]
                value = self.v_cache[blocks].flatten(0, 1)[:length]
            key = key.transpose(0, 1).unsqueeze(0).contiguous()
            value = value.transpose(0, 1).unsqueeze(0).contiguous()
            if count == 1:
                # 单查询词元（decode，或长度为 1 的段）：无遮罩、is_causal=False、GQA 直接交给 sdpa
                out = F.scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0,
                                                     scale=self.scale, is_causal=False, enable_gqa=True)
            elif count == length:
                # 整段预填：参考图不建遮罩，用 is_causal=True + enable_gqa
                out = F.scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0,
                                                     scale=self.scale, is_causal=True, enable_gqa=True)
            else:
                # 续算段（分块预填 / 前缀命中）：布尔 4D 遮罩，K/V 按组展开，is_causal=False
                pos = torch.arange(count, device=q.device) + (length - count)
                mask = (torch.arange(length, device=q.device)[None, :] <= pos[:, None])[None, None]
                repeats = self.num_heads // self.num_kv_heads
                key = key.repeat_interleave(repeats, dim=1)
                value = value.repeat_interleave(repeats, dim=1)
                out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, dropout_p=0.0,
                                                     scale=self.scale, is_causal=False)
            outputs.append(out[0].transpose(0, 1))
        result = torch.cat(outputs, dim=0)
        return result if context.is_prefill else result.unsqueeze(1)


class LlamaAttention(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        qkv_bias = bool(getattr(config, "attention_bias", False))
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=qkv_bias,
        )
        self.rotary_emb = LlamaRotaryEmbedding(
            self.head_dim,
            config.max_position_embeddings,
            getattr(config, "rope_theta", 10000.0),
        )
        self.attn = LlamaPagedAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        widths = (self.q_size, self.kv_size, self.kv_size)
        weights = self.qkv_proj.weight.split(widths, dim=0)
        if self.qkv_proj.bias is not None:
            biases = self.qkv_proj.bias.split(widths, dim=0)
        else:
            biases = (None, None, None)
        q, k, v = (F.linear(hidden_states, w, b) for w, b in zip(weights, biases))
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v)
        return self.o_proj(o.flatten(1, -1))


class LlamaMLP(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        mlp_bias = bool(getattr(config, "mlp_bias", False))
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=mlp_bias,
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=mlp_bias,
        )
        assert config.hidden_act == "silu"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_w, up_w = self.gate_up_proj.weight.chunk(2, dim=0)
        if self.gate_up_proj.bias is not None:
            gate_b, up_b = self.gate_up_proj.bias.chunk(2, dim=0)
        else:
            gate_b = up_b = None
        gate = F.linear(x, gate_w, gate_b)
        up = F.linear(x, up_w, up_b)
        return self.down_proj(F.silu(gate) * up)


class LlamaDecoderLayer(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.self_attn = LlamaAttention(config)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        # 残差按参考图在模型类型下相加，然后才归一化
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class LlamaModel(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([LlamaDecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states)
        return self.norm(hidden_states)


class LlamaForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, config) -> None:
        super().__init__()
        self.model = LlamaModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)
