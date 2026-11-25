"""Lfm2ForCausalLM for nano-vLLM.

逐位对齐 transformers 4.57 `Lfm2ForCausalLM` 的 sdpa 前向（ROCm / MI100，无 causal_conv1d）：
  * 层内结构：residual = h; h = mixer(norm(h)); h = h + residual; h = h + ffn(ffn_norm(h))
  * RMSNorm：fp32 求均方与归一化，转回输入 dtype 后再乘 bf16 权重
  * prefill（cache_position[0] == 0）短卷积走 fp32 累加，与 `F.conv1d` 逐位相同
  * decode 短卷积严格按 HF slow_forward 顺序：先 roll(-1) 并把当前词元写到 min(pos, L-1) 列，
    再用更新后的状态做 bf16 乘积求和
  * RoPE 由 CPU 上以 fp32 建的 inv_freq 生成，cos/sin 转回 bf16 后在输入 dtype 内旋转
  * 注意力：prefill 走 is_causal + enable_gqa（无 mask）；decode 走 repeat_kv + 全 True bool mask
"""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from nanovllm.layers.attention import store_kvcache
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from nanovllm.layers.request_state import (
    RequestStateSpec,
    read_request_state,
    write_request_state,
)
from nanovllm.utils.context import get_context


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [T, H, D]；cos/sin: [T, D]，已经是 x.dtype
    return (x * cos.unsqueeze(1)) + (_rotate_half(x) * sin.unsqueeze(1))


def _intermediate_size(config) -> int:
    intermediate_size = config.intermediate_size
    if getattr(config, "block_auto_adjust_ff_dim", False):
        intermediate_size = int(2 * intermediate_size / 3)
        multiplier = getattr(config, "block_ffn_dim_multiplier", None)
        if multiplier is not None:
            intermediate_size = int(multiplier * intermediate_size)
            multiple_of = config.block_multiple_of
            intermediate_size = multiple_of * (
                (intermediate_size + multiple_of - 1) // multiple_of
            )
    return intermediate_size


class Lfm2RMSNorm(nn.Module):
    """T5 风格 RMSNorm：fp32 归一化 → 转回输入 dtype → 乘权重。"""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(input_dtype)


class Lfm2RotaryEmbedding(nn.Module):

    def __init__(self, head_dim: int, base: float, scaling: float = 1.0) -> None:
        super().__init__()
        # 与 HF 一致：在 CPU 上以 fp32 建频率，再随张量搬到目标设备
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, head_dim, 2, dtype=torch.int64, device="cpu").float()
                / head_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.attention_scaling = scaling

    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        inv_freq = self.inv_freq.to(device=positions.device, dtype=torch.float32)
        freqs = torch.outer(positions.to(torch.float32), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype), sin.to(dtype)


class Lfm2AttentionCore(nn.Module):
    """分页 KV 读写 + 与 HF sdpa 路径同形的注意力计算。"""

    def __init__(self, num_heads: int, head_dim: int, scale: float, num_kv_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def _cache_kv(self, row: int, length: int):
        block_size = self.k_cache.size(1)
        num_blocks = (length + block_size - 1) // block_size
        blocks = get_context().block_tables[row, :num_blocks].long()
        key = self.k_cache[blocks].flatten(0, 1)[:length]
        value = self.v_cache[blocks].flatten(0, 1)[:length]
        return key, value

    def _prefill(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        ctx = get_context()
        q_offsets = ctx.cu_seqlens_q_list
        k_offsets = ctx.cu_seqlens_k_list
        if q_offsets is None or k_offsets is None:
            q_offsets = ctx.cu_seqlens_q.tolist()
            k_offsets = ctx.cu_seqlens_k.tolist()
        repeats = self.num_heads // self.num_kv_heads
        outputs = []
        for i in range(len(q_offsets) - 1):
            start, end = q_offsets[i], q_offsets[i + 1]
            count = end - start
            length = k_offsets[i + 1] - k_offsets[i]
            query = q[start:end].transpose(0, 1).unsqueeze(0)
            if ctx.block_tables is not None:
                key, value = self._cache_kv(i, length)
            else:
                key = k[k_offsets[i] : k_offsets[i + 1]]
                value = v[k_offsets[i] : k_offsets[i + 1]]
            key = key.transpose(0, 1).unsqueeze(0)
            value = value.transpose(0, 1).unsqueeze(0)
            if count == length:
                # HF: attn_mask 为 None 时 is_causal = q_len > 1，并走 enable_gqa
                out = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=None,
                    dropout_p=0.0,
                    scale=self.scale,
                    is_causal=count > 1,
                    enable_gqa=True,
                )
            else:
                # 有历史 key：HF 走 repeat_kv + 显式 bool mask
                key = key.repeat_interleave(repeats, dim=1)
                value = value.repeat_interleave(repeats, dim=1)
                pos = torch.arange(count, device=q.device) + (length - count)
                mask = (torch.arange(length, device=q.device)[None, :] <= pos[:, None])[None, None]
                out = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=mask,
                    dropout_p=0.0,
                    scale=self.scale,
                    is_causal=False,
                )
            outputs.append(out[0].transpose(0, 1))
        return torch.cat(outputs, dim=0)

    def _decode(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        ctx = get_context()
        lengths = ctx.context_lens_list
        if lengths is None:
            lengths = ctx.context_lens.tolist()
        repeats = self.num_heads // self.num_kv_heads
        outputs = []
        for i, length in enumerate(lengths):
            query = q[i : i + 1].view(1, self.num_heads, 1, self.head_dim)
            if ctx.block_tables is not None:
                key, value = self._cache_kv(i, length)
            else:
                key, value = k[i : i + 1], v[i : i + 1]
            key = key.transpose(0, 1).unsqueeze(0).repeat_interleave(repeats, dim=1)
            value = value.transpose(0, 1).unsqueeze(0).repeat_interleave(repeats, dim=1)
            # 单 query 的因果掩码对全部历史 key 都可见
            mask = torch.ones((1, 1, 1, length), dtype=torch.bool, device=q.device)
            out = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=mask,
                dropout_p=0.0,
                scale=self.scale,
                is_causal=False,
            )
            outputs.append(out[0].transpose(0, 1))
        return torch.cat(outputs, dim=0).unsqueeze(1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        ctx = get_context()
        if self.k_cache.numel() and ctx.slot_mapping is not None:
            store_kvcache(k, v, self.k_cache, self.v_cache, ctx.slot_mapping)
        out = self._prefill(q, k, v) if ctx.is_prefill else self._decode(q, k, v)
        return out.flatten(1, -1)


class Lfm2Attention(nn.Module):

    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = config.num_attention_heads
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
        )
        self.out_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
        )
        self.q_layernorm = Lfm2RMSNorm(self.head_dim, eps=config.norm_eps)
        self.k_layernorm = Lfm2RMSNorm(self.head_dim, eps=config.norm_eps)
        self.attn = Lfm2AttentionCore(
            self.num_heads, self.head_dim, self.scaling, self.num_kv_heads
        )

    def forward(self, cos, sin, hidden_states: torch.Tensor) -> torch.Tensor:
        widths = (self.q_size, self.kv_size, self.kv_size)
        weights = self.qkv_proj.weight.split(widths, dim=0)
        q = F.linear(hidden_states, weights[0])
        k = F.linear(hidden_states, weights[1])
        v = F.linear(hidden_states, weights[2])
        num_tokens = hidden_states.shape[0]
        q = q.view(num_tokens, self.num_heads, self.head_dim)
        k = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        v = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        q = self.q_layernorm(q)
        k = self.k_layernorm(k)
        q = _apply_rotary(q, cos, sin)
        k = _apply_rotary(k, cos, sin)
        return self.out_proj(self.attn(q, k, v))


class Lfm2ShortConv(nn.Module):
    """L_cache 抽头因果短卷积；跨步状态交给引擎的固定请求状态。"""

    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.L_cache = config.conv_L_cache
        self.in_proj = ColumnParallelLinear(
            self.hidden_size, 3 * self.hidden_size, bias=False
        )
        self.out_proj = RowParallelLinear(
            self.hidden_size, self.hidden_size, bias=False
        )
        self.conv = nn.Conv1d(
            in_channels=self.hidden_size,
            out_channels=self.hidden_size,
            kernel_size=self.L_cache,
            groups=self.hidden_size,
            bias=bool(config.conv_bias),
            padding=self.L_cache - 1,
        )
        self.request_state_specs = {
            "conv_state": RequestStateSpec((self.hidden_size, self.L_cache)),
        }

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        bcx = self.in_proj(hidden_states)
        gate, value, x = bcx.split(self.hidden_size, dim=-1)
        bx = gate * x
        weight = self.conv.weight[:, 0, :]
        rows = read_request_state(self, "conv_state")
        ctx = get_context()
        L = self.L_cache

        if ctx.is_prefill:
            offsets = ctx.cu_seqlens_q_list
            if offsets is None:
                offsets = ctx.cu_seqlens_q.tolist()
            weight_f32 = weight.float()
            parts = []
            new_rows = []
            for i in range(len(offsets) - 1):
                start, end = offsets[i], offsets[i + 1]
                count = end - start
                chunk = bx[start:end]
                # signal = [旧状态(L 列) | 本段词元]；新段起点位置为 0，故左侧补零状态
                signal = torch.cat([rows[i].transpose(0, 1), chunk], dim=0)
                acc = None
                for tap in range(L):
                    base = L - 2 + tap
                    term = weight_f32[:, tap].view(1, -1) * signal[base : base + count].float()
                    acc = term if acc is None else acc + term
                parts.append(acc.to(bx.dtype))
                new_rows.append(signal[-L:].transpose(0, 1).contiguous())
            write_request_state(self, "conv_state", torch.stack(new_rows))
            return self.out_proj(value * torch.cat(parts, dim=0))

        # decode：严格按 HF slow_forward 顺序——先滚动写入当前词元，再用更新后的状态卷积
        new_state = rows.roll(shifts=-1, dims=-1)
        column = positions.clamp(0, L - 1).view(-1, 1, 1)
        keep = torch.arange(L, device=rows.device).view(1, 1, L) != column
        new_state = torch.where(keep, new_state, bx.unsqueeze(-1))
        conv_out = torch.sum(new_state * weight, dim=-1)
        write_request_state(self, "conv_state", new_state)
        return self.out_proj(value * conv_out)


class Lfm2MLP(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        intermediate_size = _intermediate_size(config)
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [intermediate_size] * 2,
            bias=False,
        )
        self.w2 = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_w, up_w = self.gate_up_proj.weight.chunk(2, dim=0)
        gate = F.linear(x, gate_w)
        up = F.linear(x, up_w)
        return self.w2(F.silu(gate) * up)


class Lfm2DecoderLayer(nn.Module):

    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.is_attention_layer = config.layer_types[layer_idx] == "full_attention"
        if self.is_attention_layer:
            self.self_attn = Lfm2Attention(config, layer_idx)
        else:
            self.conv = Lfm2ShortConv(config, layer_idx)
        self.feed_forward = Lfm2MLP(config)
        self.operator_norm = Lfm2RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ffn_norm = Lfm2RMSNorm(config.hidden_size, eps=config.norm_eps)

    def forward(self, positions, cos, sin, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        if self.is_attention_layer:
            hidden_states = self.self_attn(
                cos, sin, self.operator_norm(hidden_states)
            )
        else:
            hidden_states = self.conv(positions, self.operator_norm(hidden_states))
        hidden_states = hidden_states + residual
        hidden_states = hidden_states + self.feed_forward(self.ffn_norm(hidden_states))
        return hidden_states


class Lfm2Model(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                Lfm2DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.pos_emb = Lfm2RotaryEmbedding(
            head_dim, float(getattr(config, "rope_theta", 1000000.0))
        )
        self.embedding_norm = Lfm2RMSNorm(config.hidden_size, eps=config.norm_eps)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.pos_emb(positions, hidden_states.dtype)
        for layer in self.layers:
            hidden_states = layer(positions, cos, sin, hidden_states)
        return self.embedding_norm(hidden_states)


class Lfm2ForCausalLM(nn.Module):

    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "w1": ("gate_up_proj", 0),
        "w3": ("gate_up_proj", 1),
    }

    def __init__(self, config) -> None:
        super().__init__()
        self.model = Lfm2Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        tie = getattr(config, "tie_embedding", None)
        if tie is None:
            tie = getattr(config, "tie_word_embeddings", False)
        if tie:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)
