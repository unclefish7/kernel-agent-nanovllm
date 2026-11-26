"""Qwen3-Next for nano-vLLM.

混合栈：3 层 gated delta-net（线性注意力，卷积状态 + 递归状态）+ 1 层带
sigmoid gate 的 full attention；每层 MLP 都是稀疏 MoE + 共享专家。
逐请求的卷积 / 递归状态存在引擎分配的固定请求状态槽里。
checkpoint 里另有 mtp.*（多词元预测头），推理不参与，装载时忽略。
"""

import torch
from torch import nn
from torch.nn import functional as F

from transformers.activations import ACT2FN

from nanovllm.layers.attention import Attention
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from nanovllm.layers.request_state import (
    RequestStateSpec,
    read_request_state,
    write_request_state,
)
from nanovllm.utils.context import get_context


# ---------------------------------------------------------------------------
# gated delta rule：transformers 的 torch 兜底实现（本机无 FLA / causal_conv1d）
# ---------------------------------------------------------------------------


def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        value.new_zeros(batch_size, num_heads, k_head_dim, v_head_dim)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    # for each chunk
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def recurrent_gated_delta_rule(
    query, key, value, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel=False
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = value.new_zeros(batch_size, num_heads, sequence_length, v_head_dim)
    last_recurrent_state = (
        value.new_zeros(batch_size, num_heads, k_head_dim, v_head_dim)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


# ---------------------------------------------------------------------------
# 归一化
# ---------------------------------------------------------------------------


class Qwen3NextRMSNorm(nn.Module):
    """(1 + weight) 参数化，与 checkpoint 的零中心权重一致。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        out = out * (1.0 + self.weight.float())
        return out.type_as(x)


class Qwen3NextRMSNormGated(nn.Module):

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * F.silu(gate.to(torch.float32))
        return hidden_states.to(input_dtype)


# ---------------------------------------------------------------------------
# 旋转位置编码（partial rotary，前 rotary_dim 维旋转，前后两半配对）
# ---------------------------------------------------------------------------


class Qwen3NextRotaryEmbedding(nn.Module):

    def __init__(self, config):
        super().__init__()
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.rotary_dim = int(head_dim * getattr(config, "partial_rotary_factor", 1.0))
        base = getattr(config, "rope_theta", 10000.0)
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.int64, device="cpu").float()
                / self.rotary_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.attention_scaling = 1.0

    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        inv_freq_expanded = self.inv_freq[None, :, None].float().to(positions.device)
        position_ids_expanded = positions[None, :].float()
        freqs = (inv_freq_expanded @ position_ids_expanded[:, None, :]).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = (emb.cos() * self.attention_scaling).to(dtype)
        sin = (emb.sin() * self.attention_scaling).to(dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, rotary_dim):
    """cos/sin: [T, 1, rotary_dim]；q/k: [T, H, D]。"""
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = (q_rot * cos) + (_rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (_rotate_half(k_rot) * sin)
    if rotary_dim < q.shape[-1]:
        q_embed = torch.cat([q_embed, q_pass], dim=-1)
        k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


# ---------------------------------------------------------------------------
# 线性注意力层（gated delta net）
# ---------------------------------------------------------------------------


class Qwen3NextGatedDeltaNet(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_norm_epsilon = config.rms_norm_eps

        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )

        projection_size_qkvz = self.key_dim * 2 + self.value_dim * 2
        projection_size_ba = self.num_v_heads * 2
        self.in_proj_qkvz = nn.Linear(self.hidden_size, projection_size_qkvz, bias=False)
        self.in_proj_ba = nn.Linear(self.hidden_size, projection_size_ba, bias=False)

        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))

        self.norm = Qwen3NextRMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        # 每个请求一份卷积状态（最后 kernel-1 个卷积输入）和 fp32 递归状态。
        self.request_state_specs = {
            "conv": RequestStateSpec((self.conv_dim, self.conv_kernel_size - 1)),
            "rec": RequestStateSpec(
                (self.num_v_heads, self.head_k_dim, self.head_v_dim), torch.float32
            ),
        }

    def fix_query_key_value_ordering(self, mixed_qkvz, mixed_ba):
        new_tensor_shape_qkvz = mixed_qkvz.size()[:-1] + (
            self.num_k_heads,
            2 * self.head_k_dim + 2 * self.head_v_dim * self.num_v_heads // self.num_k_heads,
        )
        new_tensor_shape_ba = mixed_ba.size()[:-1] + (
            self.num_k_heads,
            2 * self.num_v_heads // self.num_k_heads,
        )

        mixed_qkvz = mixed_qkvz.view(*new_tensor_shape_qkvz)
        mixed_ba = mixed_ba.view(*new_tensor_shape_ba)

        split_arg_list_qkvz = [
            self.head_k_dim,
            self.head_k_dim,
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
        ]
        split_arg_list_ba = [self.num_v_heads // self.num_k_heads, self.num_v_heads // self.num_k_heads]
        query, key, value, z = torch.split(mixed_qkvz, split_arg_list_qkvz, dim=3)
        b, a = torch.split(mixed_ba, split_arg_list_ba, dim=3)
        # [b, sq, ng, np/ng * hn] -> [b, sq, np, hn]
        value = value.reshape(value.size(0), value.size(1), -1, self.head_v_dim)
        z = z.reshape(z.size(0), z.size(1), -1, self.head_v_dim)
        b = b.reshape(b.size(0), b.size(1), self.num_v_heads)
        a = a.reshape(a.size(0), a.size(1), self.num_v_heads)
        return query, key, value, z, b, a

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        ctx = get_context()
        total_tokens = hidden_states.shape[0]

        projected_states_qkvz = self.in_proj_qkvz(hidden_states)
        projected_states_ba = self.in_proj_ba(hidden_states)
        query, key, value, z, b, a = self.fix_query_key_value_ordering(
            projected_states_qkvz, projected_states_ba
        )
        query, key, value = (x.reshape(x.shape[0], x.shape[1], -1) for x in (query, key, value))
        mixed_qkv = torch.cat((query, key, value), dim=-1)

        # 请求边界：prefill 用 cu_seqlens，decode 每行一个词元。
        if ctx.is_prefill:
            q_offsets = ctx.cu_seqlens_q_list
            k_offsets = ctx.cu_seqlens_k_list
            if q_offsets is None or k_offsets is None:
                q_offsets = ctx.cu_seqlens_q.tolist()
                k_offsets = ctx.cu_seqlens_k.tolist()
            num_rows = len(q_offsets) - 1
        else:
            q_offsets = list(range(total_tokens + 1))
            k_offsets = q_offsets
            num_rows = total_tokens

        conv_states = read_request_state(self, "conv")
        rec_states = read_request_state(self, "rec")

        keep = self.conv_kernel_size - 1
        outputs = []
        new_conv = []
        new_rec = []
        for i in range(num_rows):
            start, end = q_offsets[i], q_offsets[i + 1]
            seq_len = end - start
            if seq_len <= 0:
                new_conv.append(conv_states[i].clone())
                new_rec.append(rec_states[i].clone())
                continue
            # 本步之前该请求是否已有缓存词元（即是否已有卷积 / 递归状态）
            has_state = (not ctx.is_prefill) or (k_offsets[i + 1] - k_offsets[i] > seq_len)
            mixed_i = mixed_qkv[start:end]
            cols = mixed_i.transpose(0, 1)

            if has_state:
                conv_in = torch.cat((conv_states[i], cols), dim=-1).to(self.conv1d.weight.dtype)
                new_conv.append(conv_in[:, -keep:].clone())
                out = F.conv1d(
                    conv_in.unsqueeze(0),
                    self.conv1d.weight,
                    self.conv1d.bias,
                    padding=0,
                    groups=self.conv_dim,
                )
                out = F.silu(out[:, :, -seq_len:])
                out = out.to(mixed_i.dtype)
                mixed_conv = out[0].transpose(0, 1)
            else:
                if seq_len >= keep:
                    new_conv.append(cols[:, -keep:].clone())
                else:
                    new_conv.append(
                        torch.cat(
                            (cols.new_zeros((self.conv_dim, keep - seq_len)), cols), dim=-1
                        )
                    )
                out = F.silu(self.conv1d(cols.unsqueeze(0))[:, :, :seq_len])
                mixed_conv = out[0].transpose(0, 1)

            query_i, key_i, value_i = torch.split(
                mixed_conv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
            )
            query_i = query_i.reshape(seq_len, -1, self.head_k_dim)
            key_i = key_i.reshape(seq_len, -1, self.head_k_dim)
            value_i = value_i.reshape(seq_len, -1, self.head_v_dim)

            beta = b[start:end].sigmoid()
            g = -self.A_log.float().exp() * F.softplus(a[start:end].float() + self.dt_bias)
            repeat = self.num_v_heads // self.num_k_heads
            if repeat > 1:
                query_i = query_i.repeat_interleave(repeat, dim=1)
                key_i = key_i.repeat_interleave(repeat, dim=1)

            query_4d = query_i.unsqueeze(0)
            key_4d = key_i.unsqueeze(0)
            value_4d = value_i.unsqueeze(0)
            beta_4d = beta.unsqueeze(0)
            g_4d = g.unsqueeze(0)

            if has_state and seq_len == 1:
                core_attn_out, last_recurrent_state = recurrent_gated_delta_rule(
                    query_4d,
                    key_4d,
                    value_4d,
                    g=g_4d,
                    beta=beta_4d,
                    initial_state=rec_states[i].unsqueeze(0),
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                )
            else:
                initial_state = rec_states[i].unsqueeze(0) if has_state else None
                core_attn_out, last_recurrent_state = chunk_gated_delta_rule(
                    query_4d,
                    key_4d,
                    value_4d,
                    g=g_4d,
                    beta=beta_4d,
                    initial_state=initial_state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                )

            core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
            z_i = z[start:end].reshape(-1, z.shape[-1])
            core_attn_out = self.norm(core_attn_out, z_i)

            outputs.append(core_attn_out.reshape(seq_len, -1))
            new_rec.append(last_recurrent_state[0])

        core_attn_out = torch.cat(outputs, dim=0)
        write_request_state(self, "conv", torch.stack(new_conv, dim=0))
        write_request_state(self, "rec", torch.stack(new_rec, dim=0))
        return self.out_proj(core_attn_out)


# ---------------------------------------------------------------------------
# 全注意力层（gated attention，前 partial_rotary_factor 维旋转）
# ---------------------------------------------------------------------------


class Qwen3NextAttention(nn.Module):

    def __init__(self, config, rotary_emb):
        super().__init__()
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_bias = config.attention_bias

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim * 2, bias=self.qkv_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_size, bias=self.qkv_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_size, bias=self.qkv_bias)
        self.o_proj = nn.Linear(self.q_size, config.hidden_size, bias=self.qkv_bias)

        self.q_norm = Qwen3NextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3NextRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.rotary_emb = rotary_emb
        self.attn = Attention(self.num_heads, self.head_dim, self.scaling, self.num_kv_heads)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(num_tokens, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(num_tokens, -1)

        query_states = self.q_norm(query_states)
        key_states = self.k_norm(self.k_proj(hidden_states).view(num_tokens, -1, self.head_dim))
        value_states = self.v_proj(hidden_states).view(num_tokens, -1, self.head_dim)

        cos, sin = self.rotary_emb(positions, query_states.dtype)
        cos = cos[0].unsqueeze(1)
        sin = sin[0].unsqueeze(1)
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin, self.rotary_emb.rotary_dim
        )

        attn_output = self.attn(query_states, key_states, value_states)
        attn_output = attn_output.reshape(num_tokens, self.q_size)
        attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output)


# ---------------------------------------------------------------------------
# MoE 前馈
# ---------------------------------------------------------------------------


class Qwen3NextMLP(nn.Module):

    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size if intermediate_size is not None else config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Qwen3NextSparseMoeBlock(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob

        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                Qwen3NextMLP(config, intermediate_size=config.moe_intermediate_size)
                for _ in range(self.num_experts)
            ]
        )

        self.shared_expert = Qwen3NextMLP(config, intermediate_size=config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_dim = hidden_states.shape[-1]
        flat_states = hidden_states.view(-1, hidden_dim)
        router_logits = self.gate(flat_states)

        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        # we cast back to the input dtype
        routing_weights = routing_weights.to(flat_states.dtype)

        final_hidden_states = torch.zeros(
            (flat_states.shape[0], hidden_dim),
            dtype=flat_states.dtype,
            device=flat_states.device,
        )

        # one hot encode，按专家升序累加，与参考实现的顺序一致
        expert_mask = torch.nn.functional.one_hot(
            selected_experts, num_classes=self.num_experts
        ).permute(2, 1, 0)

        for expert_idx in range(self.num_experts):
            idx, top_x = torch.where(expert_mask[expert_idx])
            current_state = flat_states[None, top_x].reshape(-1, hidden_dim)
            current_hidden_states = self.experts[expert_idx](current_state) * routing_weights[
                top_x, idx, None
            ]
            final_hidden_states.index_add_(
                0, top_x, current_hidden_states.to(flat_states.dtype)
            )

        shared_expert_output = self.shared_expert(flat_states)
        shared_expert_output = F.sigmoid(self.shared_expert_gate(flat_states)) * shared_expert_output

        final_hidden_states = final_hidden_states + shared_expert_output
        return final_hidden_states.view(*hidden_states.shape[:-1], hidden_dim)


# ---------------------------------------------------------------------------
# Decoder 层与模型
# ---------------------------------------------------------------------------


class Qwen3NextDecoderLayer(nn.Module):

    def __init__(self, config, layer_idx, rotary_emb):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_type = config.layer_types[layer_idx]

        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3NextGatedDeltaNet(config)
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3NextAttention(config, rotary_emb)

        if (layer_idx not in config.mlp_only_layers) and (
            config.num_experts > 0 and (layer_idx + 1) % config.decoder_sparse_step == 0
        ):
            self.mlp = Qwen3NextSparseMoeBlock(config)
        else:
            self.mlp = Qwen3NextMLP(config, intermediate_size=config.intermediate_size)

        self.input_layernorm = Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states)
        else:
            hidden_states = self.self_attn(positions, hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class Qwen3NextModel(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.rotary_emb = Qwen3NextRotaryEmbedding(config)
        self.layers = nn.ModuleList(
            [
                Qwen3NextDecoderLayer(config, layer_idx, self.rotary_emb)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states)
        return self.norm(hidden_states)


class Qwen3NextForCausalLM(nn.Module):

    packed_modules_mapping = {}
    # checkpoint 里带 mtp.*（多词元预测头），参考模型同样不装载，直接跳过。
    ignored_weight_keys = ("mtp.",)

    def __init__(self, config):
        super().__init__()
        self.model = Qwen3NextModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)
