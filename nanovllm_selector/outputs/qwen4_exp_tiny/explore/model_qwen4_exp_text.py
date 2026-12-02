import math

import torch
import torch.nn.functional as F
from torch import nn

from transformers.activations import ACT2FN

from nanovllm.layers.attention import store_kvcache
from nanovllm.layers.embed_head import ParallelLMHead
from nanovllm.layers.request_state import RequestStateSpec, read_request_state, write_request_state
from nanovllm.utils.context import get_context


def _request_segments(ctx, total):
    if ctx.is_prefill:
        q = ctx.cu_seqlens_q_list
        k = ctx.cu_seqlens_k_list
        if q is None:
            q = ctx.cu_seqlens_q.tolist()
        if k is None:
            k = ctx.cu_seqlens_k.tolist()
        return (
            [(q[i], q[i + 1]) for i in range(len(q) - 1)],
            [(k[i], k[i + 1]) for i in range(len(k) - 1)],
        )
    return [(i, i + 1) for i in range(total)], None


def _config_dtype(config):
    dtype = getattr(config, "dtype", torch.bfloat16)
    if not isinstance(dtype, torch.dtype):
        dtype = getattr(torch, str(dtype).split(".")[-1], torch.bfloat16)
    return dtype


def _rope_tables(config, head_dim, max_position):
    rope_parameters = dict(getattr(config, "rope_parameters", {}) or {})
    base = rope_parameters.get("rope_theta", 10000.0)
    partial_rotary_factor = rope_parameters.get("partial_rotary_factor", 1.0)
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    positions = torch.arange(max_position, dtype=torch.float32)
    freqs = (inv_freq.view(1, -1, 1) @ positions.view(1, 1, -1))[0].T
    emb = torch.cat((freqs, freqs), dim=-1)
    dtype = _config_dtype(config)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x, cos, sin):
    rotary_dim = cos.shape[-1]
    x_rope = x[..., :rotary_dim]
    x_nope = x[..., rotary_dim:]
    x_rope = (x_rope * cos) + (_rotate_half(x_rope) * sin)
    return torch.cat([x_rope, x_nope], dim=-1)


def _l2norm(x, dim=-1, eps=1e-6):
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def _recurrent_gated_delta_rule(query, key, value, g, beta, initial_state, output_final_state,
                                use_qk_l2norm_in_kernel=False):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(
        batch_size, num_heads, sequence_length, v_head_dim, dtype=value.dtype, device=value.device
    )
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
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


def _chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None,
                            output_final_state=False, use_qk_l2norm_in_kernel=False):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)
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
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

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
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn_i = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = k_cumdecay[:, :, i] @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn_i @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(
        core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
    )
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def _is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def _find_nth_prime_after(start, count):
    found = 0
    n = start
    while True:
        n += 1
        if _is_prime(n):
            found += 1
            if found == count:
                return n


def _expert_gate_up_loader(intermediate_dim):
    def loader(target, loaded_weight, shard_id):
        expert_idx, kind = shard_id
        if kind == 0:
            target.data[expert_idx, :intermediate_dim].copy_(loaded_weight)
        else:
            target.data[expert_idx, intermediate_dim:].copy_(loaded_weight)

    return loader


def _expert_down_loader():
    def loader(target, loaded_weight, shard_id):
        target.data[shard_id[0]].copy_(loaded_weight)

    return loader


def _ngram_shard_loader(target, loaded_weight, shard_id):
    rows = target.shape[0] // 2
    target.data[shard_id * rows: (shard_id + 1) * rows].copy_(loaded_weight)


class Qwen4ExpRMSNorm(nn.Module):
    def __init__(self, dim, group_size=None, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))
        self.group_size = group_size
        if group_size is not None and dim % group_size != 0:
            raise ValueError("hidden_size must be divisible by group_size")

    def forward(self, x):
        if self.group_size is not None:
            xs = x.float().reshape(*x.shape[:-1], -1, self.group_size)
            out = xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + self.eps)
            out = out.flatten(-2)
        else:
            xf = x.float()
            out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        out = out * (1.0 + self.weight.float())
        return out.type_as(x)


class Qwen4ExpRMSNormGated(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, activation="silu"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.activation = activation

    def _act(self, x):
        try:
            fn = ACT2FN[self.activation]
        except Exception:
            fn = torch.sigmoid
        return fn(x)

    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * self._act(gate.to(torch.float32))
        return hidden_states.to(input_dtype)


class Qwen4ExpTextGatedResidual(nn.Module):
    def __init__(self, config, use_combine=True):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        hc_hidden_size = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4ExpRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc_hidden_size, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, hc_hidden_size, bias=False)
        self.block_inject_weight = (
            nn.Linear(hc_hidden_size, self.hc_count, bias=False) if use_combine else None
        )

    def forward(self, hyper_input):
        if hyper_input.shape[-1] != self.hc_count * self.hidden_size:
            raise ValueError("unexpected hyper-connection width")
        hyper_input_normed = self.hc_norm(hyper_input)
        input_mix_weight = F.silu(self.input_mix_weight_down(hyper_input_normed) / self.hc_count)
        input_mix_weight = torch.sigmoid(self.input_mix_weight_up(input_mix_weight))
        input_mix_weight = input_mix_weight.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed_input = (
            input_mix_weight * hyper_input_normed.unflatten(-1, (self.hc_count, self.hidden_size))
        ).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed_input
        injection_weights = 2 * torch.sigmoid(self.block_inject_weight(hyper_input_normed) / self.hc_count)
        return mixed_input, hyper_input, injection_weights


class Qwen4ExpTextTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        return router_logits, router_top_value, router_indices


class Qwen4ExpTextExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )
        self.act_fn = ACT2FN[config.hidden_act]
        self.gate_up_proj.weight_loader = _expert_gate_up_loader(self.intermediate_dim)
        self.down_proj.weight_loader = _expert_down_loader()

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = nn.functional.linear(current_state, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = nn.functional.linear(current_hidden_states, self.down_proj[expert_idx])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )
        return final_hidden_states


class Qwen4ExpTextMLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = (
            config.shared_expert_intermediate_size if intermediate_size is None else intermediate_size
        )
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Qwen4ExpTextSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = Qwen4ExpTextTopKRouter(config)
        self.experts = Qwen4ExpTextExperts(config)
        self.shared_expert = Qwen4ExpTextMLP(config, intermediate_size=config.shared_expert_intermediate_size)
        self.shared_expert_gate = torch.nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states):
        hidden_dim = hidden_states.shape[-1]
        hidden_states_reshaped = hidden_states.reshape(-1, hidden_dim)
        shared_expert_output = self.shared_expert(hidden_states_reshaped)
        _, routing_weights, selected_experts = self.gate(hidden_states_reshaped)
        expert_output = self.experts(hidden_states_reshaped, selected_experts, routing_weights)
        shared_expert_output = torch.sigmoid(self.shared_expert_gate(hidden_states_reshaped)) * shared_expert_output
        expert_output = expert_output + shared_expert_output
        return expert_output.reshape(hidden_states.shape)


class Qwen4ExpTextNGramEmbedding(nn.Module):
    def __init__(self, config, embedding_dim, layer_idx, ple_layer_index=0):
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.ngram_vocab_size_base = config.ngram_vocab_size_base
        head_dim_per_ngram = embedding_dim // self.ngram_heads
        self.seed = config.seed
        self.eos_token_id = (
            config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
        )

        head_vocab_sizes = []
        head_offsets = []
        total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
            head_vocab_sizes.append(size)
            head_offsets.append(total_vocab_size)
            total_vocab_size += size

        self.register_buffer("layer_multipliers", torch.zeros(self.ngram_size, dtype=torch.long))
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(head_vocab_sizes, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets", torch.tensor(head_offsets, dtype=torch.long))
        ngram_vocab_divisor = config.make_ngram_vocab_size_divisible_by
        padded_vocab_size = math.ceil(total_vocab_size / ngram_vocab_divisor) * ngram_vocab_divisor
        self.ngram_embedding = nn.Embedding(padded_vocab_size, head_dim_per_ngram)
        self.ngram_embedding.weight.weight_loader = _ngram_shard_loader
        self.request_state_specs = {
            "ctx": RequestStateSpec((self.context_len,), torch.int64),
            "cnt": RequestStateSpec((), torch.int64),
        }

    def _shift_right_ignore_eos(self, token_ids, shift):
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat(
            [eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim=1
        )
        segment_start = previous_eos + 1
        position_in_segment = positions.unsqueeze(0) - segment_start
        source_positions = positions - shift
        gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
        shifted = token_ids.gather(dim=1, index=gather_positions)
        valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    def _embed_ids(self, hist):
        shifted_tokens = [
            self._shift_right_ignore_eos(hist, shift) for shift in range(self.ngram_size)
        ]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed_ids = torch.bitwise_xor(
                    mixed_ids,
                    shifted_tokens[position] * self.layer_multipliers[position],
                )
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1))
            blocks.append(ngram_ids + head_offsets.view(1, 1, -1))
        return torch.cat(blocks, dim=-1)

    def forward(self, input_ids):
        ctx = get_context()
        input_ids = input_ids.long().view(1, -1)
        total = input_ids.shape[1]
        segs, _ = _request_segments(ctx, total)
        rows = read_request_state(self, "ctx")
        cnt = read_request_state(self, "cnt")
        new_rows = rows.clone()
        new_cnt = cnt.clone()
        outputs = []
        for i, (start, stop) in enumerate(segs):
            if ctx.is_prefill and int(cnt[i].item()) == 0:
                previous_context = input_ids.new_full((1, self.context_len), self.eos_token_id)
            else:
                previous_context = rows[i].unsqueeze(0)
            segment = input_ids[:, start:stop]
            token_history = torch.cat([previous_context, segment], dim=-1)
            ngram_ids = self._embed_ids(token_history)[:, -segment.shape[1]:]
            embedded = self.ngram_embedding(ngram_ids).flatten(-2)
            outputs.append(embedded[0])
            new_rows[i] = token_history[0, -self.context_len:]
            new_cnt[i] = cnt[i] + (stop - start)
        write_request_state(self, "ctx", new_rows)
        write_request_state(self, "cnt", new_cnt)
        return torch.cat(outputs, dim=0)


class Qwen4ExpTextPLELayer(nn.Module):
    def __init__(self, config, layer_idx, ple_layer_index):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        ple_embed_dim = config.ple_embed_dim
        hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4ExpTextNGramEmbedding(config, ple_embed_dim, layer_idx, ple_layer_index)
        conv_kernel_size = config.ple_conv_kernel_size
        conv_dilation = config.ngram_size
        self.short_conv_state_len = (conv_kernel_size - 1) * conv_dilation
        self.key_proj = nn.Linear(ple_embed_dim, hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4ExpRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_query = Qwen4ExpRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_conv = Qwen4ExpRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            kernel_size=conv_kernel_size,
            groups=hc_hidden_size,
            dilation=conv_dilation,
            bias=False,
        )
        self.request_state_specs = {
            "pconv": RequestStateSpec((hc_hidden_size, self.short_conv_state_len)),
        }

    def _short_conv(self, hidden_states, conv_state):
        seq_len = hidden_states.shape[0]
        hidden_states = hidden_states.transpose(0, 1)
        hidden_states = torch.cat([conv_state, hidden_states], dim=-1)
        hidden_states = F.pad(hidden_states, (self.short_conv_state_len, 0))
        hidden_states = hidden_states[..., -(self.short_conv_state_len + seq_len):]
        new_state = hidden_states[:, -self.short_conv_state_len:]
        hidden_states = F.silu(self.conv1d(hidden_states.unsqueeze(0))[0])
        return hidden_states.transpose(0, 1), new_state

    def forward(self, hidden_states, input_ids):
        ctx = get_context()
        total = hidden_states.shape[0]
        segs, _ = _request_segments(ctx, total)
        embeddings = self.ple_embedding(input_ids)
        conv_rows = read_request_state(self, "pconv")
        new_conv = conv_rows.clone()
        outputs = []
        for i, (start, stop) in enumerate(segs):
            hidden = hidden_states[start:stop]
            emb = embeddings[start:stop]
            key_normed = self.norm_key(self.key_proj(emb)).unflatten(
                -1, (self.hc_count, self.hidden_size)
            )
            value = self.value_proj(emb)
            query_normed = self.norm_query(hidden).unflatten(-1, (self.hc_count, self.hidden_size))
            gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
            gated_value_normed = self.norm_conv(gated_value.flatten(-2))
            gated_value = gated_value.flatten(-2)
            conv_out, new_conv[i] = self._short_conv(gated_value_normed, conv_rows[i])
            outputs.append(gated_value + conv_out)
        write_request_state(self, "pconv", new_conv)
        return torch.cat(outputs, dim=0)


class Qwen4ExpTextGatedDeltaNet(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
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
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        A = torch.empty(self.num_v_heads).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.norm = Qwen4ExpRMSNormGated(
            self.head_v_dim,
            eps=self.layer_norm_epsilon,
            activation=config.output_gate_type or config.hidden_act,
        )
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.request_state_specs = {
            "conv": RequestStateSpec((self.conv_dim, self.conv_kernel_size)),
            "recur": RequestStateSpec(
                (self.num_v_heads, self.head_k_dim, self.head_v_dim), torch.float32
            ),
            "cnt": RequestStateSpec((), torch.int64),
        }

    def forward(self, hidden_states):
        ctx = get_context()
        total = hidden_states.shape[0]
        segs, _ = _request_segments(ctx, total)

        mixed_qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).view(total, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        conv_rows = read_request_state(self, "conv")
        rec_rows = read_request_state(self, "recur")
        cnt_rows = read_request_state(self, "cnt")
        new_conv = conv_rows.clone()
        new_rec = rec_rows.clone()
        new_cnt = cnt_rows.clone()
        if ctx.is_prefill:
            cnt_list = cnt_rows.tolist()
        else:
            cnt_list = None

        output = torch.empty(
            total, self.hidden_size, dtype=hidden_states.dtype, device=hidden_states.device
        )
        for i, (start, stop) in enumerate(segs):
            seq_len = stop - start
            weight = self.conv1d.weight
            x = torch.cat([conv_rows[i], mixed_qkv[start:stop].transpose(0, 1)], dim=-1).to(weight.dtype)
            new_conv[i] = x[:, -self.conv_kernel_size:]
            input_len = x.shape[-1]
            conv_out = F.conv1d(
                x.unsqueeze(0),
                weight,
                None,
                padding=self.conv_kernel_size - 1,
                groups=self.conv_dim,
            )[0][:, input_len - seq_len: input_len]
            conv_out = ACT2FN[self.activation](conv_out)
            mq = conv_out.transpose(0, 1)
            query, key, value = torch.split(mq, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            query = query.reshape(seq_len, -1, self.head_k_dim)
            key = key.reshape(seq_len, -1, self.head_k_dim)
            value = value.reshape(seq_len, -1, self.head_v_dim)

            repeats = self.num_v_heads // self.num_k_heads
            if repeats > 1:
                query = query.repeat_interleave(repeats, dim=1)
                key = key.repeat_interleave(repeats, dim=1)

            query = query.unsqueeze(0)
            key = key.unsqueeze(0)
            value = value.unsqueeze(0)
            g_i = g[start:stop].unsqueeze(0)
            beta_i = beta[start:stop].unsqueeze(0)
            state = rec_rows[i].unsqueeze(0)

            use_recurrent = (not ctx.is_prefill) or (cnt_list[i] > 0 and seq_len == 1)
            if use_recurrent:
                core_attn_out, last_state = _recurrent_gated_delta_rule(
                    query, key, value, g_i, beta_i, state, True,
                    use_qk_l2norm_in_kernel=True,
                )
            else:
                core_attn_out, last_state = _chunk_gated_delta_rule(
                    query, key, value, g_i, beta_i, chunk_size=64, initial_state=state,
                    output_final_state=True, use_qk_l2norm_in_kernel=True,
                )
            new_rec[i] = last_state[0]
            new_cnt[i] = cnt_rows[i] + seq_len

            core = core_attn_out[0].reshape(-1, self.head_v_dim)
            z_i = z[start:stop].reshape(-1, self.head_v_dim)
            core = self.norm(core, z_i).reshape(seq_len, self.value_dim)
            output[start:stop] = self.out_proj(core)

        write_request_state(self, "conv", new_conv)
        write_request_state(self, "recur", new_rec)
        write_request_state(self, "cnt", new_cnt)
        return output


class Qwen4ExpTextQSAIndexer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.index_n_heads = config.indexer_n_heads
        self.index_kv_heads = config.indexer_kv_heads
        self.index_head_dim = config.indexer_head_dim
        self.token_budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.index_qk_proj = nn.Linear(
            config.hidden_size,
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4ExpRMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = Qwen4ExpRMSNorm(self.index_head_dim, eps=config.rms_norm_eps)


class Qwen4ExpTextAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim ** -0.5
        self.max_position = config.max_position_embeddings
        self.mask_min = torch.finfo(_config_dtype(config)).min
        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim * 2, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen4ExpRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4ExpRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.indexer = Qwen4ExpTextQSAIndexer(config, layer_idx)
        cos_table, sin_table = _rope_tables(config, self.head_dim, self.max_position)
        self.register_buffer("cos_table", cos_table, persistent=False)
        self.register_buffer("sin_table", sin_table, persistent=False)
        self.k_cache = torch.tensor([])
        self.v_cache = torch.tensor([])
        self.request_state_specs = {
            "ikeys": RequestStateSpec((self.max_position, self.indexer.index_head_dim)),
        }

    def _pool_keys(self, keys_row, key_len):
        ratio = self.indexer.compress_ratio
        dim = self.indexer.index_head_dim
        num_blocks = key_len // ratio
        if num_blocks <= 0:
            return None
        key_groups = keys_row[: num_blocks * ratio].view(num_blocks, ratio, dim)
        pooled_keys = key_groups.float().mean(dim=1).to(key_groups.dtype)
        pooled_keys = self.indexer.k_layernorm(pooled_keys)
        starts = torch.arange(num_blocks, device=pooled_keys.device, dtype=torch.long) * ratio
        cos = self.cos_table[starts][:, None, :]
        sin = self.sin_table[starts][:, None, :]
        return _apply_rope(pooled_keys[:, None, :], cos, sin)[:, 0, :]

    def _scores(self, pooled, q_idx):
        scores = torch.matmul(
            q_idx.float(), pooled.float().transpose(-1, -2)
        ).transpose(-1, -2)
        return torch.relu(scores).sum(dim=-1) / math.sqrt(self.indexer.index_head_dim)

    def _mask_host(self, pooled, q_idx, position, key_len):
        ratio = self.indexer.compress_ratio
        mask = torch.zeros(key_len, dtype=torch.bool, device=q_idx.device)
        num_complete_blocks = (position + 1) // ratio
        if num_complete_blocks > 0 and pooled is not None and pooled.shape[0] > 0:
            scores = self._scores(pooled, q_idx)
            k = min(self.indexer.block_topk, num_complete_blocks)
            top = scores.topk(k, dim=0).indices
            tokens = (
                top[:, None] * ratio + torch.arange(ratio, device=q_idx.device)[None, :]
            ).reshape(-1)
            mask.index_fill_(0, tokens, True)
        start = num_complete_blocks * ratio
        if start <= position:
            mask[start: position + 1] = True
        return mask

    def _mask_device(self, pooled, q_idx, position, key_len):
        ratio = self.indexer.compress_ratio
        device = q_idx.device
        num_complete_blocks = torch.div(position + 1, ratio, rounding_mode="floor")
        positions = torch.arange(key_len, device=device)
        if pooled is None:
            return positions <= position
        num_blocks = pooled.shape[0]
        block_ids = torch.arange(num_blocks, device=device)
        scores = self._scores(pooled, q_idx)
        neg_inf = torch.full_like(scores, float("-inf"))
        scores = torch.where(block_ids < num_complete_blocks, scores, neg_inf)
        k = min(self.indexer.block_topk, num_blocks)
        top = scores.topk(k, dim=0).indices
        tokens = (top[:, None] * ratio + torch.arange(ratio, device=device)[None, :]).reshape(-1)
        mask = torch.zeros(key_len, dtype=torch.bool, device=device)
        mask.index_fill_(0, tokens, True)
        block_ok = block_ids < num_complete_blocks
        ok = torch.zeros(key_len, dtype=torch.bool, device=device)
        full = min(num_blocks * ratio, key_len)
        ok[:full] = block_ok.repeat_interleave(ratio)[:full]
        mask = mask & ok
        tail = (positions >= num_complete_blocks * ratio) & (positions <= position)
        return mask | tail

    def _gather(self, ctx, index, length):
        block_size = self.k_cache.size(1)
        num_blocks = (length + block_size - 1) // block_size
        blocks = ctx.block_tables[index, :num_blocks].long()
        key = self.k_cache[blocks].flatten(0, 1)[:length]
        value = self.v_cache[blocks].flatten(0, 1)[:length]
        return key, value

    def _eager(self, query, key, value, select):
        groups = self.num_key_value_groups
        q = query.transpose(0, 1).unsqueeze(0)
        k = key.repeat_interleave(groups, dim=1).transpose(0, 1).unsqueeze(0)
        v = value.repeat_interleave(groups, dim=1).transpose(0, 1).unsqueeze(0)
        scores = torch.matmul(q, k.transpose(2, 3)) * self.scaling
        scores = torch.where(select[None, None], scores, torch.full_like(scores, self.mask_min))
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(probs, v)
        return out.transpose(1, 2).contiguous()[0]

    def _attend(self, query, key, value, positions, ctx, rows, index_q):
        outputs = []
        if ctx.is_prefill:
            segs, ksegs = _request_segments(ctx, query.shape[0])
            for i, (qs, qe) in enumerate(segs):
                ks, ke = ksegs[i]
                key_len = ke - ks
                if ctx.block_tables is not None:
                    k_i, v_i = self._gather(ctx, i, key_len)
                else:
                    k_i, v_i = key[ks:ke], value[ks:ke]
                pooled = self._pool_keys(rows[i], key_len)
                position_list = positions[qs:qe].tolist()
                select = torch.stack(
                    [
                        self._mask_host(pooled, index_q[qs + j], position_list[j], key_len)
                        for j in range(qe - qs)
                    ]
                )
                outputs.append(self._eager(query[qs:qe], k_i, v_i, select))
        else:
            total = query.shape[0]
            if ctx.block_tables is not None:
                key_len = min(ctx.block_tables.size(1) * self.k_cache.size(1), self.max_position)
                index = torch.arange(key_len, device=query.device)
            else:
                key_len = 1
            for i in range(total):
                if ctx.block_tables is not None:
                    position = ctx.context_lens[i] - 1
                    valid = index <= position
                    k_i, v_i = self._gather(ctx, i, key_len)
                    zero = torch.zeros((), dtype=k_i.dtype, device=k_i.device)
                    k_i = torch.where(valid[:, None, None], k_i, zero)
                    v_i = torch.where(valid[:, None, None], v_i, zero)
                    pooled = self._pool_keys(rows[i], key_len)
                    select = self._mask_device(pooled, index_q[i], position, key_len)[None, :]
                else:
                    k_i, v_i = key[i: i + 1], value[i: i + 1]
                    select = torch.ones(1, 1, dtype=torch.bool, device=query.device)
                outputs.append(self._eager(query[i: i + 1], k_i, v_i, select))
        return torch.cat(outputs, dim=0)

    def forward(self, hidden_states, positions, cos, sin):
        ctx = get_context()
        total = hidden_states.shape[0]
        indexer = self.indexer

        qk = indexer.index_qk_proj(hidden_states)
        index_q, token_k = torch.split(
            qk,
            [indexer.index_n_heads * indexer.index_head_dim, indexer.index_kv_heads * indexer.index_head_dim],
            dim=-1,
        )
        index_q = index_q.view(total, indexer.index_n_heads, indexer.index_head_dim)
        raw_keys = token_k.view(total, indexer.index_kv_heads, indexer.index_head_dim).squeeze(1)
        index_q = indexer.q_layernorm(index_q)
        index_q = _apply_rope(index_q, cos[:, None, :], sin[:, None, :])

        rows = read_request_state(self, "ikeys")
        segs, _ = _request_segments(ctx, total)
        for i, (start, stop) in enumerate(segs):
            rows[i].index_copy_(0, positions[start:stop], raw_keys[start:stop])
        write_request_state(self, "ikeys", rows)

        qg = self.q_proj(hidden_states).view(total, self.num_heads, 2 * self.head_dim)
        query, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(total, -1)
        query = self.q_norm(query)
        key = self.k_norm(self.k_proj(hidden_states).view(total, self.num_kv_heads, self.head_dim))
        value = self.v_proj(hidden_states).view(total, self.num_kv_heads, self.head_dim)

        query = _apply_rope(query, cos[:, None, :], sin[:, None, :])
        key = _apply_rope(key, cos[:, None, :], sin[:, None, :])

        if self.k_cache.numel() and self.v_cache.numel():
            store_kvcache(key, value, self.k_cache, self.v_cache, ctx.slot_mapping)

        out = self._attend(query, key, value, positions, ctx, rows, index_q)
        out = out.reshape(total, -1) * torch.sigmoid(gate)
        return self.o_proj(out)


class Qwen4ExpTextDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4ExpTextGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = Qwen4ExpTextAttention(config, layer_idx)
        self.mlp = Qwen4ExpTextSparseMoeBlock(config)
        ple_layer_ids = list(config.ple_layer_ids or [])
        ple_layer_index = (
            ple_layer_ids.index(layer_idx + 1) if (layer_idx + 1) in ple_layer_ids else None
        )
        self.ple = (
            Qwen4ExpTextPLELayer(config, layer_idx, ple_layer_index)
            if ple_layer_index is not None
            else None
        )
        self.attn_hyper_connection = Qwen4ExpTextGatedResidual(config)
        self.mlp_hyper_connection = Qwen4ExpTextGatedResidual(config)

    def forward(self, hidden_states, positions, cos, sin, input_ids):
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, input_ids)
        hidden_states, hyper_input, injection_weights = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states)
        else:
            hidden_states = self.self_attn(hidden_states, positions, cos, sin)
        injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        hidden_states = hyper_input + injection.flatten(-2)

        hidden_states, hyper_input, injection_weights = self.mlp_hyper_connection(hidden_states)
        hidden_states = self.mlp(hidden_states)
        injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        hidden_states = hyper_input + injection.flatten(-2)
        return hidden_states


class Qwen4ExpTextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hc_count = config.hc_count
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [Qwen4ExpTextDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.hyper_connection_mixer = Qwen4ExpTextGatedResidual(config, use_combine=False)

        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        cos_table, sin_table = _rope_tables(config, head_dim, config.max_position_embeddings)
        self.register_buffer("cos_table", cos_table, persistent=False)
        self.register_buffer("sin_table", sin_table, persistent=False)

    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = hidden_states.repeat(1, self.hc_count)
        cos = self.cos_table[positions]
        sin = self.sin_table[positions]
        for layer in self.layers:
            hidden_states = layer(hidden_states, positions, cos, sin, input_ids)
        return self.hyper_connection_mixer(hidden_states)


class Qwen4ExpForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = Qwen4ExpTextModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        self.packed_modules_mapping = {}
        for expert_idx in range(int(config.num_experts)):
            self.packed_modules_mapping[f"mlp.experts.{expert_idx}.gate_proj.weight"] = (
                "mlp.experts.gate_up_proj",
                (expert_idx, 0),
            )
            self.packed_modules_mapping[f"mlp.experts.{expert_idx}.up_proj.weight"] = (
                "mlp.experts.gate_up_proj",
                (expert_idx, 1),
            )
            self.packed_modules_mapping[f"mlp.experts.{expert_idx}.down_proj.weight"] = (
                "mlp.experts.down_proj",
                (expert_idx, 0),
            )
        self.packed_modules_mapping["ngram_embedding.shard_0"] = ("ngram_embedding", 0)
        self.packed_modules_mapping["ngram_embedding.shard_1"] = ("ngram_embedding", 1)

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states)
