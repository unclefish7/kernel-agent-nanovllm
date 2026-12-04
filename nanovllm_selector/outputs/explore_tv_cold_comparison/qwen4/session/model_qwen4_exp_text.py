import math

import torch
import torch.nn.functional as F
from torch import nn

from nanovllm.layers.attention import store_kvcache
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from nanovllm.layers.linear import ReplicatedLinear
from nanovllm.layers.request_state import RequestStateSpec, read_request_state, write_request_state
from nanovllm.utils.context import get_context


def _l2norm(x, dim=-1, eps=1e-6):
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _rope_full(x, cos, sin):
    return x * cos + _rotate_half(x) * sin


def _rope_partial(x, cos, sin):
    rotary_dim = cos.shape[-1]
    x_rope = x[..., :rotary_dim]
    x_nope = x[..., rotary_dim:]
    x_rope = x_rope * cos + _rotate_half(x_rope) * sin
    return torch.cat([x_rope, x_nope], dim=-1)


def _find_nth_prime_after(start, count):
    n = start
    found = 0
    while found < count:
        n += 1
        is_prime = True
        limit = int(math.isqrt(n))
        for d in range(2, limit + 1):
            if n % d == 0:
                is_prime = False
                break
        if is_prime:
            found += 1
    return n


class RMSNorm(nn.Module):
    def __init__(self, dim, group_size=None, eps=1e-6):
        super().__init__()
        self.group_size = group_size
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        y = x.float()
        if self.group_size is not None:
            g = y.reshape(*y.shape[:-1], -1, self.group_size)
            g = g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + self.eps)
            y = g.flatten(-2)
        else:
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = y * (1.0 + self.weight.float())
        return y.type_as(x)


class RMSNormGated(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, activation="sigmoid"):
        super().__init__()
        self.eps = eps
        self.activation = activation
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x, gate):
        dtype = x.dtype
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = self.weight * y.to(dtype)
        if self.activation == "sigmoid":
            g = torch.sigmoid(gate.float())
        else:
            g = F.silu(gate.float())
        y = y * g
        return y.to(dtype)


class HyperConnection(nn.Module):
    def __init__(self, config, use_combine=True):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        hc_hidden = self.hc_count * self.hidden_size
        self.hc_norm = RMSNorm(hc_hidden, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.input_mix_weight_down = ReplicatedLinear(hc_hidden, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = ReplicatedLinear(config.hc_lowrank, hc_hidden, bias=False)
        self.block_inject_weight = (
            ReplicatedLinear(hc_hidden, self.hc_count, bias=False) if use_combine else None
        )

    def forward(self, hyper_input):
        normed = self.hc_norm(hyper_input)
        mix = F.silu(self.input_mix_weight_down(normed) / self.hc_count)
        mix = torch.sigmoid(self.input_mix_weight_up(mix))
        mix = mix.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed = (mix * normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed
        injection = 2 * torch.sigmoid(self.block_inject_weight(normed) / self.hc_count)
        return mixed, hyper_input, injection


class MLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        hidden_size = config.hidden_size
        inter = config.moe_intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = ReplicatedLinear(hidden_size, inter, bias=False)
        self.up_proj = ReplicatedLinear(hidden_size, inter, bias=False)
        self.down_proj = ReplicatedLinear(inter, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Expert(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = ReplicatedLinear(hidden_size, intermediate_size, bias=False)
        self.up_proj = ReplicatedLinear(hidden_size, intermediate_size, bias=False)
        self.down_proj = ReplicatedLinear(intermediate_size, hidden_size, bias=False)


class Experts(nn.ModuleList):
    def __init__(self, config):
        super().__init__(
            [
                Expert(config.hidden_size, config.moe_intermediate_size)
                for _ in range(config.num_experts)
            ]
        )
        self.num_experts = config.num_experts

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = int(expert_idx[0])
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate = F.linear(current_state, self[expert_idx].gate_proj.weight)
            up = F.linear(current_state, self[expert_idx].up_proj.weight)
            current_hidden_states = F.silu(gate) * up
            current_hidden_states = F.linear(
                current_hidden_states, self[expert_idx].down_proj.weight
            )
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )
        return final_hidden_states


class TopKRouter(nn.Module):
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
        router_probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        return router_logits, router_top_value, router_indices


class SparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = TopKRouter(config)
        self.experts = Experts(config)
        self.shared_expert = MLP(config, config.shared_expert_intermediate_size)
        self.shared_expert_gate = ReplicatedLinear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states):
        shape = hidden_states.shape
        hidden_dim = shape[-1]
        flat = hidden_states.reshape(-1, hidden_dim)
        shared = self.shared_expert(flat)
        _, weights, selected = self.gate(flat)
        out = self.experts(flat, selected, weights)
        shared = F.sigmoid(self.shared_expert_gate(flat)) * shared
        out = out + shared
        return out.reshape(*shape)


class ShardedEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        half = num_embeddings // 2
        self.shard_0 = nn.Embedding(half, embedding_dim)
        self.shard_1 = nn.Embedding(num_embeddings - half, embedding_dim)

    def forward(self, indices):
        weight = torch.cat([self.shard_0.weight, self.shard_1.weight], dim=0)
        return F.embedding(indices, weight)


class NGramEmbedding(nn.Module):
    def __init__(self, config, embedding_dim, layer_idx, ple_layer_index=0):
        super().__init__()
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.ngram_vocab_size_base = config.ngram_vocab_size_base
        self.head_dim_per_ngram = embedding_dim // self.ngram_heads
        self.seed = config.seed
        eos = config.eos_token_id
        self.eos_token_id = eos[0] if isinstance(eos, list) else eos

        self.head_vocab_sizes = []
        self.head_offsets = []
        self.total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
            self.head_vocab_sizes.append(size)
            self.head_offsets.append(self.total_vocab_size)
            self.total_vocab_size += size

        self.register_buffer(
            "layer_multipliers",
            torch.tensor(
                [29891111472640045, 20407171196159859, 31567350566385267][: self.ngram_size],
                dtype=torch.long,
            ),
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(self.head_vocab_sizes, dtype=torch.long),
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(self.head_offsets, dtype=torch.long),
        )
        divisor = config.make_ngram_vocab_size_divisible_by
        padded_vocab_size = math.ceil(self.total_vocab_size / divisor) * divisor
        self.ngram_embedding = ShardedEmbedding(padded_vocab_size, self.head_dim_per_ngram)

    def _shift_right_ignore_eos(self, token_ids, shift):
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat(
            [eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]],
            dim=1,
        )
        segment_start = previous_eos + 1
        position_in_segment = positions.unsqueeze(0) - segment_start
        source_positions = positions - shift
        gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
        shifted = token_ids.gather(dim=1, index=gather_positions)
        valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    def forward(self, input_ids, previous_context):
        input_ids = input_ids.long()
        token_history = torch.cat([previous_context, input_ids], dim=-1)
        shifted_tokens = [
            self._shift_right_ignore_eos(token_history, shift)
            for shift in range(self.ngram_size)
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
            ngram_ids = torch.remainder(
                mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1)
            )
            blocks.append(ngram_ids + head_offsets.view(1, 1, -1))
        ngram_ids = torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]
        return self.ngram_embedding(ngram_ids).flatten(-2)


class PLELayer(nn.Module):
    def __init__(self, config, layer_idx, ple_layer_index):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        ple_embed_dim = config.ple_embed_dim
        hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = NGramEmbedding(config, ple_embed_dim, layer_idx, ple_layer_index)
        conv_kernel_size = config.ple_conv_kernel_size
        conv_dilation = config.ngram_size
        self.short_conv_state_len = (conv_kernel_size - 1) * conv_dilation
        self.key_proj = ReplicatedLinear(ple_embed_dim, hc_hidden_size, bias=False)
        self.value_proj = ReplicatedLinear(ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
        )
        self.norm_query = RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
        )
        self.norm_conv = RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
        )
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            kernel_size=conv_kernel_size,
            groups=hc_hidden_size,
            dilation=conv_dilation,
            bias=False,
        )
        self.request_state_specs = {
            "ids": RequestStateSpec((self.ple_embedding.context_len,), torch.int64),
            "count": RequestStateSpec((), torch.int64),
            "conv": RequestStateSpec((hc_hidden_size, self.short_conv_state_len)),
        }

    def forward(self, hidden_states, input_ids):
        ctx = get_context()
        rows_ids = read_request_state(self, "ids")
        rows_count = read_request_state(self, "count")
        rows_conv = read_request_state(self, "conv")
        eos_ids = torch.full_like(rows_ids, self.ple_embedding.eos_token_id)
        prev = torch.where((rows_count == 0).unsqueeze(-1), eos_ids, rows_ids)

        if ctx.is_prefill:
            starts = ctx.cu_seqlens_q_list
            emb_list = []
            ids_new = []
            for i in range(len(starts) - 1):
                s, e = starts[i], starts[i + 1]
                seg_ids = input_ids[s:e]
                emb = self.ple_embedding(seg_ids.unsqueeze(0), prev[i : i + 1].contiguous())
                emb_list.append(emb[0])
                ids_new.append(torch.cat([prev[i], seg_ids])[-self.ple_embedding.context_len :])
            embeddings = torch.cat(emb_list, dim=0)
        else:
            embeddings = self.ple_embedding(input_ids.unsqueeze(-1), prev)[:, 0]

        key_normed = self.norm_key(self.key_proj(embeddings)).unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        value = self.value_proj(embeddings)
        query_normed = self.norm_query(hidden_states).unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(
            self.hidden_size
        )
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
        gated_value_normed = self.norm_conv(gated_value.flatten(-2))
        gated_value_flat = gated_value.flatten(-2)

        if ctx.is_prefill:
            starts = ctx.cu_seqlens_q_list
            outs = []
            conv_new = []
            for i in range(len(starts) - 1):
                s, e = starts[i], starts[i + 1]
                seg = gated_value_normed[s:e]
                seq = torch.cat([rows_conv[i : i + 1], seg.transpose(0, 1).unsqueeze(0)], dim=-1)
                new_hist = seq[0, :, -self.short_conv_state_len :]
                out = self.conv1d(seq).squeeze(0)
                outs.append(F.silu(out).transpose(0, 1))
                conv_new.append(new_hist)
            write_request_state(self, "conv", torch.stack(conv_new))
            write_request_state(self, "ids", torch.stack(ids_new))
            qlens = torch.tensor(
                [starts[i + 1] - starts[i] for i in range(len(starts) - 1)],
                dtype=torch.int64,
                device=rows_count.device,
            )
            write_request_state(self, "count", rows_count + qlens)
            short = torch.cat(outs, dim=0)
        else:
            seq = torch.cat([rows_conv, gated_value_normed.unsqueeze(-1)], dim=-1)
            new_hist = seq[:, :, -self.short_conv_state_len :]
            out = self.conv1d(seq).squeeze(-1)
            write_request_state(self, "conv", new_hist)
            write_request_state(
                self,
                "ids",
                torch.cat([prev, input_ids.unsqueeze(-1)], dim=-1)[
                    :, -self.ple_embedding.context_len :
                ],
            )
            write_request_state(self, "count", rows_count + 1)
            short = F.silu(out)

        return gated_value_flat + short


def _torch_recurrent_gated_delta_rule(query, key, value, g, beta, initial_state):
    initial_dtype = query.dtype
    query = _l2norm(query, dim=-1, eps=1e-6)
    key = _l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32)
        for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale
    core_attn_out = torch.zeros(
        batch_size, num_heads, sequence_length, v_head_dim, dtype=value.dtype, device=value.device
    )
    last_recurrent_state = (
        torch.zeros(
            batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device
        )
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
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def _torch_chunk_gated_delta_rule(
    query, key, value, g, beta, chunk_size=64, initial_state=None
):
    initial_dtype = query.dtype
    query = _l2norm(query, dim=-1, eps=1e-6)
    key = _l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32)
        for x in (query, key, value, beta, g)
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
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0
    )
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
        torch.zeros(
            batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device
        )
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = k_cumdecay[:, :, i] @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (
                k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]
            ).transpose(-1, -2)
            @ v_new
        )
    core_attn_out = core_attn_out.reshape(
        core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
    )
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


class GatedDeltaNet(nn.Module):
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
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = RMSNormGated(
            self.head_v_dim,
            eps=config.rms_norm_eps,
            activation=config.output_gate_type or config.hidden_act,
        )
        self.out_proj = ReplicatedLinear(self.value_dim, self.hidden_size, bias=False)
        self.in_proj_qkv = ReplicatedLinear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = ReplicatedLinear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = ReplicatedLinear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = ReplicatedLinear(self.hidden_size, self.num_v_heads, bias=False)
        self.request_state_specs = {
            "conv": RequestStateSpec((self.conv_dim, self.conv_kernel_size - 1)),
            "recurrent": RequestStateSpec(
                (self.num_v_heads, self.head_k_dim, self.head_v_dim), torch.float32
            ),
        }

    def forward(self, hidden_states):
        ctx = get_context()
        rows_conv = read_request_state(self, "conv")
        rows_rec = read_request_state(self, "recurrent")
        token_count = hidden_states.shape[0]
        z = self.in_proj_z(hidden_states).reshape(token_count, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        mixed_qkv = self.in_proj_qkv(hidden_states)

        if ctx.is_prefill:
            starts = ctx.cu_seqlens_q_list
            conv_out = []
            conv_new = []
            for i in range(len(starts) - 1):
                s, e = starts[i], starts[i + 1]
                seg = mixed_qkv[s:e]
                seq = torch.cat([rows_conv[i : i + 1], seg.transpose(0, 1).unsqueeze(0)], dim=-1)
                new_hist = seq[0, :, -(self.conv_kernel_size - 1) :]
                out = F.conv1d(
                    seq.to(self.conv1d.weight.dtype),
                    self.conv1d.weight,
                    None,
                    padding=0,
                    groups=self.conv_dim,
                )
                conv_out.append(F.silu(out).transpose(1, 2)[0])
                conv_new.append(new_hist)
            mixed_qkv = torch.cat(conv_out, dim=0)
            rows_conv_out = torch.stack(conv_new)
        else:
            seq = torch.cat([rows_conv, mixed_qkv.unsqueeze(-1)], dim=-1)
            new_hist = seq[:, :, -(self.conv_kernel_size - 1) :]
            out = F.conv1d(
                seq.to(self.conv1d.weight.dtype),
                self.conv1d.weight,
                None,
                padding=0,
                groups=self.conv_dim,
            )
            mixed_qkv = F.silu(out).squeeze(-1)
            rows_conv_out = new_hist

        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(token_count, self.num_k_heads, self.head_k_dim)
        key = key.reshape(token_count, self.num_k_heads, self.head_k_dim)
        value = value.reshape(token_count, self.num_v_heads, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        repeats = self.num_v_heads // self.num_k_heads
        if repeats > 1:
            query = query.repeat_interleave(repeats, dim=1)
            key = key.repeat_interleave(repeats, dim=1)

        if ctx.is_prefill:
            starts = ctx.cu_seqlens_q_list
            outs = []
            rec_new = []
            for i in range(len(starts) - 1):
                s, e = starts[i], starts[i + 1]
                out_i, new_state = _torch_chunk_gated_delta_rule(
                    query[s:e].unsqueeze(0),
                    key[s:e].unsqueeze(0),
                    value[s:e].unsqueeze(0),
                    g[s:e].unsqueeze(0),
                    beta[s:e].unsqueeze(0),
                    initial_state=rows_rec[i].float().unsqueeze(0),
                )
                outs.append(out_i[0])
                rec_new.append(new_state[0])
            core = torch.cat(outs, dim=0)
            rows_rec_out = torch.stack(rec_new)
            write_request_state(self, "conv", rows_conv_out)
            write_request_state(self, "recurrent", rows_rec_out)
        else:
            out_i, new_state = _torch_recurrent_gated_delta_rule(
                query.unsqueeze(1),
                key.unsqueeze(1),
                value.unsqueeze(1),
                g.unsqueeze(1),
                beta.unsqueeze(1),
                initial_state=rows_rec.float(),
            )
            core = out_i[:, 0]
            write_request_state(self, "conv", rows_conv_out)
            write_request_state(self, "recurrent", new_state)

        core = self.norm(
            core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)
        )
        core = core.reshape(token_count, -1)
        return self.out_proj(core)


class PagedAttention(nn.Module):
    def __init__(self, num_heads, head_dim, num_kv_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads
        self.scale = head_dim ** -0.5
        self.k_cache = torch.tensor([])
        self.v_cache = torch.tensor([])

    def _attend(self, q, k, v, mask):
        repeats = self.num_heads // self.num_kv_heads
        if repeats > 1:
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        qh = q.transpose(0, 1)
        kh = k.transpose(0, 1)
        vh = v.transpose(0, 1)
        scores = torch.matmul(qh, kh.transpose(-1, -2)) * self.scale
        scores = scores.float().masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(q.dtype)
        out = torch.matmul(probs, vh)
        return out.transpose(0, 1).contiguous()

    def _attend_decode(self, q, k, v, mask):
        repeats = self.num_heads // self.num_kv_heads
        if repeats > 1:
            k = k.repeat_interleave(repeats, dim=2)
            v = v.repeat_interleave(repeats, dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q.unsqueeze(2), k.transpose(2, 3)) * self.scale
        scores = scores.float().masked_fill(~mask.unsqueeze(1).unsqueeze(1), float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(q.dtype)
        out = torch.matmul(probs, v)
        return out.squeeze(2)

    def forward(self, q, k, v, selected):
        ctx = get_context()
        if self.k_cache.numel():
            store_kvcache(k, v, self.k_cache, self.v_cache, ctx.slot_mapping)
        if ctx.is_prefill:
            out = torch.empty_like(q)
            starts_q = ctx.cu_seqlens_q_list
            starts_k = ctx.cu_seqlens_k_list
            for i in range(len(starts_q) - 1):
                qs, qe = starts_q[i], starts_q[i + 1]
                ks, ke = starts_k[i], starts_k[i + 1]
                length = ke - ks
                if ctx.block_tables is None:
                    key = k[ks:ke]
                    value = v[ks:ke]
                else:
                    block_size = self.k_cache.size(1)
                    num_blocks = (length + block_size - 1) // block_size
                    blocks = ctx.block_tables[i, :num_blocks].long()
                    key = self.k_cache[blocks].reshape(
                        -1, self.num_kv_heads, self.head_dim
                    )[:length]
                    value = self.v_cache[blocks].reshape(
                        -1, self.num_kv_heads, self.head_dim
                    )[:length]
                out[qs:qe] = self._attend(q[qs:qe], key, value, selected[i])
            return out
        else:
            batch = q.shape[0]
            lengths = ctx.context_lens.long()
            tables = ctx.block_tables.long()
            block_size = self.k_cache.size(1)
            max_kv = tables.shape[1] * block_size
            key = self.k_cache[tables].reshape(
                batch, max_kv, self.num_kv_heads, self.head_dim
            )
            value = self.v_cache[tables].reshape(
                batch, max_kv, self.num_kv_heads, self.head_dim
            )
            indices = torch.arange(max_kv, device=q.device).unsqueeze(0)
            valid = indices < lengths.unsqueeze(1)
            key = torch.where(valid.unsqueeze(-1).unsqueeze(-1), key, torch.zeros_like(key))
            value = torch.where(
                valid.unsqueeze(-1).unsqueeze(-1), value, torch.zeros_like(value)
            )
            mask = selected[:, :max_kv] & valid
            return self._attend_decode(q, key, value, mask)


class QSAIndexer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.index_n_heads = config.indexer_n_heads
        self.index_kv_heads = config.indexer_kv_heads
        self.index_head_dim = config.indexer_head_dim
        self.token_budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.max_pos = config.max_position_embeddings
        self.index_qk_proj = ReplicatedLinear(
            config.hidden_size,
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
        )
        self.q_layernorm = RMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = RMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.request_state_specs = {
            "keys": RequestStateSpec((self.max_pos, self.index_head_dim))
        }

    def _prefill_masks(self, q, keys_buffer, positions, starts_q, starts_k):
        masks = []
        block_offsets = torch.arange(
            self.compress_ratio, device=q.device, dtype=torch.long
        )
        for i in range(len(starts_q) - 1):
            qs, qe = starts_q[i], starts_q[i + 1]
            ks, ke = starts_k[i], starts_k[i + 1]
            length = ke - ks
            query_len = qe - qs
            keys = keys_buffer[i, :length]
            query_positions = positions[qs:qe]
            sel = torch.zeros((query_len, length), dtype=torch.bool, device=q.device)
            for j in range(query_len):
                pos = int(query_positions[j])
                num_blocks = (pos + 1) // self.compress_ratio
                if num_blocks > 0:
                    groups = keys[: num_blocks * self.compress_ratio].view(
                        num_blocks, self.compress_ratio, self.index_head_dim
                    )
                    pooled = groups.float().mean(dim=1).to(keys.dtype)
                    pooled = self.k_layernorm(pooled)
                    block_positions = (
                        torch.arange(num_blocks, device=q.device, dtype=torch.long)
                        * self.compress_ratio
                    )
                    pooled = _rope_full(
                        pooled,
                        self._rope_cos[block_positions],
                        self._rope_sin[block_positions],
                    )
                    scores = torch.relu(
                        torch.matmul(q[qs + j].float(), pooled.float().transpose(0, 1))
                    ).sum(dim=0) / math.sqrt(self.index_head_dim)
                    top = min(self.block_topk, num_blocks)
                    selected_blocks = torch.topk(scores, top, dim=0).indices
                    tokens = (
                        selected_blocks.unsqueeze(-1) * self.compress_ratio
                        + block_offsets.unsqueeze(0)
                    ).reshape(-1)
                    sel[j, tokens] = True
                    sel[j, num_blocks * self.compress_ratio : pos + 1] = True
                else:
                    sel[j, : pos + 1] = True
            masks.append(sel)
        return masks

    def _decode_mask(self, q, keys_buffer, lengths):
        batch = q.shape[0]
        device = q.device
        num_blocks = keys_buffer.shape[1] // self.compress_ratio
        num_complete = lengths // self.compress_ratio
        pooled = keys_buffer.view(
            batch, num_blocks, self.compress_ratio, self.index_head_dim
        )
        pooled = pooled.float().mean(dim=2).to(keys_buffer.dtype)
        pooled = self.k_layernorm(pooled)
        block_positions = (
            torch.arange(num_blocks, device=device, dtype=torch.long) * self.compress_ratio
        )
        pooled = _rope_full(
            pooled,
            self._rope_cos[block_positions].unsqueeze(0),
            self._rope_sin[block_positions].unsqueeze(0),
        )
        scores = torch.relu(
            torch.matmul(q.float(), pooled.float().transpose(-1, -2))
        ).sum(dim=1) / math.sqrt(self.index_head_dim)
        scores = scores.masked_fill(
            torch.arange(num_blocks, device=device).unsqueeze(0) >= num_complete.unsqueeze(1),
            float("-inf"),
        )
        selected_blocks = torch.topk(scores, self.block_topk, dim=-1).indices
        block_offsets = torch.arange(
            self.compress_ratio, device=device, dtype=torch.long
        )
        tokens = (
            selected_blocks.unsqueeze(-1) * self.compress_ratio
            + block_offsets.unsqueeze(0).unsqueeze(0)
        ).reshape(batch, self.block_topk * self.compress_ratio)
        mask = torch.zeros((batch, self.max_pos), dtype=torch.bool, device=device)
        mask.scatter_(1, tokens, True)
        indices = torch.arange(self.max_pos, device=device).unsqueeze(0)
        tail = (indices >= num_complete.unsqueeze(1) * self.compress_ratio) & (
            indices < lengths.unsqueeze(1)
        )
        mask = (mask | tail) & (indices < lengths.unsqueeze(1))
        return mask

    def forward(self, hidden_states, positions, rope_cos, rope_sin):
        ctx = get_context()
        self._rope_cos = rope_cos
        self._rope_sin = rope_sin
        qk = self.index_qk_proj(hidden_states)
        q, token_k = torch.split(
            qk,
            [
                self.index_n_heads * self.index_head_dim,
                self.index_kv_heads * self.index_head_dim,
            ],
            dim=-1,
        )
        q = self.q_layernorm(q.reshape(-1, self.index_n_heads, self.index_head_dim))
        raw_keys = token_k.reshape(-1, self.index_head_dim)
        cos = rope_cos[positions]
        sin = rope_sin[positions]
        q = _rope_full(q, cos.unsqueeze(1), sin.unsqueeze(1))
        rows = read_request_state(self, "keys")

        if ctx.is_prefill:
            starts_q = ctx.cu_seqlens_q_list
            starts_k = ctx.cu_seqlens_k_list
            for i in range(len(starts_q) - 1):
                qs, qe = starts_q[i], starts_q[i + 1]
                rows[i].index_copy_(0, positions[qs:qe], raw_keys[qs:qe])
            write_request_state(self, "keys", rows)
            return self._prefill_masks(q, rows, positions, starts_q, starts_k)
        else:
            batch = hidden_states.shape[0]
            row_index = torch.arange(batch, device=rows.device)
            rows[row_index, positions] = raw_keys.to(rows.dtype)
            write_request_state(self, "keys", rows)
            return self._decode_mask(q, rows, ctx.context_lens.long())


class AttentionLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.q_proj = ReplicatedLinear(
            self.hidden_size, self.num_heads * self.head_dim * 2, bias=False
        )
        self.k_proj = ReplicatedLinear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = ReplicatedLinear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = ReplicatedLinear(
            self.num_heads * self.head_dim, self.hidden_size, bias=False
        )
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.indexer = QSAIndexer(config, layer_idx)
        self.attn = PagedAttention(self.num_heads, self.head_dim, self.num_kv_heads)

    def forward(self, hidden_states, positions, rope_cos, rope_sin):
        token_count = hidden_states.shape[0]
        selected = self.indexer(hidden_states, positions, rope_cos, rope_sin)
        qkv = self.q_proj(hidden_states).view(
            token_count, self.num_heads, self.head_dim * 2
        )
        query_states, gate = torch.chunk(qkv, 2, dim=-1)
        gate = gate.reshape(token_count, -1)
        query_states = self.q_norm(query_states)
        key_states = self.k_norm(
            self.k_proj(hidden_states).view(
                token_count, self.num_kv_heads, self.head_dim
            )
        )
        value_states = self.v_proj(hidden_states).view(
            token_count, self.num_kv_heads, self.head_dim
        )
        cos = rope_cos[positions].unsqueeze(1)
        sin = rope_sin[positions].unsqueeze(1)
        query_states = _rope_partial(query_states, cos, sin)
        key_states = _rope_partial(key_states, cos, sin)
        attn_output = self.attn(query_states, key_states, value_states, selected)
        attn_output = attn_output.reshape(token_count, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output)


class DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = AttentionLayer(config, layer_idx)
        self.mlp = SparseMoeBlock(config)
        ple_layer_index = (
            config.ple_layer_ids.index(layer_idx + 1)
            if layer_idx + 1 in config.ple_layer_ids
            else None
        )
        self.ple = (
            PLELayer(config, layer_idx, ple_layer_index)
            if ple_layer_index is not None
            else None
        )
        self.attn_hyper_connection = HyperConnection(config)
        self.mlp_hyper_connection = HyperConnection(config)

    def forward(self, hidden_states, positions, input_ids, rope_cos, rope_sin):
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, input_ids)
        mixed, hyper_input, injection_weights = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            out = self.linear_attn(mixed)
        else:
            out = self.self_attn(mixed, positions, rope_cos, rope_sin)
        hidden_states = hyper_input + (
            out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        ).flatten(-2)
        mixed, hyper_input, injection_weights = self.mlp_hyper_connection(hidden_states)
        out = self.mlp(mixed)
        hidden_states = hyper_input + (
            out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        ).flatten(-2)
        return hidden_states


class Qwen4ExpTextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hc_count = config.hc_count
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.hyper_connection_mixer = HyperConnection(config, use_combine=False)

        rope_params = config.rope_parameters
        base = rope_params["rope_theta"]
        partial = rope_params.get("partial_rotary_factor", 1.0)
        rotary_dim = int(config.head_dim * partial)
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, rotary_dim, 2, dtype=torch.float, device="cpu")
                / rotary_dim
            )
        )
        device = torch.empty(0).device
        inv_freq = inv_freq.to(device)
        table_positions = torch.arange(512, dtype=torch.float, device=device)
        freqs = (inv_freq.view(1, -1, 1) @ table_positions.view(1, 1, -1))[0].T
        dtype = torch.get_default_dtype()
        cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).to(dtype)
        sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).to(dtype)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = hidden_states.repeat(1, self.hc_count)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, input_ids, self.rope_cos, self.rope_sin
            )
        return self.hyper_connection_mixer(hidden_states)


class Qwen4ExpForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = Qwen4ExpTextModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states)
