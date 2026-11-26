<｜｜DSML｜｜ calls>
<｜｜DSML｜｜ invoke name="read_code">
<｜｜DSML｜｜ parameter name="limit" string="false">50</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="offset" string="false">80</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="ref" string="true">nanovllm.engine.model_runner</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="target" string="true">engine</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="view" string="true">source</｜｜DSML｜｜ parameter>
</｜｜DSML｜｜ invoke>
<｜｜DSML｜｜ invoke name="run_model">
<｜｜DSML｜｜ parameter name="decode_ids" string="false">[4]</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="prompt_ids" string="false">[1, 2, 3]</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="probe" string="true">import torch
from torch.nn import functional as F
S = {}

def setup(model):
    attn = model.model.layers[3].self_attn
    def pre(module, args, kwargs):
        S["h"] = kwargs.get("hidden_states")
        S["pos"] = kwargs.get("position_embeddings")
    def post(module, args, kwargs, out):
        S["out"] = out[0]
    attn.register_forward_pre_hook(pre, with_kwargs=True)
    attn.register_forward_hook(post, with_kwargs=True)

def rot_half(x):
    x1 = x[..., :x.shape[-1]//2]; x2 = x[..., x.shape[-1]//2:]
    return torch.cat((-x2, x1), dim=-1)

def probe(model, step, inputs, output):
    attn = model.model.layers[3].self_attn
    h = S["h"]; cos, sin = S["pos"]
    T = h.shape[1]; D = attn.head_dim
    H = model.config.num_attention_heads
    qg = attn.q_proj(h).view(T, -1, D*2)
    q, gate = torch.chunk(qg, 2, dim=-1)
    gate = gate.reshape(T, -1)
    q = attn.q_norm(q)            # [T,H,D]
    k = attn.k_norm(attn.k_proj(h).view(T, -1, D))
    v = attn.v_proj(h).view(T, -1, D)
    c = cos[0].unsqueeze(1); s = sin[0].unsqueeze(1)
    rd = c.shape[-1]
    qr, qp = q[..., :rd], q[..., rd:]
    kr, kp = k[..., :rd], k[..., rd:]
    q = torch.cat([qr*c + rot_half(qr)*s, qp], dim=-1)
    k = torch.cat([kr*c + rot_half(kr)*s, kp], dim=-1)
    qa = q.transpose(0,1).unsqueeze(0).contiguous()
    ka = k.transpose(0,1).unsqueeze(0).contiguous()
    va = v.transpose(0,1).unsqueeze(0).contiguous()
    o_hfstyle = F.scaled_dot_product_attention(qa, ka, va, attn_mask=None, dropout_p=0.0, scale=attn.scaling, is_causal=(T>1), enable_gqa=True)
    o_hfstyle = o_hfstyle[0].transpose(0,1)
    # engine style: repeated kv, bool mask, math backend
    from torch.nn.attention import SDPBackend, sdpa_kernel
    rep = H // model.config.num_key_value_heads
    kb = ka.repeat_interleave(rep, dim=1); vb = va.repeat_interleave(rep, dim=1)
    mask = torch.arange(T, device=q.device)[None,:] <= torch.arange(T, device=q.device)[:,None]
    with sdpa_kernel(SDPBackend.MATH):
        o_eng = F.scaled_dot_product_attention(qa, kb, vb, attn_mask=mask[None,None], dropout_p=0.0, scale=attn.scaling)
    o_eng = o_eng[0].transpose(0,1)
    o1 = (o_hfstyle.reshape(T, -1)) * torch.sigmoid(gate)
    o2 = (o_eng.reshape(T, -1)) * torch.sigmoid(gate)
    return {"native": S["out"], "hfstyle": attn.o_proj(o1), "engstyle": attn.o_proj(o2), "raw_hf": o_hfstyle, "raw_eng": o_eng}
</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="target" string="true">probe</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="watch" string="false">[]</｜｜DSML｜｜ parameter>
</｜｜DSML｜｜ invoke>
</｜｜DSML｜｜ calls>
