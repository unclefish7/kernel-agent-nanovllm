import json
import traceback
import base64
from safetensors.torch import save
from pathlib import Path
import torch
from nanovllm_selector.port import evaluate as ev
from nanovllm_selector.port.explore import judge

results = {}
for name, content, widths in (("public", ev.FILLER_TEXT, ev.DEFAULT_LENGTHS),
                               ("holdout", judge.HOLDOUT_TEXT, [255])):
    info = {}
    try:
        cfg, seq = judge._inputs(Path("/model"), content, widths, fit_builtin=True)
        m = ev.load_reference_model("/model")
        ids = torch.tensor([seq[-1]],device=m.device)
        gen = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=8,
                         min_new_tokens=8, do_sample=False, use_cache=True)[0,-8:].tolist()
        del m
        pre, dec = ev.reference_steps("/model", seq, [0]*(len(seq)+1), gen, 8, diagnostics=info)
        assert len(pre)==len(seq)+1 and len(dec)==8
        assert all(row.shape==(cfg.vocab_size,) and torch.isfinite(row).all() for row in pre+dec)
        tensors = dict(zip(judge._row_names(list(map(len,seq))), [*pre,*dec], strict=True))
        results[name]=dict(scores=base64.b64encode(save(tensors)).decode("ascii"), ok=True, lengths=list(map(len,seq)),prefill=len(pre),decode=len(dec),
                           vocab=cfg.vocab_size, dtype=info["dtype"],strategy=info["prefix_strategy"])
    except Exception:
        results[name]=dict(ok=False,error=traceback.format_exc()[-3500:])
print(json.dumps(dict(ok=all(v["ok"] for v in results.values()), cases=results)))
