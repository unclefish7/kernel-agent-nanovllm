import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, Qwen4ExpForConditionalGeneration
from nanovllm_selector.port import evaluate as ev
from nanovllm_selector.port.explore import judge

opts = dict(dtype="auto", attn_implementation="eager", local_files_only=True,
            trust_remote_code=False, output_loading_info=True)
text, loaded = AutoModelForCausalLM.from_pretrained("/model", **opts)
multi, original = Qwen4ExpForConditionalGeneration.from_pretrained("/source", **opts)
for info in (loaded, original):
    assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors")), str(info)[:600]
state = text.state_dict()
ref = {k.replace("model.language_model.", "model.", 1): v for k, v in multi.state_dict().items() if not k.startswith("model.visual.")}
assert state.keys() == ref.keys()
assert all(v.dtype == ref[k].dtype and torch.equal(v, ref[k]) for k, v in state.items())
text = text.cuda().eval()
multi = multi.cuda().eval()
assert torch.cuda.device_count() == 1
cases = {}
with torch.inference_mode():
    for name, content, widths in (("public", ev.FILLER_TEXT, ev.DEFAULT_LENGTHS),
                                   ("holdout", judge.HOLDOUT_TEXT, [255])):
        cfg, sequences = judge._inputs(Path("/model"), content, widths, fit_builtin=True)
        for seq in sequences:
            ids = torch.tensor([seq], device="cuda")
            mask = torch.ones_like(ids)
            plain = text(input_ids=ids, attention_mask=mask, use_cache=False).logits
            wrapped = multi(input_ids=ids, attention_mask=mask, use_cache=False).logits
            assert plain.shape == (1,len(seq),cfg.vocab_size) and torch.isfinite(plain).all()
            assert torch.equal(plain, wrapped), (name,len(seq),(plain-wrapped).abs().max().item())
        params = dict(max_new_tokens=8, min_new_tokens=8, do_sample=False, use_cache=True,
                      return_dict_in_generate=True, output_logits=True)
        a = text.generate(input_ids=ids, attention_mask=mask, **params)
        b = multi.generate(input_ids=ids, attention_mask=mask, **params)
        assert torch.equal(a.sequences,b.sequences) and a.sequences.shape[-1] == ids.shape[-1]+8
        assert len(a.logits)==len(b.logits)==8 and all(torch.isfinite(x).all() and torch.equal(x,y) for x,y in zip(a.logits,b.logits))
        cases[name] = dict(lengths=list(map(len,sequences)), new_tokens=a.sequences.shape[-1]-ids.shape[-1],
                           final_length=a.sequences.shape[-1], vocab=cfg.vocab_size, exact_full_logits=True)
print(json.dumps(dict(ok=True, model=type(text).__name__, source=type(multi).__name__,
                      state_tensors=len(state), elements=sum(x.numel() for x in state.values()), dtype=str(text.dtype),
                      gpu=torch.cuda.get_device_name(0), cases=cases)))
