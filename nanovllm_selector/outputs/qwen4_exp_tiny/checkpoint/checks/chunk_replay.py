"""按显式位置和长度向原生 HF 传回缓存，核对 worker 采集的分段 logits。"""
from pathlib import Path
import hashlib
import json
import torch
from safetensors.torch import load
from transformers import AutoModelForCausalLM, DynamicCache

path = Path("/recorded")
run = json.loads((path/"manifest.json").read_bytes())
p = run["provenance"]
widths = p["prompt_chunks"] + [1]*len(p["decode_ids"])
assert widths == [11,9,3,1,1]
tokens = torch.tensor([p["prompt_ids"]+p["decode_ids"]], device="cuda")
model = AutoModelForCausalLM.from_pretrained("/model", local_files_only=True, trust_remote_code=False,
                                             dtype="auto", attn_implementation="eager").cuda().eval()
cache = DynamicCache(config=model.config)
steps = []
torch.use_deterministic_algorithms(True)
with torch.inference_mode():
    start = 0
    for i, width in enumerate(widths):
        end = start + width
        assert cache.get_seq_length() == start
        out = model(input_ids=tokens[:, start:end], position_ids=torch.arange(start,end,device="cuda")[None],
                    attention_mask=torch.ones_like(tokens[:, :end]), past_key_values=cache, use_cache=True)
        assert out.past_key_values is cache and cache.get_seq_length() == end
        item, = [t for t in run["items"] if t["step"]==i and t["module"]=="lm_head" and t["port"]=="output"]
        raw = (path/item["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==item["sha256"]
        expected = load(raw)["value"]
        assert expected.shape == (1,width,264) and torch.isfinite(expected).all()
        actual = out.logits.cpu()
        assert torch.equal(actual,expected), (i, (actual-expected).abs().max().item())
        steps.append(dict(width=width, past=start, total=end, logits_shape=list(expected.shape), max_abs_diff=0))
        start = end
print(json.dumps(dict(ok=True, run_id=run["run_id"], steps=steps)))
