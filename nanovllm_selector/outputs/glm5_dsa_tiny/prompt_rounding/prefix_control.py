"""在隔离容器中对照同一候选的前缀复用与 HF 参照分段，仅用于公开输入诊断。"""
import hashlib
import json
import tempfile
from pathlib import Path

from nanovllm_selector.port.explore.runtime import DockerRuntime, PACKAGE, PYTHON, _write_snapshot


# 仅在这一轮诊断的引擎进程内选择 BlockManager 已有的关闭复用路径。
FRESH = """
import sys
from unittest.mock import patch
from nanovllm.engine.block_manager import BlockManager
from nanovllm_selector.port.explore import judge
original = BlockManager.__init__
def fresh(self, num_blocks, block_size, *, reuse_prefix=True):
    original(self, num_blocks, block_size, reuse_prefix=False)
with patch.object(BlockManager, '__init__', fresh):
    sys.exit(judge.main())
"""

COMPARE = """
import hashlib, json, torch
from pathlib import Path
from safetensors.torch import load_file
from nanovllm_selector.port import evaluate as ev
from nanovllm_selector.port.explore.judge import _row_names
torch.use_deterministic_algorithms(True)
metadata, scores, hits = {}, {}, {}
for name in ('cached', 'fresh'):
    directory = Path('/') / name
    meta = json.loads((directory / 'engine.json').read_bytes())
    path = directory / 'engine.safetensors'
    assert meta['logits_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    metadata[name] = meta
    scores['engine_' + name] = load_file(str(path))
    hits[name] = [r['cached_prefix_tokens'] for r in meta['requests']]
assert any(hits['cached']) and not any(hits['fresh'])
cached, fresh = metadata['cached'], metadata['fresh']
for field in ('candidate_sha256', 'request_sha256', 'checkpoint_sha256', 'lengths'):
    assert cached[field] == fresh[field]
requests = cached['requests']
assert [r['prompt_ids'] for r in requests] == [r['prompt_ids'] for r in fresh['requests']]
continuation = requests[-1]['generated_ids'][:cached['decode_steps']]
assert continuation == fresh['requests'][-1]['generated_ids'][:fresh['decode_steps']], '续写历史不同，需要强制相同输入'
names = _row_names(cached['lengths'])
with torch.inference_mode():
    for name in ('cached', 'fresh'):
        model = ev.load_reference_model('/model')
        pre, dec = ev.reference_trace(model, [r['prompt_ids'] for r in requests], hits[name], continuation, {})
        scores['hf_' + name] = dict(zip(names, pre + dec, strict=True))
        del model
def compare(lhs, rhs):
    rows = {}
    for key in names:
        a, b = scores[lhs][key], scores[rhs][key]
        assert a.shape == b.shape and a.dtype == b.dtype and torch.isfinite(a).all() and torch.isfinite(b).all()
        la, lb = a.double().log_softmax(-1), b.double().log_softmax(-1)
        rows[key] = dict(exact=torch.equal(a,b), top1_match=a.argmax().item()==b.argmax().item(),
                         max_abs_diff=(a.float()-b.float()).abs().max().item(),
                         kl_rhs_to_lhs=(lb.exp()*(lb-la)).sum().item())
    return rows
pairs = [('engine_cached','hf_cached'),('engine_fresh','hf_fresh'),('engine_cached','engine_fresh'),
         ('hf_cached','hf_fresh'),('engine_cached','hf_fresh')]
print(json.dumps(dict(ok=True,purpose='公开分段对照，独立于正式验收',candidate_sha256=cached['candidate_sha256'],
                      request_sha256=cached['request_sha256'],checkpoint_sha256=cached['checkpoint_sha256'],
                      prefix_hits=hits,comparisons={a+'_vs_'+b:compare(a,b) for a,b in pairs})))
"""


def main():
    out = Path(__file__).resolve().parent
    candidate = out / "seed_fp32_sum.py"
    runtime = DockerRuntime(Path("tmp/models/glm5-dsa-tiny"), out, device="0",
                            image="nanovllm-explore-worker:hf5.3.0", hf_attention="eager")
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(dir=out) as temp:
        job = Path(temp)
        snapshot = _write_snapshot(job, candidate.read_bytes())
        args = ["engine", "--model", "/model", "--trial", "/trial", "--candidate", "/candidate.py",
                "--candidate-sha256", digest]
        mounts = []
        for name, entry in (("cached", ["-m", PACKAGE + ".judge"]), ("fresh", ["-c", FRESH])):
            path = job / name
            report = runtime._invoke(job, [PYTHON, "-B", *entry, *args], mounts=[(snapshot, "/candidate.py")],
                                     scratch="/trial", collect=path)
            if report.get("ok") is not True:
                raise RuntimeError(report)
            path.chmod(0o755)
            for child in path.iterdir():
                child.chmod(0o444)
            mounts.append((path, "/" + name))
        result = runtime._invoke(job, [PYTHON, "-B", "-c", COMPARE], mounts=mounts)
        if result.get("ok") is not True or result["candidate_sha256"] != digest:
            raise RuntimeError(result)
        (out / "prefix_control.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
