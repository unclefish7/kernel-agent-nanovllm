"""从仓库根目录运行；检查结果和原始 worker 张量写到本次 tmp/。"""
import argparse
import base64
import hashlib
import json
import tempfile
from pathlib import Path

from nanovllm_selector.port.explore.runtime import DockerRuntime, PYTHON

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("phase", choices=("worker","reference","native","state","chunks","chunk_replay"))
parser.add_argument("--device", default="1")
options = parser.parse_args()
scripts = Path(__file__).resolve().parent
base = Path("tmp/qwen4exp-tiny").resolve()
out = base/"checks"
runtime = DockerRuntime(base/"text", out, image="nanovllm-explore-worker:hf5.16.1",
                        device=options.device, hf_attention="eager", timeout=600)
if options.phase == "worker":
    reply = runtime.call("run_model", dict(target="hf", public_prompt_length=248, decode_ids=list(range(10,18)),
                                          watch=["lm_head"]))
elif options.phase == "chunks":
    reply = runtime.call("run_model", dict(target="hf", public_prompt_length=23, prompt_chunks=[11,9,3],
                                          decode_ids=[10,11], watch=["model.layers.0","lm_head"]))
else:
    with tempfile.TemporaryDirectory(dir=out) as work:
        mounts = [(scripts/(options.phase+".py"), "/check.py")]
        if options.phase in ("native","state"):
            mounts.append((base/"source", "/source"))
        if options.phase == "chunk_replay":
            chunks = json.loads((out/"chunks.json").read_bytes())
            mounts.append((out/"runs"/chunks["run_id"], "/recorded"))
        reply = runtime._invoke(Path(work), [PYTHON,"-B","/check.py"], mounts=mounts)
if options.phase == "reference":
    for name, case in reply["cases"].items():
        if case.get("ok"):
            filename = "reference-"+name+".safetensors"
            data = base64.b64decode(case.pop("scores"), validate=True)
            (out/filename).write_bytes(data)
            case.update(file=filename, sha256=hashlib.sha256(data).hexdigest())
report = out/(options.phase+".json")
report.write_text(json.dumps(reply, ensure_ascii=False, indent=2)+"\n")
print(report, reply.get("ok"), reply.get("error", ""))
raise SystemExit(0 if reply.get("ok") and reply.get("hf_reliable") is not False else 1)
