"""宿主用同一份冻结输入驱动独立的参照、引擎与评分容器。"""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from nanovllm_selector.port.explore.runtime import DockerRuntime, PYTHON, _write_snapshot

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = "explore_baselines_20261125"
MODELS = {
    "qwen3": ("Qwen3-0.6B", f"{BASE}/qwen3/model_qwen3.py"),
    "llama": ("llama-3.2-1B", f"{BASE}/llama/model_llama.py"),
    "minicpm": ("MiniCPM5-1B", f"{BASE}/minicpm5/model_llama.py"),
    "lfm": ("LFM2.5-1.2B-Base", f"{BASE}/lfm25/model_lfm2.py"),
    "deepseek": ("deepseek-v3-tiny-katuni4ka","deepseek_v3_tiny/max_context_ab/refinement/model_deepseek_v3.py"),
    "qwen_next": ("qwen3-next-moe-tiny","qwen3_next_moe_tiny/engine_feedback/model_qwen3_next.py"),
    "glm": ("glm5-dsa-tiny","glm5_dsa_tiny/prompt_rounding/new/attempt_4.py"),
    "glm_old_control": ("glm5-dsa-tiny","glm5_dsa_tiny/prompt_rounding/old/attempt_4.py"),
}


def batches(name, gpu, start=0, stop=100):
    if not 0 <= start < stop <= 100:
        raise ValueError("范围须满足 0 <= start < stop <= 100")
    model, source = MODELS[name]
    model_dir = ROOT/"tmp/models"/model
    candidate = (HERE.parent/source).read_bytes()
    digest = lambda data: hashlib.sha256(data).hexdigest()
    prompts = json.loads((HERE/"panel.local.json").read_text())
    protocol = (HERE/"protocol.json").read_bytes()
    assert [digest(p["text"].encode()) for p in prompts] == [p["text_sha256"] for p in json.loads(protocol)["prompts"]]
    out = HERE/name
    out.mkdir(exist_ok=True)
    tag = "hf5.3.0" if name.startswith("glm") else "local"
    runtime = DockerRuntime(model_dir, out, image="nanovllm-explore-worker:"+tag, device=gpu,
                            hf_attention="eager" if name.startswith("glm") else None, timeout=1200)
    identity = dict(candidate_sha256=digest(candidate), protocol_sha256=digest(protocol), model=model,
                    config_sha256=digest((model_dir/"config.json").read_bytes()),
                    engine_commit=subprocess.check_output(["git","-C",str(ROOT/"nano-vllm"),"rev-parse","HEAD"],text=True).strip())
    for offset in range(start,stop,10):
        subset = prompts[offset:min(offset+10,stop)]
        last = subset[-1]["id"]
        path = out/f"{offset:03d}-{last:03d}.json"
        if path.exists():
            cached = json.loads(path.read_text())
            assert cached["identity"] == identity and cached["ok"]
            continue
        with tempfile.TemporaryDirectory(dir=ROOT/"tmp/tv_panel_100") as temp:
            job = Path(temp)
            snapshot = _write_snapshot(job, candidate)
            inputs = job/"inputs.json"
            inputs.write_text(json.dumps(subset))
            inputs.chmod(0o644)

            def invoke(stage, mounts, collect=None):
                args = dict(mounts=[(HERE/"worker.py","/panel.py"),(inputs,"/inputs.json"),*mounts])
                if collect:
                    args.update(scratch="/result", collect=collect)
                report = runtime._invoke(job,[PYTHON,"-B","/panel.py",stage],**args)
                if not report.get("ok"):
                    raise ValueError(report)
                return report

            ref = invoke("reference", [], job/"ref")
            cases = ref.pop("cases")
            assert [c["id"] for c in cases] == [p["id"] for p in subset]
            inputs.write_text(json.dumps(cases))
            eng = invoke("engine", [(snapshot,"/candidate.py")], job/"eng")
            scored = invoke("score", [(job/"eng","/eng"),(job/"ref","/ref")])
            assert [r["id"] for r in scored["rows"]] == [c["id"] for c in cases]
            result = dict(ok=True, identity=identity, image=runtime._image_id, pci=runtime._gpu[1],
                          reference=ref, cases=cases, plans=eng["plans"], rows=scored["rows"])
            path.with_suffix(".pending").write_text(json.dumps(result,ensure_ascii=False)+"\n")
            path.with_suffix(".pending").replace(path)
            print(f"{name} {offset}-{last} complete",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model",choices=MODELS)
    parser.add_argument("gpu")
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--stop",type=int,default=100)
    args = parser.parse_args()
    batches(args.model,args.gpu,args.start,args.stop)
