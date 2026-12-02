"""在主实验结束后，对 Qwen3 的用例独立复核分块差异。"""
import json
import sys
import tempfile
from pathlib import Path

DIAG = """
import json, torch
from pathlib import Path
from safetensors.torch import load_file
from nanovllm_selector.port.evaluate import load_reference_model
torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
model = load_reference_model("/model")
def compare(a,b):
    assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
    tv = (a.double().softmax(-1) - b.double().softmax(-1)).abs().sum(-1)*0.5
    return dict(max_tv=float(tv.max()),exact_positions=int((a==b).all(-1).sum()))
def forward(ids, cache):
    return model(input_ids=torch.tensor([ids],device=model.device), past_key_values=cache,
                 use_cache=True,logits_to_keep=1)
def path(case, budget):
    ids=case['prompt']
    cache=None
    for i in range(0,len(ids),budget):
        out=forward(ids[i:i+budget],cache)
        cache=out.past_key_values
    rows=[out.logits[0,-1].cpu()]
    for token in case['continuation']:
        out=forward([token],cache)
        cache=out.past_key_values
        rows.append(out.logits[0,-1].cpu())
    return torch.stack(rows)
result={}
with torch.inference_mode():
    for c in json.loads(Path('/inputs.json').read_text()):
        key=c['id']
        base=load_file(f'/ref/{key}.safetensors')['scores']
        engine=load_file(f'/eng/{key}.safetensors')
        n=len(c['prompt'])
        whole=path(c,n)
        split=path(c,min(64,(n+1)//2))
        result[key]=dict(length=n,reference_whole_vs_generate=compare(whole,base),
                         reference_split_vs_generate=compare(split,base),engine_split_vs_generate=compare(engine['chunk'],base),
                         engine_split_vs_reference_split=compare(engine['chunk'],split))
print(json.dumps(dict(ok=True, items=result)))
"""


def main():
    from run import HERE, ROOT, MODELS, DockerRuntime, PYTHON, _write_snapshot
    folder=HERE/"qwen3"
    rows = [row for p in folder.glob("[0-9]*.json") for row in json.loads(p.read_text())["rows"]]
    ordered=sorted(rows,key=lambda r:(max(r["chunk"]["tv"]),r["id"]))
    chosen={ordered[i]["id"] for i in (0,49,99)}
    if len(sys.argv) == 3:
        offset=int(sys.argv[2])
        assert offset in range(0,100,10)
        chosen=set(range(offset,offset+10))
    prompts=[p for p in json.loads((HERE/"panel.local.json").read_text()) if p["id"] in chosen]
    model,source=MODELS["qwen3"]
    runtime=DockerRuntime(ROOT/"tmp/models"/model,HERE,device=sys.argv[1],image="nanovllm-explore-worker:local")
    with tempfile.TemporaryDirectory(dir=ROOT/"tmp/tv_panel_100") as tmp:
        job=Path(tmp)
        candidate=_write_snapshot(job,(HERE.parent/source).read_bytes())
        inputs=job/"inputs.json"
        inputs.write_text(json.dumps(prompts))
        inputs.chmod(0o644)
        mounts=[(HERE/"worker.py","/panel.py"),(inputs,"/inputs.json")]
        ref=runtime._invoke(job,[PYTHON,"-B","/panel.py","reference"],mounts=mounts,scratch="/result",collect=job/"ref")
        assert ref["ok"] and ref["greedy_verified"]
        originals={c["id"]:c for p in folder.glob("[0-9]*.json") for c in json.loads(p.read_text())["cases"]}
        assert all(c==originals[c["id"]] for c in ref["cases"])
        inputs.write_text(json.dumps(ref["cases"]))
        eng=runtime._invoke(job,[PYTHON,"-B","/panel.py","engine"],mounts=[*mounts,(candidate,"/candidate.py")],
                            scratch="/result",collect=job/"eng")
        assert eng["ok"]
        result=runtime._invoke(job,[PYTHON,"-B","-c",DIAG],mounts=[(inputs,"/inputs.json"),(job/"ref","/ref"),(job/"eng","/eng")])
        assert result["ok"]
        original={r["id"]:max(r["chunk"]["tv"]) for r in rows}
        for key,info in result["items"].items():
            assert abs(info["engine_split_vs_generate"]["max_tv"]-original[int(key)])<1e-12
        if len(sys.argv) == 3:
            folder=HERE/"qwen3_native_chunk"
            folder.mkdir(exist_ok=True)
            dest=folder/f"{offset:03d}-{offset+9:03d}.json"
        else:
            dest=HERE/"qwen3_chunk_diagnosis.json"
        dest.write_text(json.dumps(result,indent=2)+"\n")


def summarize():
    folder=Path(__file__).resolve().parent/"qwen3_native_chunk"
    rows={}
    for path in sorted(folder.glob("[0-9]*.json")):
        batch=json.loads(path.read_text())
        assert batch["ok"] and rows.keys().isdisjoint(batch["items"])
        rows.update(batch["items"])
    assert set(map(int,rows)) == set(range(100))
    summary={}
    for key in next(iter(rows.values())):
        if key == "length":
            continue
        items=[row[key] for row in rows.values()]
        summary[key]=dict(exact_positions=sum(x["exact_positions"] for x in items),
                          total_positions=1700,passed_prompts=sum(x["max_tv"]<=0.01 for x in items),
                          maximum=max(x["max_tv"] for x in items))
    summary["same_threshold_outcome"]=sum(
        (row["reference_split_vs_generate"]["max_tv"]<=0.01)==(row["engine_split_vs_generate"]["max_tv"]<=0.01)
        for row in rows.values())
    (folder/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--summarize"]:
        summarize()
    else:
        main()
