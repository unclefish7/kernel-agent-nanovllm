"""独立验证所有位置、实际分块与输入历史，按冻结规则统计。"""
import json
import math
from pathlib import Path

from run import HERE, MODELS


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values)*fraction)-1]


def load_cases(name):
    cases, reports = {}, []
    for path in sorted((HERE/name).glob("[0-9]*.json")):
        batch = json.loads(path.read_text())
        assert batch["ok"] and batch["reference"]["greedy_verified"] is True
        reports.append(batch)
        for c, row in zip(batch["cases"],batch["rows"],strict=True):
            idx = row["id"]
            assert idx == c["id"] and idx not in cases and len(c["continuation"]) == 16
            n = len(c["prompt"])
            budget = min(64,(n+1)//2)
            assert batch["plans"][str(idx)] == {"full":[n],"chunk":[min(budget,n-j) for j in range(0,n,budget)]}
            for mode in ("full","chunk"):
                metrics = row[mode]
                assert all(len(metrics[key]) == 17 for key in ("tv","exact","top1"))
                assert all(math.isfinite(d) and 0 <= d <= 1 for d in metrics["tv"])
            cases[idx] = (row,c)
    assert set(cases) == set(range(100))
    assert len({tuple(c["prompt"]) for _,c in cases.values()}) == 100
    assert all(b["identity"] == reports[0]["identity"] and b["image"] == reports[0]["image"]
               and b["reference"] == reports[0]["reference"] for b in reports)
    manifest = json.loads((HERE/"models.json").read_text())[name]
    assert reports[0]["identity"]["candidate_sha256"] == manifest["candidate_sha256"]
    return cases, reports


def collect(name, protocol):
    cases, reports = load_cases(name)
    theta = protocol["rules"]["theta"]
    per_prompt = {i:max(max(row[m]["tv"]) for m in ("full","chunk")) for i,(row,_) in cases.items()}
    groups = {}
    for mode in ("full","chunk"):
        for phase,steps in (("prefill",[0]),("decode",range(1,17)),("all",range(17))):
            scores = [max(row[mode]["tv"][j] for j in steps) for row,_ in cases.values()]
            groups[f"{mode}_{phase}"] = dict(pass_prompts=sum(d<=theta for d in scores),max_tv=max(scores),
                exact_positions=sum(row[mode]["exact"][j] for row,_ in cases.values() for j in steps),
                top1_positions=sum(row[mode]["top1"][j] for row,_ in cases.values() for j in steps))
    worst = max(per_prompt,key=per_prompt.get)
    row,case = cases[worst]
    mode,step = max(((m,j) for m in ("full","chunk") for j in range(17)),key=lambda t:row[t[0]]["tv"][t[1]])
    values = list(per_prompt.values())
    return dict(identity=reports[0]["identity"],image=reports[0]["image"],reference=reports[0]["reference"],
                pci=sorted({b["pci"] for b in reports}),prompts=len(cases),positions=len(cases)*34,
                passed=sum(d<=theta for d in values),threshold_scan={str(t):sum(d<=t for d in values)
                for t in protocol["rules"]["other_thresholds"]},p50=percentile(values,.5),p95=percentile(values,.95),
                p99=percentile(values,.99),max_tv=max(values),worst=dict(id=worst,mode=mode,step=step,length=len(case["prompt"])),
                modes=groups,shifted_detected=sum(r["shifted_max_tv"]>theta for r,_ in cases.values()),
                changed_top1_despite_passing=sum(per_prompt[i]<=theta and
                    any(not all(r[m]["top1"]) for m in ("full","chunk")) for i,(r,_) in cases.items()),
                by_source={s:sum(per_prompt[i]<=theta for i in seq) for s,seq in
                           (("zh",range(20)),("en",range(20,40)),("code",range(40,100)))},
                length_range=[min(len(c["prompt"]) for _,c in cases.values()),max(len(c["prompt"]) for _,c in cases.values())])


if __name__ == "__main__":
    protocol = json.loads((HERE/"protocol.json").read_text())
    summary = {name:collect(name,protocol) for name in MODELS}
    (HERE/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
