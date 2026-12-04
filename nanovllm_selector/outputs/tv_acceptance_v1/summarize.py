"""汇总真实回执。校验冻结身份、语料隔离及 GLM 同套输入。"""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", action="store_true", help="汇总封版前的排查运行")
    args = parser.parse_args()
    folder = HERE / ("runs" if args.diagnostic else "final_runs")
    release = None if args.diagnostic or not folder.exists() else read(HERE / "release.json")
    specs = read(HERE / "frozen.json")["candidates"]
    reports, inputs, seen = [], {}, {}
    for run in sorted(folder.glob("gpu*-*")):
        spec_name = run.name.split("-")[1]
        spec = specs[spec_name]
        policy = read(run / "protocol.json")
        if release and policy != release["policies"][spec_name]:
            raise ValueError(f"报告协议与定版清单不符 {run}")
        for scope in ("public", "holdout"):
            path = run / f"{scope}.json"
            if not path.is_file():
                continue
            wrapper = read(path)
            report = wrapper["report"]
            table = report.get("tv_report", {})
            result = dict(model=spec_name, scope=scope, raw=str(path.relative_to(HERE)),
                          outcome=report["outcome"], elapsed_seconds=wrapper["elapsed_seconds"],
                          gpu=policy["device"], pci=wrapper["gpu_before"]["pci"],
                          error=report.get("error"))
            reports.append(result)
            if not table:
                continue
            if (report["acceptance_protocol"] != policy or report["holdout"] != (scope == "holdout")
                    or table["worker_image_id"] != spec["image_id"] or table["scope"] != scope
                    or table["corpus_sha256"] != policy[scope] or table["prefix_limitation"] != policy["prefix_limitation"]
                    or (table["prefix_limitation"] is None) != spec["require_reuse"]
                    or any(x.get("checkpoint_sha256") != spec["checkpoint_sha256"] for x in (table, report, policy))
                    or any(x.get("candidate_sha256") != spec["candidate_sha256"] for x in (table, report))):
                raise ValueError(f"报告与冻结清单不符 {path}")
            rows = table["rows"]
            ids = [r["id"] for r in rows]
            if len(set(ids)) != len(rows):
                raise ValueError(f"样本编号重复 {path}")
            result.update(rows=len(rows), summary=table["summary"], threshold=table["threshold"],
                          severe_threshold=table["severe_threshold"], first_severe=table["first_severe"],
                          first_hard=table["first_hard_error"], first_reference=table["first_reference_error"],
                          input_manifest_sha256=table["input_manifest_sha256"],
                          checkpoint_sha256=spec["checkpoint_sha256"], candidate_sha256=spec["candidate_sha256"],
                          exact_diagnostic=report["exact_diagnostic"],
                          hits=dict(Counter(str(r.get("prefix_hit")) for r in rows if "prefix_hit" in r)),
                          expected_hits=dict(Counter(str(r["prefix_expected"]) for r in rows if "prefix_expected" in r)))
            problems = Counter((p, i["origin"], i["error"]) for r in rows for p, errors in r["issues"].items()
                               for i in errors)
            result["issues"] = [dict(path=p, origin=o, error=e, count=n) for (p, o, e), n in problems.most_common()]
            if sorted(ids) == list(range(policy["samples"])):
                # 两份 GLM 使用同一个 checkpoint、镜像、能力和 GPU，候选不会进入协议摘要。
                group = (spec["checkpoint_sha256"], policy[scope], scope)
                if inputs.setdefault(group, table["input_manifest_sha256"]) != table["input_manifest_sha256"]:
                    raise ValueError(f"同一协议、同一套输入出现多个摘要 {path}")
                if table.get("input_manifest"):
                    frozen = (run / table["input_manifest"]).read_bytes()
                    if hashlib.sha256(frozen).hexdigest() != table["input_manifest_sha256"]:
                        raise ValueError(f"冻结输入内容与记录不符 {path}")
                case_ids = {r["case_sha256"] for r in rows}
                if len(case_ids) != len(rows) or case_ids & seen.get((spec_name, "holdout" if scope == "public" else "public"), set()):
                    raise ValueError(f"样本摘要重复 {path}")
                seen[spec_name, scope] = case_ids
    expected = {(name, scope) for name in specs for scope in ("public", "holdout")}
    got = {(r["model"], r["scope"]) for r in reports}
    print(json.dumps(dict(reports=reports, reports_written=len(reports), diagnostic=args.diagnostic,
                          missing=sorted(expected - got),
                          expected_model_scopes=len(specs) * 2),
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
