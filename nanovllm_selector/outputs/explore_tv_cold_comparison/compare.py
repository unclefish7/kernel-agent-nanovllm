"""在宿主离线核对新旧回执。只写汇总统计，用例原文和逐步分数留在各自会话。"""

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parent
CHECKS = ("criterion", "checkpoint_sha256", "tokenizer_sha256", "worker_image_id",
          "hf_attention", "public", "holdout", "samples", "decode_steps",
          "prefix_block_size", "prefix_limitation", "threshold", "severe_threshold")
OLD_SESSIONS = {
    "deepseek_v3": ["deepseek_v3_tiny/max_context_ab/autonomous", "deepseek_v3_tiny/max_context_ab/refinement"],
    "glm5": ["glm5_dsa_tiny/tv_cold/session"],
    "qwen4": ["qwen4_exp_tiny/explore"],
}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counts(trace):
    return {"turns": trace["turns"], "tool_calls": trace["tool_calls"],
            "generated_candidates": sum(h["turn"] > 0 for h in trace["history"])}


def inputs(report):
    return {r["id"]: r["case_sha256"] for r in (report.get("tv_report") or {}).get("rows", [])}


def scores(report):
    table = report.get("tv_report") or {}
    rows = table.get("rows", [])
    hits = [r["prefix_hit"] == r["prefix_expected"] for r in rows if r.get("prefix_hit") is not None]
    result = {"ok": report.get("ok"), "outcome": report.get("outcome"), "stage": report.get("stage"),
              "candidate_sha256": report.get("candidate_sha256"), "exact": {
                  k: v for k, v in (report.get("exact_diagnostic") or {}).items() if k in ("matched", "total")},
              "scores": table.get("summary"), "checked_prefix_pairs": len(hits), "hit_pairs": sum(hits)}
    if not report.get("holdout"):
        for key in ("first_hard_error", "first_reference_error", "first_severe"):
            result[key] = table.get(key)
    return result


def compare(name, config):
    folder = HERE / name / "session"
    policy = read(folder / "acceptance_protocol.json")
    trace = read(folder / "trace.json")
    new = {"source_sha256": policy["worker_source_sha256"], "device": policy["device"], **counts(trace),
           "stage": trace.get("stage"), "outcome": trace.get("outcome"), "ok": trace["ok"], "public": [],
           "accepted_model": trace.get("accepted_model"), "holdout": None}
    baselines = {}
    raw = {}
    for key in config["baselines"]:
        directory, = (OUTPUTS / "tv_acceptance_v1/final_runs").glob("gpu*-"+key+"-*")
        old = read(directory / "protocol.json")
        for field in CHECKS:
            if policy[field] != old[field]:
                raise ValueError(f"{name}/{key}: 验收配置 {field} 有差异")
        baselines[key] = {"directory": directory.relative_to(OUTPUTS).as_posix(), "device": old["device"],
                          "source_sha256": old["worker_source_sha256"]}
        for scope in ("public", "holdout"):
            doc = read(directory / f"{scope}.json")["report"]
            baselines[key][scope] = scores(doc)
            if scope in raw and inputs(doc) != raw[scope]:
                raise ValueError(f"{key}: 两份历史候选的 {scope} 输入不同")
            raw[scope] = inputs(doc)
    reports = [(h["path"], "public", h["turn"]) for h in trace["history"]]
    frozen = folder / "holdout_selection.json"
    for report_path in folder.glob("attempt_*.holdout.json"):
        if not frozen.exists():
            raise ValueError("独立验收前缺少冻结记录")
        reports.append((report_path.name.replace(".holdout.json", ".py"), "holdout", None))
    for filename, scope, turn in reports:
        candidate = folder / filename
        report = read(candidate.with_suffix(".report.json" if scope == "public" else ".holdout.json"))
        if report.get("candidate_sha256") != sha(candidate):
            raise ValueError(f"{filename}: 源码与报告的候选摘要不同")
        cases = inputs(report)
        if any(raw[scope].get(i) != digest for i, digest in cases.items()):
            raise ValueError(f"{filename}: {scope} 样本与历史输入不同")
        item = {"file": filename, "turn": turn, "identical_cases": len(cases), **scores(report)}
        if scope == "public":
            new["public"].append(item)
        else:
            if new["holdout"] is not None:
                raise ValueError("同一会话出现多次独立验收")
            new["holdout"] = item
    if new["accepted_model"]:
        if (not new["holdout"] or not new["holdout"]["ok"]
                or sha(folder / new["accepted_model"]) != new["holdout"]["candidate_sha256"]):
            raise ValueError("发布文件与独立验收结果不一致")
    new["distinct_candidates"] = len({item["candidate_sha256"] for item in new["public"]})
    first = next((item for item in new["public"] if item["ok"]), None)
    new["first_public_pass"] = {"file": first["file"], "turn": first["turn"]} if first else None
    return {"historical_runs": {s: counts(read(OUTPUTS / s / "trace.json")) for s in OLD_SESSIONS[name]},
            "baselines": baselines, "new": new}


if __name__ == "__main__":
    plan = read(HERE / "experiment.json")
    summary = {name: compare(name, cfg) for name, cfg in plan["models"].items()}
    (HERE / "comparison.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
