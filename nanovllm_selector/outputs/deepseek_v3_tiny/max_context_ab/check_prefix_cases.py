"""在两个隔离进程中，用额外文本及前缀比例检查已冻结的候选。"""

import argparse
import hashlib
import json
from pathlib import Path

from nanovllm_selector.port.explore.public_case import PublicCase
from nanovllm_selector.port.explore.runtime import DockerRuntime


CASES = {
    "pages": ([300, 540, 777], "A telescope records the same field each night. Compare the stars after sunrise. "),
    "suffixes": ([260, 509, 737], "沿河的小路经过三座桥。观察每段路上树影的方向，然后写下天气。"),
}
RESERVED_CASES = {
    "garden": ([289, 612, 953], "Check the soil in each bed before watering. Keep one record for every week. "),
    "tides": ([284, 515, 681], "记录潮水经过每个标记时的高度和时间，再比较不同日子的读数。"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--set", choices=["initial", "reserved", "standard"], default="initial")
    args = parser.parse_args()
    digest = hashlib.sha256(args.candidate.read_bytes()).hexdigest()
    passed = True
    runs = {"public": None, "holdout": None}
    if args.set != "standard":
        source = CASES if args.set == "initial" else RESERVED_CASES
        runs = {name: PublicCase(fragment * 400, tuple(lengths)) for name, (lengths, fragment) in source.items()}
    for name, case in runs.items():
        runtime = DockerRuntime(args.model, args.out, image="nanovllm-explore-worker:local",
                                device=args.device, timeout=480, public_case=case)
        report = runtime.evaluate(args.candidate, holdout=name == "holdout")
        if report.get("candidate_sha256") != digest:
            raise ValueError("候选文件与报告摘要不同")
        if case is not None and report.get("stage") == "compare" and (
                report.get("lengths") != list(case.lengths)
                or report.get("prompt_sha256") != hashlib.sha256(case.text.encode()).hexdigest()
                or report.get("public_case_sha256") != case.sha256):
            raise ValueError("参照使用的文本或长度与本次指定的用例不同")
        with (args.out / f"{name}.json").open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, allow_nan=False, indent=2)
            file.write("\n")
        print(name, report.get("matched"), report.get("total"), report.get("error", ""), flush=True)
        passed = passed and report.get("ok") is True
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
