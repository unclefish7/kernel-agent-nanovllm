"""用正式公开验收器测试词表输出反序的 Qwen3，保留每一步的实测 TV。"""

import hashlib
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from nanovllm_selector.port.explore.runtime import DockerRuntime


def main():
    accepted = HERE / "cold_qwen3_final/session/model_qwen3.py"
    data = accepted.read_bytes()
    if hashlib.sha256(data).hexdigest() != "7929754a90b084c12f2b802f2aa466506f86f24fb04e6a28cb06b3e2d7c596fc":
        raise ValueError("原模型与已验收的候选不符")
    line = b"        return self.lm_head(hidden_states)\n"
    if data.count(line) != 1:
        raise ValueError("未找到唯一的词表输出")
    out = HERE / "qwen3_reversed_vocab"
    out.mkdir()
    candidate = out / "reversed_vocab.py"
    candidate.write_bytes(data.replace(line, line.rstrip() + b".flip(-1)\n"))
    rt = DockerRuntime(ROOT / "tmp/models/Qwen3-0.6B", out, device="3", image="nanovllm-explore-worker:local",
                       hf_attention="sdpa", timeout=900)
    expected = json.loads((HERE / "cold_qwen3_final/session/acceptance_protocol.json").read_bytes())
    if rt.acceptance_protocol != expected:
        raise ValueError("负对照验收条件与原模型不同")
    report = rt.evaluate(candidate)
    (out / "public.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    table = report["tv_report"]
    if (report["outcome"] != "candidate_failed" or table["first_severe"] is None
            or table["first_hard_error"] is not None or table["first_reference_error"] is not None
            or len(table["rows"]) != 100 or any(row["prefix_hit"] != 256 for row in table["rows"])):
        raise ValueError("词表负对照的失败原因或样本覆盖与预期不符")
    print(table["summary"], table["first_severe"])


if __name__ == "__main__":
    main()
