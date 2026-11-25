"""在相同提示词元上重放旧探针，并观测逐层诊断指出的原生边界。"""

import hashlib
import json
from pathlib import Path

from nanovllm_selector.port.explore.runtime import DockerRuntime, ROOT


def main():
    out = Path(__file__).resolve().parent
    case = json.loads((out / "case.json").read_text())
    recorded = case["recorded"]
    bad = recorded["previous_request"]
    diag = recorded["diagnosis"]
    path = diag["hf_path"]
    runtime = DockerRuntime(ROOT / "tmp/models/deepseek-v3-tiny-katuni4ka", out,
                            image="nanovllm-explore-worker:local", device="0")
    old = runtime.call("run_model", bad)
    assert old.get("error") == recorded["previous_result"]["error"], old
    native = runtime.call("run_model", {"target": "hf", "prompt_ids": bad["prompt_ids"],
                                        "decode_ids": [9, 10], "watch": [path]})
    assert native.get("ok") and native.get("hf_reliable") is True, native
    windows = []
    for step in range(3):
        listed = runtime.call("observe", {"run_id": native["run_id"], "view": "selectors",
                                          "module": path, "step": step, "limit": 48})
        target = next(s for s in listed["selectors"] if s["port"] == "input.args.0")
        found = runtime.call("observe", dict(target, limit=4))
        assert found.get("status") == "ok" and len(found["values"]) == 4, found
        windows.append(dict(step=step, selector=target, shape=found["item"]["shape"],
                            dtype=found["item"]["dtype"], values=found["values"]))
    report = {"old_turns": case["old_turns"],
              "old_probe_sha256": hashlib.sha256(bad["probe"].encode()).hexdigest(),
              "old_result_reproduced": old, "diagnostic_boundary": diag,
              "prompt_ids": bad["prompt_ids"], "decode_ids": [9, 10],
              "native": native["provenance"], "calibration": native["calibration"],
              "observations": windows}
    filename = "report_recovery.json" if "next_read_code" in old else "report.json"
    (out / filename).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"error_reproduced": old["error"], "module": path,
                      "native_shapes": [row["shape"] for row in windows],
                      "calibration": native["calibration"]["status"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
