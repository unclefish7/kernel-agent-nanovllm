"""用公开文本的真实分词，在 MI100 上检查长输入校准和观测端口。"""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from nanovllm_selector.port.explore.public_case import PublicCase
from nanovllm_selector.port.explore.runtime import DockerRuntime, PYTHON


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    case = PublicCase.read(args.case)
    runtime = DockerRuntime(args.model, args.out, image="nanovllm-explore-worker:local",
                            device=args.device, timeout=480, public_case=case)
    node = "model.layers.0.self_attn.o_proj"
    request = dict(target="hf", public_prompt_length=540, prompt_chunks=[256, 284],
                   decode_ids=[23, 29], watch=[node])
    reply = runtime.call("run_model", request)
    if reply.get("status") != "ok" or not reply.get("hf_reliable"):
        raise ValueError(str(reply.get("error", reply.get("calibration")))[:1500])
    details = runtime.call("observe", {"run_id": reply["run_id"], "limit": 0})
    p = details["provenance"]
    assert p["public_case_sha256"] == case.sha256 and p["prompt_chunks"] == [256, 284]
    ids_digest = hashlib.sha256(json.dumps(p["prompt_ids"]).encode()).hexdigest()
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        # 在独立的容器中直接调用原生分词器，不经过 run_model。
        direct = """
import hashlib, json
from transformers import AutoTokenizer
tokens = AutoTokenizer.from_pretrained("/model", local_files_only=True)(json.load(open("/input.json"))["text"]).input_ids[:540]
print(json.dumps({"ok": True, "length": len(tokens), "sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest()}))
"""
        raw = runtime._invoke(Path(temp), [PYTHON, "-B", "-c", direct], mounts=[(args.case.resolve(), "/input.json")])
    assert raw == {"ok": True, "length": 540, "sha256": ids_digest}
    calibration = details["calibration"]
    assert len(calibration["steps"]) == 4 and all(row["exact"] and row["finite"] for row in calibration["steps"])
    windows = []
    for step, width in enumerate([256, 284, 1, 1]):
        row = runtime.call("observe", dict(run_id=reply["run_id"], module=node, step=step,
                           call=0, port="input.args.0", limit=4))
        item = row["item"]
        assert item["origin"] == "forward_hook" and item["shape"] == [1, width, 4]
        windows.append(dict(step=step, shape=item["shape"], dtype=item["dtype"],
                            stride=item["stride"], values=row["values"]))
    report = dict(request=request, run_id=reply["run_id"], public_case_sha256=case.sha256,
                  prompt_ids_sha256=ids_digest, independent_tokenizer=raw, calibration=calibration, windows=windows)
    with (args.out / "report.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(reply["status"], [row["shape"] for row in windows])


if __name__ == "__main__":
    main()
