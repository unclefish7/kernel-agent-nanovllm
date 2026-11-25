"""用内部 DeepSeek 重放同一个观测任务，两组只相差一条通用定位指令。"""

import argparse
import hashlib
import json
from pathlib import Path

from nanovllm_selector.port.explore.runtime import DockerRuntime, ROOT
from nanovllm_selector.port.explore.session import TOOLS, TOOL_NAMES, _tool_reply
from nanovllm_selector.port.generate import make_chat
from nanovllm_selector.port.iterate import load_dotenv


OUT = Path(__file__).resolve().parent
RULE = ("先确认探针传入的是哪一侧的模型。从该对象自己的模块树确认路径，"
        "在诊断标出的输入或输出处取得一次实际数值，再决定如何修改。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("original", "clarified"))
    args = parser.parse_args()
    recorded = json.loads((OUT / "observation/case.json").read_text())["recorded"]
    diagnostic = recorded["diagnosis"]
    original = recorded["previous_request"]
    text = ("你在定位模型适配的数值差异。下方是此前已获得的源码、模块树、诊断和最后一次调用。"
            "请用实际工具观测报告里首次有差异的位置在之前这段 8 词元输入上的张量，"
            "取得其形状、类型和前四个数。试验最多允许八轮，不需要编写适配代码。\n"
            + json.dumps(recorded, ensure_ascii=False))
    messages = [{"role": "user", "content": text + ("\n" + RULE if args.arm == "clarified" else "")}]
    out = OUT / ("lookup_" + args.arm)
    out.mkdir(exist_ok=False)
    (out / "prompt.json").write_text(json.dumps(messages, ensure_ascii=False, indent=2) + "\n")
    load_dotenv()
    usage = []
    chat = make_chat(model="deepseek-flash", reasoning_effort="max", timeout=360, on_metadata=usage.append)
    runtime = DockerRuntime(ROOT / "tmp/models/deepseek-v3-tiny-katuni4ka", out,
                            image="nanovllm-explore-worker:local", device="1")
    reference = json.loads((OUT / "observation/report.json").read_text())["observations"][0]
    result = {"ok": False, "arm": args.arm, "common_sha256": hashlib.sha256(text.encode()).hexdigest(),
              "calls": [], "repeated_failed_request": 0, "api_responses": usage}
    native_runs = set()
    with (out / "tools.jsonl").open("x") as ledger:
        for turn in range(1, 9):
            reply = chat(messages, TOOLS)
            messages.append(reply)
            result["turns"] = turn
            calls = reply.get("tool_calls") or []
            if not calls:
                break
            for call in calls:
                name = call["function"]["name"]
                query = json.loads(call["function"]["arguments"])
                answer = (runtime.call(name, query) if name in TOOL_NAMES else
                          {"ok": False, "error": "未知工具"})
                event = {"id": call["id"], "turn": turn, "tool": name,
                         "arguments": query, "result": answer}
                print(json.dumps(event, ensure_ascii=False), file=ledger, flush=True)
                messages.append(_tool_reply(event))
                result["calls"].append(name)
                if name == "run_model":
                    result["repeated_failed_request"] += int(query == original)
                    if (query.get("target") == "hf" and query.get("prompt_ids") == original["prompt_ids"]
                            and answer.get("hf_reliable") is True):
                        native_runs.add(answer["run_id"])
                item = answer.get("item") or {}
                if (name == "observe" and query.get("run_id") in native_runs and item.get("step") == 0
                        and item.get("module") == diagnostic["hf_path"] and item.get("port") == "input.args.0"
                        and item.get("shape") == reference["shape"] and item.get("dtype") == reference["dtype"]
                        and answer.get("offset") == 0 and answer.get("values", [])[:4] == reference["values"]):
                    result.update(ok=True, measured=item["shape"], values=reference["values"])
            if result["ok"]:
                break
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
