"""同一个内部 API 在冻结的公开源码与原生张量上直接生成一次，并走正式验收。"""

import hashlib
import json
from pathlib import Path

from nanovllm_selector.port.explore.runtime import DockerRuntime, ROOT
from nanovllm_selector.port.explore.session import run_session
from nanovllm_selector.port.generate import make_chat
from nanovllm_selector.port.iterate import load_dotenv


def main():
    experiment = Path(__file__).resolve().parent
    packet = (experiment / "shared/packet.json").read_bytes()
    messages = json.loads(packet)
    assert isinstance(messages, list) and all(m["role"] in {"system", "user"} for m in messages)
    print("packet_sha256", hashlib.sha256(packet).hexdigest(), flush=True)
    load_dotenv()
    client = make_chat(model="deepseek-flash", reasoning_effort="max", timeout=600,
                       on_metadata=lambda info: print(json.dumps(info), flush=True))
    out = experiment / "fixed_packet"
    runtime = DockerRuntime(ROOT / "tmp/models/deepseek-v3-tiny-katuni4ka", out,
                            image="nanovllm-explore-worker:local", device="2")
    result = run_session(messages=messages, chat=client, runtime=runtime, out_dir=out,
                         max_turns=1, max_attempts=1, log=print)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(not result["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
