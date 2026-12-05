"""主动探索的宿主入口；旧图驱动命令转到 deprecated.graph_port。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .generate import REASONING_EFFORTS

REPO_ROOT = Path(__file__).resolve().parents[2]
DOTENV = REPO_ROOT / "nanovllm_selector" / ".env"


def load_dotenv(path: Path = DOTENV) -> list[str]:
    """把一个 .env 文件读进 os.environ（已存在的变量不覆盖），返回读到的键。"""
    loaded: list[str] = []
    if not Path(path).exists():
        return loaded
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def explore_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Explore 主动探索、生成 Python 候选并按同路径 TV 验收")
    parser.add_argument("--model", required=True, help="HF 模型目录（必须有权重）")
    parser.add_argument("--public-case", type=Path, help="探索会话的公开验收 JSON，含 text 与递增的 lengths；恢复时可省略")
    parser.add_argument("--resume", action="store_true", help="从同一输出目录继续主动探索，预算为累计上限")
    parser.add_argument("--from-candidate", type=Path, help="原样冻结此 Python 文件作为首个候选，先验收再按需修订")
    parser.add_argument("--graph", type=Path, help="参考图 JSON；主动探索时可省略")
    parser.add_argument("--spec", type=Path, default=REPO_ROOT / "contracts/nanovllm/spec.yaml", help="引擎规约")
    parser.add_argument("--kernels", type=Path, default=REPO_ROOT / "kernels/index.md", help="算子库索引")
    parser.add_argument("--template", type=Path, default=REPO_ROOT / "nano-vllm/nanovllm/models/qwen3.py", help="引擎模型模板")
    parser.add_argument("--out-dir", type=Path, required=True, help="每轮生成的文件放这里")
    parser.add_argument("--max-iters", type=int, default=6, help="最多验收几份候选，默认 6")
    parser.add_argument("--max-turns", type=int, default=64, help="探索模式最多调用 agent 的轮数，默认 64")
    parser.add_argument("--worker-image", default="nanovllm-explore-worker:local", help="本机的隔离执行镜像")
    parser.add_argument("--hf-attention", choices=("eager", "sdpa"), help="本次探索与验收的 Transformers 注意力实现")
    parser.add_argument("--prefix-limitation", type=Path,
                        help="宿主预先确认的前缀能力限制 JSON，含 checkpoint_sha256、reason 和 evidence；默认实测并单独认证，基础验收独立判定")
    parser.add_argument("--device", default="0", help="探索模式使用的物理 GPU 编号")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--reasoning-effort", choices=("off", *REASONING_EFFORTS),
                        help="探索模式默认 max，思考与代码共用 65536 个输出 token。off 使用原请求配置")
    parser.add_argument("--timeout", type=float, default=180.0, help="单次 API 请求超时秒数")
    args = parser.parse_args(argv)

    public_case = None
    case_path = args.public_case
    if args.resume and case_path is None:
        frozen = args.out_dir / "public_case.json"
        if frozen.exists():
            case_path = frozen
    if case_path is not None:
        from .explore.public_case import PublicCase

        try:
            public_case = PublicCase.read(case_path)
        except (OSError, ValueError) as exc:
            parser.error(f"公开用例无效：{exc}")

    loaded = load_dotenv()
    if loaded:
        print(f"从 .env 读取了 {len(loaded)} 项配置")

    chat_options = dict(api_key_env=args.api_key_env, api_base=args.api_base,
                        model=args.llm_model, timeout=args.timeout)
    effort = args.reasoning_effort or "max"
    if effort not in (None, "off"):
        chat_options.update(reasoning_effort=effort,
                            on_metadata=lambda data: print(json.dumps(data, ensure_ascii=False), flush=True))

    from .explore.runtime import DockerRuntime
    from .explore.session import initial_messages, run_session
    from .generate import make_chat

    model = Path(args.model).resolve()
    messages = initial_messages(model, args.spec, args.kernels, args.template, args.graph, public_case=public_case)
    client = None

    def call(turn_messages, tools):
        nonlocal client
        if client is None:
            client = make_chat(**chat_options)
        return client(turn_messages, tools)

    limitation = None
    if args.prefix_limitation is not None:
        from .explore.public_case import read_bounded
        limitation = json.loads(read_bounded(args.prefix_limitation, 16 << 10))
    runtime = DockerRuntime(model, args.out_dir, image=args.worker_image, device=args.device, public_case=public_case,
                            hf_attention=args.hf_attention, prefix_limitation=limitation)
    result = run_session(messages=messages, chat=call, runtime=runtime, out_dir=args.out_dir,
                         max_attempts=args.max_iters, max_turns=args.max_turns, resume=args.resume,
                         from_candidate=args.from_candidate, log=print)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    """兼容历史命令。带 --explore 时运行当前流程，其余参数转交图驱动入口。"""
    args = list(sys.argv[1:] if argv is None else argv)
    if args in (["-h"], ["--help"]):
        return explore_main(args)
    if "--explore" in args:
        return explore_main([arg for arg in args if arg not in ("--explore", "--exact")])
    for flag in ("--resume", "--from-candidate", "--public-case", "--prefix-limitation"):
        if any(arg.split("=", 1)[0] == flag for arg in args):
            argparse.ArgumentParser().error(f"{flag} 需要 --explore")
    from ..deprecated.graph_port.iterate import main as graph_main
    return graph_main(args)


def __getattr__(name):
    if name in ("build_feedback", "run_loop", "subprocess_evaluate"):
        from ..deprecated.graph_port import iterate
        return getattr(iterate, name)
    raise AttributeError(name)


if __name__ == "__main__":
    raise SystemExit(main())
