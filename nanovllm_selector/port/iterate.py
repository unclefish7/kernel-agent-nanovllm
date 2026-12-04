"""迭代式移植：生成 → 在引擎里跑 → 与 transformers 对比 → 回灌真实报错 → 再来。

循环的停止条件由代码判定，不靠模型自觉：

- 引擎里的 logits 与 transformers 对齐  → 成功；
- 轮数用完                              → 失败，留下每一轮的文件与报告。

模型的输出只被当作候选；是不是"对"，永远由 `evaluate.py` 在真实引擎里跑一遍说了算。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from .generate import REASONING_EFFORTS, make_llm, strip_code_fence
from .prompt import build_messages, load_graph

REPO_ROOT = Path(__file__).resolve().parents[2]
DOTENV = REPO_ROOT / "nanovllm_selector" / ".env"

STAGE_NAMES = {
    "load": "按路径导入候选文件",
    "class": "找出 ForCausalLM 类",
    "run": "在引擎里构造、装权重、跑前向",
    "compare": "与 transformers 的 logits 对比",
    "reference": "独立 HF 参照",
    "input": "准备评测输入",
}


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


def _diagnostic_feedback(diagnosis: dict) -> list[str]:
    if diagnosis.get("error"):
        return ["附加诊断未完成：" + str(diagnosis["error"])[-600:]]
    lines = [f"单请求 prefill 诊断，长度 {diagnosis.get('length')}。"]
    diff = diagnosis.get("first_difference") or {}
    if diff.get("engine_path") and diff.get("hf_path") and (
        (diff.get("different_elements") or 0) > 0 or (
            "elements" in diff and diff.get("engine_dtype") != diff.get("hf_dtype")
        ) or diff.get("kind") == "shape_mismatch"
    ):
        lines.append("按候选执行顺序，首个可对齐的分歧边界：")
        for side, label in (("engine", "候选"), ("hf", "HF")):
            meta = diff[side] if isinstance(diff.get(side), dict) else {}
            lines.append(f"- {label} {diff[side + '_path']} ({diff.get(side + '_phase')})，"
                         f"{diff.get(side + '_shape')} {diff.get(side + '_dtype', '')}，{meta.get('view', '')}")
        if diff.get("max_abs_diff") is not None:
            lines.append(f"边界最大绝对误差 {diff['max_abs_diff']:.6g}，"
                         f"{diff.get('different_elements')}/{diff.get('elements')} 项不同。")
        previous = diff.get("previous_match")
        if isinstance(previous, list) and len(previous) == 3:
            path, phase, _ = previous
            lines.append(f"此前已匹配 {path} ({phase})。")
    else:
        lines.append("该提示长度的逐模块对比没有确认分歧边界。")
    logits = diagnosis.get("logits") or {}
    if logits.get("max_abs_diff") is not None:
        lines.append(f"该次诊断输出 logits 的最大绝对误差为 {logits['max_abs_diff']:.6g}。")
    elif logits:
        lines.append(f"该次诊断输出 logits：{logits.get('reason', '包含非有限值')}。")
    return lines


def build_feedback(report: dict, code: str = "") -> str:
    """把一份评测报告改写成给模型看的"哪里错了"。"""
    stage = report.get("stage", "?")
    lines = [f"上一次生成的文件没有通过，失败在「{STAGE_NAMES.get(stage, stage)}」。"]
    error = str(report.get("error") or "").strip()
    if error:
        lines += ["", "真实报错：", "```", error[-3000:], "```"]
    if report.get("diagnosis"):
        lines += ["", *_diagnostic_feedback(report["diagnosis"])]
    elif report.get("criterion") == "exact" and stage == "compare":
        called = [name for name in ("self.qkv_proj", "self.gate_up_proj", "SiluAndMul")
                  if name + "(" in code]
        if called:
            lines.append("上一版仍调用了 " + "、".join(called) +
                         "。按单卡实现依据的投影与激活代码修正；继续复用打包参数本身，"
                         "将每个投影单独执行，并在模型类型下依次做激活和乘法。")
    rows = report.get("comparisons") or []
    if rows:
        lines += ["", "数值对比（不同长度各跑一次 prefill，与 transformers 对齐）："]
        for item in rows:
            if item.get("reason"):
                lines.append(f"- 长度 {item.get('length')}：{item['reason']}")
                continue
            lines.append(
                f"- 长度 {item.get('length')}: top-1 {item.get('argmax_actual')} vs "
                f"{item.get('argmax_expected')}，最大绝对误差 "
                f"{item.get('max_abs_diff'):.6g}，余弦 {item.get('cosine'):.6f}"
                f"{'' if item.get('ok') else '  ← 未通过'}"
            )
    elif report.get("comparison"):
        item = report["comparison"]
        lines += [
            "",
            "数值对比：",
            f"- 引擎 top-1 = {item.get('argmax_actual')}，"
            f"transformers top-1 = {item.get('argmax_expected')}",
            f"- 最大绝对误差 = {item.get('max_abs_diff', float('nan')):.4f}",
            f"- 余弦相似度 = {item.get('cosine', float('nan')):.6f}",
        ]

    decode = report.get("decode") or {}
    decode_items = decode.get("items") or []
    if decode_items:
        bad = [item for item in decode_items if not item.get("ok")]
        lines += [
            "",
            f"逐 token 生成（真正走 KV cache 的 {decode.get('steps')} 步）："
            f"{decode.get('matched')}/{decode.get('steps')} 步通过。",
        ]
        for item in bad[:4]:
            if item.get("reason"):
                lines.append(f"- 第 {item.get('step')} 步：{item['reason']}")
                continue
            lines.append(
                f"- 第 {item.get('step')} 步: top-1 {item.get('argmax_actual')} vs "
                f"{item.get('argmax_expected')}，最大绝对误差 "
                f"{item.get('max_abs_diff'):.6g}，余弦 {item.get('cosine'):.6f}  ← 未通过"
            )
    lines += ["", "请输出修正后的完整文件：只输出 Python 代码，不要解释、不要补丁。"]
    return "\n".join(lines)


def run_loop(
    *,
    messages: list[dict],
    call_llm: Callable[[list[dict]], str],
    evaluate: Callable[[Path], dict],
    out_dir: Path,
    max_iters: int = 3,
    log: Callable[[str], None] | None = None,
) -> dict:
    """跑最多 `max_iters` 轮；返回 {ok, attempt, path, report, history}。"""
    if max_iters < 1:
        raise ValueError("max_iters 至少是 1")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    say = log or (lambda text: None)
    history: list[dict] = []
    prompt = list(messages)

    for attempt in range(1, max_iters + 1):
        started = time.time()
        text = call_llm(prompt)
        code = strip_code_fence(text)
        path = out_dir / f"attempt_{attempt}.py"
        path.write_text(code, encoding="utf-8")
        report = evaluate(path)
        history.append(
            {
                "attempt": attempt,
                "path": str(path),
                "ok": bool(report.get("ok")),
                "stage": report.get("stage"),
                "outcome": report.get("outcome"),
                **{k: report[k] for k in ("report_file", "diagnosis_file") if k in report},
                "elapsed": round(time.time() - started, 2),
                "error": (str(report.get("error") or ""))[-1500:] or None,
            }
        )
        say(f"[{attempt}/{max_iters}] {'通过' if report.get('ok') else '未通过'}"
            f"（{STAGE_NAMES.get(report.get('stage'), report.get('stage'))}）")
        if report.get("ok"):
            return {
                "ok": True,
                "attempt": attempt,
                "path": str(path),
                "report": report,
                "history": history,
            }
        if report.get("outcome") in ("evaluation_error", "reference_unreliable"):
            say(f"停止生成：{report['outcome']}。")
            break
        if attempt == max_iters:
            break
        prompt = prompt + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": build_feedback(report, code)},
        ]

    return {
        "ok": False,
        "attempt": attempt,
        "path": str(path),
        "report": report,
        "history": history,
    }


def subprocess_evaluate(
    *,
    model_dir: str,
    arch: str | None,
    work_dir: Path = REPO_ROOT,
    timeout: float = 1200.0,
    exact: bool = True,
    diagnose_length: int | None = None,
) -> Callable[[Path], dict]:
    """返回一个评测函数：每个候选文件起一个子进程，读它写出的 JSON 报告。"""

    if diagnose_length is not None and diagnose_length < 1:
        raise ValueError("diagnose_length 必须为正")

    def attach_diagnosis(report, candidate):
        path = candidate.with_suffix(".diagnosis.json")
        cmd = [sys.executable, "-m", "nanovllm_selector.port.diagnose", "--model", str(model_dir),
               "--candidate", str(candidate), "--length", str(diagnose_length), "--report", str(path)]
        if arch:
            cmd += ["--arch", arch]
        try:
            path.unlink(missing_ok=True)
            proc = subprocess.run(cmd, cwd=str(work_dir), capture_output=True, text=True, timeout=timeout)
            if proc.returncode:
                tail = (proc.stderr or proc.stdout or "")[-1500:]
                raise ValueError(f"诊断子进程退出码 {proc.returncode}，{tail}")
            data = json.loads(path.read_text(encoding="utf-8"))
            if (not isinstance(data, dict) or data.get("purpose") != "prefill_diagnostic"
                    or data.get("length") != diagnose_length or not isinstance(data.get("logits"), dict)):
                raise ValueError("诊断报告缺少本次运行的长度或分数信息")
            for stats in (data["logits"], data.get("first_difference") or {}):
                if not isinstance(stats, dict):
                    raise ValueError("诊断边界数据无效")
                for field in ("max_abs_diff", "different_elements", "elements"):
                    value = stats.get(field)
                    if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
                        raise ValueError(f"诊断指标 {field} 无效")
            if report.get("candidate_sha256") and data.get("candidate_sha256") != report["candidate_sha256"]:
                raise ValueError("诊断与正式验收的候选摘要不同")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            data = {"purpose": "prefill_diagnostic", "length": diagnose_length, "error": str(exc)}
            try:
                path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            except OSError as save_error:
                report["diagnosis"] = {**data, "save_error": str(save_error)}
                return
        report.update(diagnosis=data, diagnosis_file=str(path))

    def evaluate(candidate: Path) -> dict:
        candidate = Path(candidate).resolve()
        report_path = Path(candidate).with_suffix(".report.json")
        if report_path.exists():
            report_path.unlink()
        cmd = [
            sys.executable, "-m", "nanovllm_selector.port.evaluate",
            "--model", str(model_dir),
            "--candidate", str(candidate),
            "--report", str(report_path),
        ]
        if arch:
            cmd += ["--arch", arch]
        cmd.append("--exact" if exact else "--no-exact")
        try:
            proc = subprocess.run(
                cmd, cwd=str(work_dir), capture_output=True, text=True, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "stage": "run", "error": f"评测超时（{timeout:.0f} 秒）"}
        if report_path.exists():
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                if not isinstance(report, dict) or not isinstance(report.get("ok"), bool):
                    raise ValueError("正式验收报告没有有效判定")
            except (ValueError, OSError) as exc:
                return {"ok": False, "stage": "report", "outcome": "evaluation_error",
                        "report_file": str(report_path), "error": str(exc)}
            report["report_file"] = str(report_path)
            if (diagnose_length is not None and exact and not report["ok"] and report.get("criterion") == "exact"
                    and report.get("stage") == "compare" and report.get("outcome", "candidate_failed") == "candidate_failed"):
                attach_diagnosis(report, candidate)
            return report
        tail = ((proc.stderr or "") + "\n" + (proc.stdout or ""))[-4000:]
        return {"ok": False, "stage": "run", "error": f"子进程退出码 {proc.returncode}\n{tail}"}

    return evaluate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="迭代式：生成模型文件并在引擎里验证")
    parser.add_argument("--model", required=True, help="HF 模型目录（必须有权重）")
    parser.add_argument("--explore", action="store_true", help="从宿主机运行主动探索工具和独立容器验收")
    parser.add_argument("--public-case", type=Path, help="探索会话的公开验收 JSON，含 text 与递增的 lengths；恢复时可省略")
    parser.add_argument("--resume", action="store_true", help="从同一输出目录继续主动探索，预算为累计上限")
    parser.add_argument("--from-candidate", type=Path, help="原样冻结此 Python 文件作为首个候选，先验收再按需修订")
    parser.add_argument("--graph", type=Path, help="参考图 JSON；主动探索时可省略")
    parser.add_argument("--spec", type=Path, default=REPO_ROOT / "contracts/nanovllm/spec.yaml", help="引擎规约")
    parser.add_argument("--kernels", type=Path, default=REPO_ROOT / "kernels/index.md", help="算子库索引")
    parser.add_argument("--template", type=Path, default=REPO_ROOT / "nano-vllm/nanovllm/models/qwen3.py", help="引擎模型模板")
    parser.add_argument("--out-dir", type=Path, required=True, help="每轮生成的文件放这里")
    parser.add_argument("--max-iters", type=int, help="最多验收几份候选，探索模式默认 6，图驱动模式默认 3")
    parser.add_argument("--max-turns", type=int, default=64, help="探索模式最多调用 agent 的轮数，默认 64")
    parser.add_argument("--worker-image", default="nanovllm-explore-worker:local", help="本机的隔离执行镜像")
    parser.add_argument("--hf-attention", choices=("eager", "sdpa"), help="本次探索与验收的 Transformers 注意力实现")
    parser.add_argument("--prefix-limitation", type=Path,
                        help="宿主预先确认的前缀能力限制 JSON，含 checkpoint_sha256、reason 和 evidence；默认要求实际命中")
    parser.add_argument("--device", default="0", help="探索模式使用的物理 GPU 编号")
    parser.add_argument("--diagnose-length", type=int, help="严格数值验收失败后，追加指定词元长度的单请求 prefill 诊断")
    parser.add_argument("--exact", action=argparse.BooleanOptionalAction, default=True,
                        help="默认要求各步整个词表逐项相等，--no-exact 使用原有容差")
    parser.add_argument("--arch", default=None, help="架构名，默认取图的 architectures[0]")
    parser.add_argument("--no-toolbox", action="store_true", help="prompt 里省略 toolbox 表")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--reasoning-effort", choices=("off", *REASONING_EFFORTS),
                        help="探索模式默认 max，思考与代码共用 65536 个输出 token。off 使用原请求配置")
    parser.add_argument("--timeout", type=float, default=180.0, help="单次 API 请求超时秒数")
    args = parser.parse_args(argv)
    if args.max_iters is None:
        args.max_iters = 6 if args.explore else 3
    if args.resume and not args.explore:
        parser.error("--resume 需要 --explore")
    if args.from_candidate is not None and not args.explore:
        parser.error("--from-candidate 需要 --explore")
    if args.public_case is not None and not args.explore:
        parser.error("--public-case 需要 --explore")
    if args.prefix_limitation is not None and not args.explore:
        parser.error("--prefix-limitation 需要 --explore")
    if args.diagnose_length is not None and args.diagnose_length < 1:
        parser.error("--diagnose-length 必须为正")
    if not args.explore and args.graph is None:
        parser.error("图驱动模式需要 --graph，主动探索请使用 --explore")
    if args.explore and (not args.exact or args.arch or args.no_toolbox or args.diagnose_length is not None):
        parser.error("探索模式按真实 checkpoint 选择类并做严格验收；定制图和旧单进程诊断参数用于图驱动模式")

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
    effort = args.reasoning_effort or ("max" if args.explore else None)
    if effort not in (None, "off"):
        chat_options.update(reasoning_effort=effort,
                            on_metadata=lambda data: print(json.dumps(data, ensure_ascii=False), flush=True))

    if args.explore:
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

    graph = load_graph(args.graph)
    arch = args.arch or (graph.get("model", {}).get("architectures") or [None])[0]
    messages = build_messages(
        args.graph, args.spec, args.kernels, args.template,
        include_toolbox=not args.no_toolbox, exact=args.exact,
    )
    call_llm = make_llm(**chat_options)
    evaluate = subprocess_evaluate(model_dir=args.model, arch=arch, exact=args.exact, diagnose_length=args.diagnose_length)

    result = run_loop(
        messages=messages,
        call_llm=call_llm,
        evaluate=evaluate,
        out_dir=args.out_dir,
        max_iters=args.max_iters,
        log=print,
    )
    trace = args.out_dir / "trace.json"
    trace.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果：{'成功' if result['ok'] else '失败'}；明细见 {trace}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
