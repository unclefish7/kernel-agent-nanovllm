"""宿主机上的工具调用循环。只有独立运行的数值验收能判定候选通过。"""

from __future__ import annotations

import ast
import fcntl
import hashlib
import json
import math
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..generate import PortError, ThinkingReply, strip_code_fence, validate_model_code
from .public_case import PublicCase
from .runtime import DockerRuntime, _numeric_trial_failure
from .tv_acceptance import CRITERION as TV_CRITERION


def _params(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required),
            "additionalProperties": False}


def _tool(name, description, parameters):
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": parameters,
    }}


STR = {"type": "string"}
INT = {"type": "integer", "minimum": 0}
IDS = {"type": "array", "items": INT}
SELECTOR = {"run_id": STR, "step": INT, "module": STR, "call": INT, "port": STR}
ITEM = _params(SELECTOR, SELECTOR)

TOOLS = [
    _tool("read_code", "查实际安装的原生模型或引擎。tree 发现模块和符号，source 取源码。"
          "ref 取 tree 返回的实例路径（如 model.layers.0）或完整点分符号名"
          "（如 nanovllm.layers.attention.Attention）。method 可选具体方法。"
          "取当前 checkpoint 配置请传 target='hf', view='config' 并省略 ref。weights 查真实权重目录。",
          _params({"target": {"enum": ["hf", "engine"], "type": "string"},
                   "ref": STR, "view": {"enum": ["tree", "source", "config", "weights"], "type": "string"},
                   "method": STR, "offset": INT, "limit": INT}, ["target"])),
    _tool("run_model", "运行当前 checkpoint 的原生模型，target 必填（hf 或 probe）。用 prompt_ids 直接传入词元，"
          "或用 public_prompt_length 取本次公开文本经本地分词后的前 N 个词元。两者只传一项，默认一次预填充。"
          "可用 prompt_chunks 指定各段的正整数长度，长度之和须等于提示词元数。每段一次前向，"
          "再逐个输入 decode_ids，各步沿用前一步返回的状态。提示分段与续写词元合计最多 65 步。"
          "watch 精确填写 hf 模块树中的路径，根模块是空字符串。"
          "省略 watch 会记录根模块。probe 只需返回自选张量时请传 watch=[]，可保留长输入。"
          "probe 模式可提交 Python，定义 probe(model, step, inputs, output) 返回字典中的张量，"
          "setup 和 probe 的 model 都是该原生模型。可选 setup(model) 在运行前安装观测。"
          "probe 返回的 NAME 位于 module='@probe'、call=0、"
          "port='output.NAME'。可把返回的张量地址直接用于 observe 和 compare。",
          _params({"target": {"type": "string", "enum": ["hf", "probe"]}, "prompt_ids": IDS,
                   "public_prompt_length": {"type": "integer", "minimum": 1},
                   "prompt_chunks": {"type": "array", "minItems": 1, "items": {"type": "integer", "minimum": 1}},
                   "decode_ids": IDS, "watch": {"type": "array", "items": STR}, "probe": STR},
                  ["target"])),
    _tool("observe", "按 run_id 查看真实运行记录。将 run_model 返回的某个 selector 原样传入，"
          "读取张量的形状、类型、原始 stride（沿各轴移动一步在存储中跨过的元素数）和数值窗口。"
          "新旧形状下若有末位差异，可核对实际算子参数和输入布局。view='selectors' 可分页找更多张量地址，"
          "view='aliases' 查询同一模块的其他注册名。"
          "step 从 0 开始，每个提示分段和每个续写词元各占一步。call 是该步从 0 开始的调用序号。", _params(
              {**SELECTOR, "view": {"type": "string", "enum": ["selectors", "aliases"]},
               "offset": INT, "limit": INT}, ["run_id"])),
    _tool("compare", "在本地比较两个已保存的完整张量。先从 observe 获取两边的完整地址。"
          "独立原生基准可取自单独的 target='hf' 运行。两个 @probe 结果的比较只核对探针返回的两项。"
          "检查形状、数据类型、有限性和数值，给出差异位置。",
          _params({"reference": ITEM, "actual": ITEM}, ["reference", "actual"])),
]
TOOL_NAMES = {item["function"]["name"] for item in TOOLS}


def initial_messages(model: Path, spec: Path, kernels: Path, template: Path,
                     graph: Path | None = None, *, public_case: PublicCase | None = None) -> list[dict]:
    config_bytes = (model / "config.json").read_bytes()
    config = json.loads(config_bytes)
    task = """在单卡 nano-vLLM 中实现此 checkpoint 对应的完整 Python 模型。请主动查实际原生
模型的源码、它调用的函数、参数名、激活值和状态，用短序列和至少两步 decode 查证数据依赖。
先从模块树找到相关边界，用短前向确认后端、形状和状态。从返回的 selectors 中选取相关张量，
原样传给 observe 查看实际数值。遇到源码中难以确认的计算，可以编写 probe 并用 compare 验证。
read_code 可以读取实例路径、类或所调用的完整函数名。检查由配置或运行时后端选择的实际实现。
同一轮可提交多个独立查询。确认关键计算后尽早提交候选，后续可根据首个实测分歧继续探查。
你可以自己实现新算子，使用原生 PyTorch 运算。模型及其特有计算在候选或引擎内执行，
可复用 Transformers 的通用配置、激活与位置编码初始化工具。实际引擎负责权重加载、
请求管理、计算 logits、分页缓存和生成。引擎将不同请求的词元拼在第一维，传入各层的
hidden_states 为 [T, hidden]。将原生模型的维度适配到这个入口，保持单卡各运算的
顺序、数值类型、后端与舍入位置。
不要从候选调用 Hugging Face 原模型或更改引擎的评测环境。先查观察依据，准备好后
直接回复完整 Python 文件。公开验收先检查必测覆盖、严重误差和参照缺口，再比较同路径的
完整词表概率分布。按报告的实际词元、分段和续写重放。基础必须支持从空历史整段和分段 prefill
及其后 16 步 decode。预算允许时先提高两种路径共同达标率，再提高两项平均达标率、降低基础最坏 TV。
跨请求复用单独认证，复现该项时还要核对前缀预计与实际命中。公开及独立基础验收均可在复用未认证时通过。
宿主保留最好版本，
仅对最终冻结的候选进行一次独立验收。"""
    parts = [task, "本地 checkpoint 配置\n" + json.dumps(config, ensure_ascii=False),
             "引擎规约\n" + spec.read_text(), "可参考的算子目录\n" + kernels.read_text(),
             "已注册模型的接口示例\n" + template.read_text(),
             "同路径 TV 验收与已有模型的数值实现经验\n" +
             (Path(__file__).resolve().parents[1] / "exact_reference.md").read_text()]
    if graph is not None:
        from ..prompt import _check_agent_graph, _render_graph, load_graph

        data = load_graph(graph)
        try:
            identity = data.get("model") or {}
            if identity.get("config_sha256") != hashlib.sha256(config_bytes).hexdigest():
                raise ValueError("参考图的配置摘要与当前 checkpoint 无法对应")
            if identity.get("weights_sha256"):
                with (model / "model.safetensors").open("rb") as stream:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != identity["weights_sha256"]:
                    raise ValueError("参考图的权重摘要与当前 checkpoint 不同")
            _check_agent_graph(data)
        except (OSError, ValueError, RuntimeError) as exc:
            parts.append(f"该图的验证状态有缺口，请用工具重新取证。验证报告摘要：{str(exc)[:1200]}")
        else:
            if identity.get("weights_loaded") is not True:
                provenance = "此次抽图使用配置初始化的权重。它提供结构信息；当前 checkpoint 的实际分支须用 run_model 取证。"
            elif identity.get("weights_sha256"):
                provenance = "抽图时已加载权重，并已核对本次 checkpoint 的 SHA256。"
            else:
                provenance = "抽图时已加载权重，图未记录可用于核对本次 checkpoint 的权重摘要。"
            parts.append("参考图摘要\n" + provenance + "\n" + _render_graph(data)[:24000])
    if public_case is not None:
        parts.append("另有冻结的公开诊断用例，用本地分词器对 text 分词，按 lengths 依次请求其前缀，再用最长前缀开始生成。"
                     "请依据原生源码和实际调用决定分支，用多组不同的新旧词元长度检验。可用 run_model 的 "
                     "prompt_chunks 实测带历史的原生前向。公开输入中的数值不能作为候选的硬编码条件。\n"
                     f"公开用例 SHA-256 {public_case.sha256}\n" + public_case.to_bytes().decode("utf-8"))
    return [{"role": "system", "content": "你负责把新模型主动移植到 nano-vLLM。工具结果是证据，最终由独立进程验收。"},
            {"role": "user", "content": "\n\n".join(parts)}]


def _publish(path, text, *, replace=False):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(text.encode("utf-8") if isinstance(text, str) else text)
            stream.flush()
            if replace:
                pending.replace(path)
            else:
                os.link(pending, path)
        finally:
            pending.unlink(missing_ok=True)


def _write(path, data, *, replace=False):
    _publish(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", replace=replace)


def _save_thinking_reply(out_dir, turn, reply):
    directory = out_dir / ".chat-replay"
    if directory.is_symlink():
        raise PortError("私有重放目录不能是符号链接")
    directory.mkdir(mode=0o700, exist_ok=True)
    ignore = directory / ".gitignore"
    if not ignore.exists():
        _publish(ignore, "*\n")
    _write(directory / f"turn_{turn}.json", {"message": reply, "service": reply.service,
                                            "reasoning_content": reply.reasoning_content})


def _load_thinking_reply(out_dir, turn):
    path = out_dir / ".chat-replay" / f"turn_{turn}.json"
    if path.parent.is_symlink() or path.is_symlink():
        raise PortError("私有重放记录不能是符号链接")
    if path.exists():
        try:
            record = json.loads(path.read_bytes())
            return ThinkingReply(record["message"], record["service"], record["reasoning_content"])
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise PortError(f"第 {turn} 轮的私有重放记录无效") from exc


def _candidate_text(response):
    return strip_code_fence(response.get("content") or "") + "\n"


def _candidate_errors(code):
    errors = validate_model_code(code, require_template=False)
    if errors:
        return errors
    for node in ast.walk(ast.parse(code)):
        modules = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
            if node.module == "transformers":
                modules += [alias.name for alias in node.names]
        if any((name.startswith("transformers.models.") and ".modeling_" in name)
               or name.startswith("AutoModel") or name.endswith("ForCausalLM") for name in modules):
            errors.append("模型主体需在候选文件或 nano-vLLM 中执行，请根据已查的原生实现写出对应的运算。")
            break
    return errors


def _tool_reply(event):
    content = json.dumps(event["result"], ensure_ascii=False, allow_nan=False)
    if len(content) > 30000:
        preview = {"truncated": True, "preview": content[:28500],
                   "hint": "请用 offset、limit 或更精确的 ref 查询后续部分。"}
        if isinstance(event["result"], dict) and isinstance(event["result"].get("run_id"), str):
            preview["run_id"] = event["result"]["run_id"][:256]
        content = json.dumps(preview, ensure_ascii=False)
        if len(content) > 30000:
            preview["preview"] = preview["preview"][:14000]
            content = json.dumps(preview, ensure_ascii=False)
    return {"role": "tool", "tool_call_id": event["id"], "content": content}


def _replay_tools(messages, events, assistant=None):
    calls = []
    for event in events:
        raw = event.get("raw_arguments", json.dumps(event["arguments"], ensure_ascii=False))
        calls.append({"id": event["id"], "type": "function", "function": {"name": event["tool"], "arguments": raw}})
    if assistant is None:
        assistant = {"role": "assistant", "content": events[0].get("assistant_content"), "tool_calls": calls}
    else:
        # 工具逐个落盘，中断后只有这个前缀具有真实回执。仍保留服务给这一轮的原始连续性数据。
        prefix = (assistant.get("tool_calls") or [])[:len(calls)]
        recorded = [{key: call.get(key) for key in ("id", "type", "function")} for call in prefix]
        if recorded != calls or (assistant.get("content") or None) != (events[0].get("assistant_content") or None):
            raise PortError("私有回复与已记录的工具调用不符")
        assistant["tool_calls"] = prefix
    messages.append(assistant)
    messages.extend(_tool_reply(event) for event in events)


def _timeline(out_dir, ledger, previous, *, seeded=False):
    """旧记录中每次完整候选占用工具轮之间的一个空轮；新记录还保存候选轮号。"""
    timeline = {}
    ledger.seek(0)
    while True:
        start = ledger.tell()
        line = ledger.readline()
        if not line:
            break
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if line.endswith(b"\n"):
                raise
            ledger.seek(start)
            ledger.truncate()  # 中断写入的最后半行没有完整的工具结果。
            break
        if not line.endswith(b"\n"):
            ledger.write(b"\n")
        timeline.setdefault(event["turn"], []).append(event)
    candidates = sorted(out_dir.glob("attempt_*.py"), key=lambda p: int(p.stem.split("_")[-1]))
    known = {item["path"]: item for item in previous.get("history", [])}
    if known.keys() - {p.name for p in candidates}:
        raise ValueError("已验收的候选文件缺失")
    if previous.get("pending"):
        known[previous["pending"]["path"]] = previous["pending"]
    turn = 0
    for index, path in enumerate(candidates, 1):
        if path.name != f"attempt_{index}.py":
            raise ValueError("恢复时发现缺失的候选文件")
        record = known.get(path.name, {})
        if record.get("sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"{path.name} 的摘要与已记录候选不同")
        if index == 1 and seeded:
            if record.get("turn", 0) != 0 or 0 in timeline:
                raise ValueError("初始候选与历史轮号冲突")
            turn = 0
        elif "turn" in record:
            next_turn = record["turn"]
            if next_turn <= turn or next_turn in timeline:
                raise ValueError("候选与工具记录的轮号冲突")
            turn = next_turn
        else:
            turn += 1
            while turn in timeline:
                turn += 1
        timeline[turn] = path
    for suffix in ("report", "holdout", "diagnosis", "public_errors"):
        for report in out_dir.glob(f"attempt_*.{suffix}.json"):
            if report.with_suffix("").with_suffix(".py") not in candidates:
                raise ValueError(f"{report.name} 缺少原始候选文件")
    return timeline


def _invalid_report(reason):
    return {"ok": False, "stage": "report", "outcome": "evaluation_error", "error": reason}


def _publish_accepted(directory, model_dir, original):
    model_type = ""
    if model_dir is not None:
        model_type = json.loads((Path(model_dir) / "config.json").read_bytes()).get("model_type")
    suffix = model_type.replace("-", "_") if isinstance(model_type, str) else ""
    name = f"model_{suffix}.py" if suffix.isidentifier() and len(suffix) <= 100 else "model.py"
    destination = directory / name
    try:
        _publish(destination, original)
    except FileExistsError:
        if destination.is_symlink() or not destination.is_file() or destination.read_bytes() != original:
            raise ValueError(f"{name} 已存在且无法与通过验收的候选对应")
    return name


def _diagnostic_length(report, *, fallback=128):
    """优先重现失败的预填充；只有生成失败时用其原始提示的长度。"""
    if report.get("stage") != "compare" or report.get("ok") is not False:
        return None
    prefills = report.get("comparisons") or []
    for row in prefills:
        length = row.get("length")
        if row.get("ok") is False and type(length) is int and length > 0:
            return length
    decode = report.get("decode") or {}
    rows = [*prefills, report.get("comparison") or {}, report.get("generation_prefill") or {},
            decode, *decode.get("items", [])]
    if any(row.get("ok") is False or row.get("exact") is False for row in rows):
        lengths = report.get("lengths") or [row.get("length") for row in prefills]
        return max((n for n in lengths if type(n) is int and n > 0), default=fallback)
    return None


def _decode_history(report):
    # 从头重放只能对应本次生成请求未命中共享前缀的执行形状。
    hits = report.get("cached_prefix_tokens") or []
    if (not hits or hits[-1] != 0 or (report.get("generation_prefill") or {}).get("ok") is not True
            or not all(row.get("ok") is True for row in report.get("comparisons", []))):
        return []
    ids = []
    for row in (report.get("decode") or {}).get("items", []):
        token = row.get("input_token")
        if row.get("step") != len(ids) + 1 or type(token) is not int or token < 0:
            break
        ids.append(token)
        if row.get("ok") is False:
            return ids
    return []


def _diagnose(candidate, digest, length, runtime, run_missing, decode_ids):
    path = candidate.with_suffix(".diagnosis.json")
    saved = path.exists()
    diagnose = getattr(runtime, "diagnose", None)
    if not saved and not (run_missing and callable(diagnose)):
        return None
    try:
        options = {"decode_ids": decode_ids} if decode_ids else {}
        data = json.loads(path.read_bytes()) if saved else diagnose(candidate, length, **options)
        if (not isinstance(data, dict) or data.get("candidate_sha256", digest) != digest
                or data.get("length", length) != length):
            raise ValueError("附加诊断与本次候选或提示长度不符")
        if data.get("purpose") == "decode_diagnostic" and (not decode_ids or data.get("decode_ids") != decode_ids):
            raise ValueError("附加诊断的 decode 词元历史不符")
        if not saved:
            _write(path, data)
    except Exception as exc:
        data = {"purpose": "decode_diagnostic" if decode_ids else "prefill_diagnostic",
                "decode_ids": decode_ids, "length": length, "candidate_sha256": digest,
                "error": f"{type(exc).__name__}: {exc}"[:2000]}
        if not saved and not path.exists():
            _write(path, data)
    fields = ("purpose", "length", "decode_ids", "compared", "unpaired", "first_difference",
              "first_numeric_difference", "logits", "error")
    focused = {key: data[key] for key in fields if key in data}
    if focused.get("first_numeric_difference") == focused.get("first_difference"):
        focused.pop("first_numeric_difference", None)
    if len(json.dumps(focused, ensure_ascii=False)) > 6000:
        # 完整实参元数据已存入诊断文件。保留两侧实际比较的形状、路径和差值。
        for key in ("first_difference", "first_numeric_difference"):
            if isinstance(focused.get(key), dict):
                focused[key] = {k: v for k, v in focused[key].items() if k not in ("hf", "engine")}
    return focused


def _public_errors(candidate, digest, checkpoint, runtime, run_missing, log):
    path = candidate.with_suffix(".public_errors.json")
    identity = {"scope": "public", "candidate_sha256": digest}
    if checkpoint:
        identity["checkpoint_sha256"] = checkpoint
    measure = getattr(runtime, "public_errors", None)
    saved = path.exists()
    if not saved and not (run_missing and callable(measure)):
        return None
    try:
        if saved:
            data = json.loads(path.read_bytes())
        else:
            log(f"  测量 {candidate.name} 的公开逐步误差")
            data = measure(candidate)
        if not isinstance(data, dict) or any(data.get(k) != v for k, v in identity.items()):
            raise ValueError("误差表缺少公开标识，或与正式报告的候选、checkpoint 摘要不符")
        json.dumps(data, allow_nan=False)
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        data = {**identity, "complete": False, "error": f"{type(exc).__name__}: {exc}"[:2000]}
    if not saved:
        _write(path, data)
    return data


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _json_sha256(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _tv_report_cases(table, protocol, directory, scope):
    """核实正式输入清单和反馈样本的来源。中途失败可能只有部分行，还没有清单。"""
    name = f"{scope}.inputs.{_json_sha256(protocol)[:16]}.json"
    manifest = directory / name
    declared = table["input_manifest"]
    if declared not in (None, name) or manifest.is_symlink():
        raise ValueError("TV 输入清单与场景或协议不符")
    rows = table["rows"]
    manifest_sha = table["input_manifest_sha256"]
    if (not isinstance(rows, list) or len(rows) > protocol["samples"]
            or not isinstance(manifest_sha, str) or not re.fullmatch("[0-9a-f]{64}", manifest_sha)):
        raise ValueError("TV 样本覆盖或冻结输入摘要不符")
    cases = None
    if declared is not None or manifest.exists():
        complete = json.loads(manifest.read_bytes())
        if (not isinstance(complete, list) or len(complete) != protocol["samples"]
                or (declared is not None and len(rows) != len(complete))):
            raise ValueError("TV 输入清单的样本数不符")
        cases = complete[:len(rows)]
    if (cases is not None or not rows) and _json_sha256(cases or []) != manifest_sha:
        raise ValueError("TV 报告与实际输入清单摘要不符")
    for i, row in enumerate(rows):
        if (not isinstance(row, dict) or type(row.get("id")) is not int or row["id"] != i
                or not re.fullmatch("[0-9a-f]{64}", row["case_sha256"])):
            raise ValueError("TV 报告缺少可定位的样本行")
        if cases is not None:
            case = cases[i]
            if (not isinstance(case, dict) or case.get("scope") != scope or case.get("id") != i
                    or _json_sha256(case) != row["case_sha256"]):
                raise ValueError("TV 样本行与冻结输入不符")
    for key in ("replay", "severe_replay", "hard_replay", "reference_replay"):
        replay = table.get(key)
        if replay is not None:
            i = replay.get("id") if isinstance(replay, dict) else None
            if (type(i) is not int or not 0 <= i < len(rows) or replay.get("scope") != scope
                    or _json_sha256(replay) != rows[i]["case_sha256"]):
                raise ValueError("TV 复现样本与本场景的行摘要不符")
    return cases


def _verify_passing_rows(table, protocol, cases, scope):
    """从已冻结的实际输入和逐步 TV 重算通过条件，公开和独立使用同一评分器。"""
    from .measurement import check_ends
    from .tv_acceptance import Acceptance

    if table["input_manifest"] is None:
        raise ValueError("通过的 TV 测量缺少冻结输入清单")
    scoring = Acceptance(scope, test_prefix=protocol["prefix_limitation"] is None)
    for i, (case, row) in enumerate(zip(cases, table["rows"], strict=True)):
        if len(case["forced_ids"]) != protocol["decode_steps"]:
            raise ValueError(f"TV 样本 {i} 的续写位置数不符")
        check_ends(case["chunk_ends"], len(case["input_ids"]))
        actual = scoring.record(case)
        if "prefix" in scoring.paths:
            if actual["prefix_expected"] != protocol["prefix_block_size"]:
                raise ValueError(f"TV 样本 {i} 的前缀长度与协议不符")
            hit = row["prefix_hit"]
            if hit is not None and type(hit) is not int:
                raise ValueError(f"TV 样本 {i} 的前缀命中无效")
            actual["prefix_hit"] = hit
        for path, issues in row["issues"].items():
            if path not in scoring.paths or not isinstance(issues, list):
                raise ValueError("TV 样本异常记录的路径不符")
            for issue in issues:
                if issue["origin"] not in ("candidate", "reference", "evaluation") or not isinstance(issue["error"], str):
                    raise ValueError("TV 样本异常记录无效")
                scoring.issue(actual, path, issue["origin"], issue["error"])
        for path in scoring.paths:
            if row["tv"][path] is not None:
                scoring.scores(actual, path, row["tv"][path])
    checked = scoring.finish()
    if not checked["ok"] or any(k not in table or _canonical(table[k]) != _canonical(v)
                                for k, v in checked.items()):
        raise ValueError("逐步 TV、前缀命中、输入绑定或重算的汇总结果与通过报告不符")


def _check_tv_report(report, protocol, digest, holdout, directory):
    if (report.get("criterion") != TV_CRITERION
            or _canonical(report.get("acceptance_protocol")) != _canonical(protocol)):
        raise ValueError("报告的验收协议与本次冻结的政策不同")
    if report.get("candidate_sha256") != digest or report.get("holdout") is not holdout:
        raise ValueError("报告缺少正确的候选摘要或验收场景")
    stage, outcome, passed = report.get("stage"), report.get("outcome"), report.get("ok")
    outcomes = ("passed", "candidate_failed", "reference_unreliable", "evaluation_error")
    if type(passed) is not bool or outcome not in outcomes or passed != (outcome == "passed"):
        raise ValueError("正式 TV 报告的 ok 与 outcome 不符")
    if ("checkpoint_sha256" in report or stage in ("trial", "reference", "compare")) and (
            report.get("checkpoint_sha256") != protocol["checkpoint_sha256"]):
        raise ValueError("报告的 checkpoint 摘要与冻结协议不符")
    if "worker_image" in report:
        image = report["worker_image"]
        if (not isinstance(image, dict) or image.get("id") != protocol["worker_image_id"]
                or ("worker_image" in protocol and image.get("name") != protocol["worker_image"])):
            raise ValueError("报告的 worker 镜像与冻结协议不符")

    exact = report.get("exact_diagnostic")
    if stage not in ("class", "report"):
        if (not isinstance(exact, dict) or type(exact.get("ok")) is not bool
                or exact.get("criterion", "exact") not in (None, "exact")):
            raise ValueError("缺少有效的历史 exact 诊断来源")
    table = report.get("tv_report")
    if table is None:
        early = {"class": ("candidate_failed",), "report": ("evaluation_error",),
                 "input": ("evaluation_error",), "runtime": ("evaluation_error",),
                 "engine": ("candidate_failed", "evaluation_error"), "trial": ("candidate_failed", "evaluation_error"),
                 "reference": ("evaluation_error",)}
        if (outcome not in early.get(stage, ()) or (stage == "class" and holdout)
                or report.get("quality_rank") is not None):
            raise ValueError("当前阶段和结论不能来自无 TV 测量的早期失败")
        if stage in ("class", "report"):
            if exact is not None:
                raise ValueError("宿主校验报告含有其他阶段的诊断")
        elif stage != "runtime" and (exact.get("stage") != stage or exact["ok"]):
            raise ValueError("早期失败与实际 exact 阶段不符")
        return

    diagnostic = not holdout and _numeric_trial_failure(report)
    if diagnostic:
        if (exact.get("stage") != "trial" or exact["ok"] or not report.get("error")
                or exact.get("error") != report["error"]):
            raise ValueError("公开 trial 硬失败缺少对应的交接诊断")
    elif (stage != "compare" or exact.get("stage") not in ("compare", "reference")
          or (exact["stage"] == "reference" and exact["ok"])):
        raise ValueError("当前阶段不能产生此 TV 误差表")
    scope = "holdout" if holdout else "public"
    if not isinstance(table, dict) or table.get("scope") != scope:
        raise ValueError("TV 误差表缺失或验收范围不符")
    measured = table.get("outcome")
    if (measured not in outcomes or (diagnostic and measured == "evaluation_error")
            or table.get("ok") is not (measured == "passed")
            or (not diagnostic and measured != outcome)):
        raise ValueError("TV 误差表的测量结论与正式阶段不符")
    expected = {"candidate_sha256": digest, "protocol_sha256": _json_sha256(protocol),
                "corpus_sha256": protocol[scope], "total": protocol["samples"],
                **{k: protocol[k] for k in ("checkpoint_sha256", "worker_image_id", "threshold",
                                            "severe_threshold", "decode_steps", "prefix_limitation")}}
    if any(k not in table or _canonical(table[k]) != _canonical(v) for k, v in expected.items()):
        raise ValueError("TV 误差表与冻结的候选、协议、checkpoint、镜像或语料不符")
    rank = table.get("quality_rank")
    if (not isinstance(rank, list) or len(rank) != 3
            or any(type(x) not in (float, int) or not math.isfinite(x) for x in rank)
            or not 0 <= rank[0] <= rank[1] <= 1 or not -(1 + 1e-14) <= rank[2] <= 0):
        raise ValueError("TV 误差表缺少有效的 quality_rank")
    if not diagnostic or report.get("quality_rank") is not None:
        outer_rank = report.get("quality_rank")
        if (not isinstance(outer_rank, list) or any(type(x) not in (float, int) for x in outer_rank)
                or outer_rank != rank):
            raise ValueError("正式报告与 TV 误差表的 quality_rank 不符")
    cases = _tv_report_cases(table, protocol, directory, scope)
    if table["ok"]:
        _verify_passing_rows(table, protocol, cases, scope)


def _candidate_report(candidate, original, digest, runtime, log, *, protocol, holdout=False, code=None,
                      replay_only=False):
    path = candidate.with_suffix(".holdout.json" if holdout else ".report.json")
    case = None if holdout else getattr(runtime, "public_case", None)
    case_identity = {"public_case_sha256": case.sha256} if case is not None else {}
    identity = ({"criterion": TV_CRITERION, "acceptance_protocol": protocol, "candidate_sha256": digest,
                 "holdout": holdout} if protocol is not None else {})
    saved = path.exists()
    try:
        if candidate.read_bytes() != original:
            raise ValueError(f"{candidate.name} 已发生变化")
        if saved:
            report = json.loads(path.read_bytes())
        else:
            if replay_only:
                raise ValueError("冻结候选的验收报告缺失，无法恢复")
            errors = [] if holdout else _candidate_errors(code)
            log(f"  验收候选 {candidate.name}" + ("（独立输入）" if holdout else ""))
            if errors:
                report = {**identity, **case_identity, "ok": False, "stage": "class",
                          "outcome": "candidate_failed", "error": "\n".join(errors)}
            else:
                report = runtime.evaluate(candidate, holdout=holdout)
        if not isinstance(report, dict):
            raise ValueError("验收结果必须是 JSON 对象")
        if (candidate.read_bytes() != original or report.get("candidate_sha256", digest) != digest
                or (saved and protocol is not None and "candidate_sha256" not in report)):
            raise ValueError(f"{path.name} 的候选摘要与 {candidate.name} 不符")
        if report.get("public_case_sha256") != case_identity.get("public_case_sha256"):
            raise ValueError("报告与会话冻结的公开用例不符")
        if "holdout" in report and report["holdout"] is not holdout:
            raise ValueError("报告的验收类型与本轮不符")
        if protocol is not None:
            _check_tv_report(report, protocol, digest, holdout, candidate.parent)
            if report["stage"] == "class":
                class_errors = _candidate_errors(code) if saved else errors
                if not class_errors or report.get("error") != "\n".join(class_errors):
                    raise ValueError("宿主静态校验与冻结候选的 class 失败报告不符")
        elif report.get("criterion") == TV_CRITERION or "acceptance_protocol" in report:
            raise ValueError("旧会话不能使用 TV 验收协议")
        if case is not None and (report.get("ok") is True or report.get("stage") == "compare"
                                 or (protocol is not None and report.get("stage") in ("trial", "reference"))):
            case.check_reference(report)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        report = _invalid_report(f"{path.name}：{exc}")
    if not saved and not replay_only:
        _write(path, {**identity, **case_identity, **report})
    return report


def _record_public_tv(summary, report, messages, diagnosis):
    record = summary["history"][-1]
    details = {k: report[k] for k in ("outcome", "quality_rank", "error", "invalid_scores") if k in report}
    table = report.get("tv_report")
    if table is not None:
        details.update({k: table[k] for k in ("summary", "first_exceedance", "first_severe", "first_hard_error",
                                              "first_reference_error", "prefix_limitation", "prefix_certification") if k in table})
    record.update(details)
    summary.update(outcome=report["outcome"])
    if "error" in report:
        summary["error"] = report["error"]
    else:
        summary.pop("error", None)
    if report["outcome"] in ("reference_unreliable", "evaluation_error"):
        return True
    if record["ok"] and record["quality_rank"] == [1, 1, 0]:
        return True
    feedback = ("公开验收结果。先查必测覆盖、硬错误与参照缺口，按最早异常的输入、分段和预计/实际命中复现。"
                "公开基础通过的候选会保留。可提高基础共同达标率、两条基础路径的平均达标率，再降低基础最坏 TV。跨请求复用单独认证。\n"
                + _canonical({"stage": record["stage"], **details}))
    if diagnosis is not None:
        feedback += ("\n附加层诊断重放历史公开 exact 请求的单请求路径。按下面 TV 样本的实际分段、命中与"
                     "续词另行复现 TV 偏差。\n" + _canonical(diagnosis))
    if table is not None:
        feedback += "\n" + _canonical(table)
    messages.append({"role": "user", "content": feedback})
    return False


def _judge_candidate(candidate, turn, runtime, summary, messages, log, *, diagnose_missing=True, assistant=None,
                     replay_only=False):
    import io
    import tokenize

    original = candidate.read_bytes()
    public_case = getattr(runtime, "public_case", None)
    digest = hashlib.sha256(original).hexdigest()
    code = original.decode(tokenize.detect_encoding(io.BytesIO(original).readline)[0])
    if assistant is not None and (assistant.get("tool_calls") or _candidate_text(assistant).encode() != original):
        raise PortError(f"第 {turn} 轮的助手回复与冻结候选 {candidate.name} 不符")
    messages.append(assistant if assistant is not None else {"role": "assistant", "content": code})

    protocol = summary.get("acceptance_protocol")
    report = _candidate_report(candidate, original, digest, runtime, log, protocol=protocol, code=code,
                               replay_only=replay_only)
    passed = report.get("ok") is True
    summary["history"].append({"path": candidate.name, "turn": turn, "sha256": digest,
                               "stage": report.get("stage"), "ok": passed})
    summary.update(path=candidate.name, stage=report.get("stage"), candidate_sha256=digest)
    if protocol is not None:
        diagnosis = None
        exact = report.get("exact_diagnostic") or {}
        if (public_case is None and report.get("outcome") == "candidate_failed"
                and exact.get("ok") is False and exact.get("stage") == "compare"):
            exact_report = {**report, **exact}
            length = _diagnostic_length(exact_report, fallback=None)
            if length is not None:
                diagnosis = _diagnose(candidate, digest, length, runtime, diagnose_missing and not replay_only,
                                      _decode_history(exact_report))
                if diagnosis is not None:
                    if candidate.read_bytes() != original:
                        summary.update(_invalid_report("公开 exact 层诊断期间候选文件发生变化"))
                        return True
                    summary["history"][-1]["diagnosis_file"] = candidate.with_suffix(".diagnosis.json").name
        return _record_public_tv(summary, report, messages, diagnosis)
    table = None
    if report.get("stage") in ("compare", "trial") and report.get("outcome") not in ("evaluation_error", "reference_unreliable"):
        table = _public_errors(candidate, digest, report.get("checkpoint_sha256"), runtime, diagnose_missing, log)
        if table is not None:
            if candidate.read_bytes() != original:
                summary.update(_invalid_report("公开误差测量期间候选文件发生变化"))
                return True
            summary["history"][-1]["public_errors_file"] = candidate.with_suffix(".public_errors.json").name
    if passed:
        holdout = _candidate_report(candidate, original, digest, runtime, log, protocol=None, holdout=True)
        summary.update(ok=holdout.get("ok") is True, stage="holdout")
        if holdout.get("outcome") == "evaluation_error":
            summary.update(outcome="evaluation_error", error=holdout.get("error"))
        if summary["ok"]:
            try:
                summary["accepted_model"] = _publish_accepted(candidate.parent, getattr(runtime, "model_dir", None), original)
            except (OSError, ValueError) as exc:
                summary.update(_invalid_report(str(exc)))
        return True
    if report.get("outcome") in ("reference_unreliable", "evaluation_error"):
        summary.update(outcome=report["outcome"], error=report.get("error"))
        return True
    if candidate.with_suffix(".holdout.json").exists():
        raise ValueError("公开验收未通过的候选已有独立验收记录")
    guidance = {
        "class": "候选在装入引擎前失败。按解析错误或入口类要求提交可导入的完整 Python 文件。",
        "engine": "先按异常和候选代码行复核触发异常的输入、权重或引擎接口，再提交修订。",
        "trial": ("引擎产物未通过交接校验。如果 logits 非有限，查看公开表中最早无有效距离的位置和仍有效的步骤，"
                  "用同一段词元和历史对照原生前向。若全部有限但采样不匹配，核对采样前返回的原始 logits。"),
        "compare": (
            "引擎已运行。围绕最早失败的公开位置设计一次能区分原因的对照。"
            "先核对层诊断是否重现了正式请求的差异，包括前缀命中、输入分段和历史状态；"
            "若单请求重放的最终分数相同，先复现原请求的执行条件。"
            "若已定位到模块，确认前向中实际调用的函数。存在后端分派时，让 probe 返回所选实现的可解码标识"
            "（例如把函数全名的 UTF-8 字节存为 uint8 张量），并用 observe 读取。"
            "检查所有影响输出的输入，包括辅助张量、权重和历史；层诊断通常只比对主输入。"
            "用同一组输入，只改变一个因素，如运算顺序、舍入位置或缓存布局，比较完整输出。"
            "已有证据覆盖的步骤直接复用。按结果作最小修订并保留已通过的路径。"
        ),
    }
    feedback = guidance.get(report.get("stage"), "候选公开验收失败。")
    failed_step = next((row for row in (report.get("decode") or {}).get("items", [])
                        if row.get("ok") is False), None)
    if failed_step and type(failed_step.get("step")) is int:
        feedback += (f" 首个失败的 decode 第 {failed_step['step']} 步，输入 token 为 {failed_step.get('input_token')}。"
                     "用公开报告中截至该步的 input_token 序列核对历史状态的写入、读取与本步运算。")
    feedback += "\n" + json.dumps(report, ensure_ascii=False)[:18000]
    length = _diagnostic_length(report) if public_case is None else None
    if length is not None:
        history = _decode_history(report)
        diagnosis = _diagnose(candidate, digest, length, runtime, diagnose_missing, history)
        if diagnosis is not None:
            if candidate.read_bytes() != original:
                summary.update(_invalid_report("诊断期间候选文件发生变化"))
                return True
            summary["history"][-1]["diagnosis_file"] = candidate.with_suffix(".diagnosis.json").name
            if diagnosis.get("error"):
                scope = "附加诊断未能完成。"
            elif diagnosis.get("purpose") == "decode_diagnostic":
                scope = f"附加诊断对照了 decode 第 {len(history)} 步的可配对模块边界，logits 给出该次重放的最终差值。"
            else:
                scope = "附加诊断只观测了 prefill 的可配对模块边界。decode 的层内计算和跨步状态仍需单独查证。"
            feedback += "\n" + scope + "\n" + json.dumps(diagnosis, ensure_ascii=False)
            if diagnosis.get("first_difference"):
                feedback += ("\nfirst_difference 是按候选执行顺序遇到的首项分歧。形状或 dtype 不同时，"
                             "先核对两侧选取的张量各表示什么。first_numeric_difference 给出形状可对齐、"
                             "dtype 相同的首个数值差异或非有限值边界。两项重合时只列 first_difference。"
                             "可从 previous_match 到数值分歧边界核对实参和运算。")
    if table is not None:
        feedback += ("\n公开逐步误差表。先看首次超限的路径和步骤，按样本的 token、分段和续词重放。"
                     "若所有距离都达标而上面的 exact 仍失败，按 exact 报告定位。\n"
                     + json.dumps(table, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    messages.append({"role": "user", "content": feedback})
    return False


def _finish_tv(out_dir, summary, runtime, log, frozen):
    eligible = [item for item in summary["history"] if item["ok"]]
    if not eligible:
        if frozen is not None:
            summary.update(_invalid_report("冻结的独立候选缺少公开通过报告"))
        return
    best = max(eligible, key=lambda item: item["quality_rank"])
    protocol = summary["acceptance_protocol"]
    selection = {"path": best["path"], "sha256": best["sha256"], "quality_rank": best["quality_rank"],
                 "public_attempts": len(summary["history"]),
                 "protocol_sha256": _json_sha256(protocol)}
    candidate = out_dir / best["path"]
    original = candidate.read_bytes()
    if hashlib.sha256(original).hexdigest() != best["sha256"]:
        summary.update(_invalid_report("公开验收后冻结候选文件发生变化"))
        return
    if frozen is None:
        # 先独占写入凭据。若进程在运行独立集后中断，恢复时也不能再发起第二次调用。
        _write(out_dir / "holdout_selection.json", selection)
    elif frozen != selection or not candidate.with_suffix(".holdout.json").exists():
        summary.update(_invalid_report("独立验收已启动，冻结记录不符或独立报告缺失"))
        return
    report = _candidate_report(candidate, original, best["sha256"], runtime, log, protocol=protocol, holdout=True,
                               replay_only=frozen is not None)
    summary.update(path=candidate.name, candidate_sha256=best["sha256"], quality_rank=best["quality_rank"],
                   frozen=selection, ok=report["ok"], stage="holdout", outcome=report["outcome"])
    if report.get("tv_report"):
        summary["holdout_prefix_certification"] = report["tv_report"].get("prefix_certification")
    summary.pop("error", None)
    if report.get("error"):
        summary["error"] = report["error"]
    if summary["ok"]:
        try:
            summary["accepted_model"] = _publish_accepted(out_dir, getattr(runtime, "model_dir", None), original)
        except (OSError, ValueError) as exc:
            summary.update(_invalid_report(str(exc)))


def run_session(*, messages, chat, runtime, out_dir: Path, max_attempts: int, max_turns: int,
                resume=False, from_candidate: Path | None = None, log=lambda *_: None) -> dict:
    """从公开工具结果与候选原文恢复对话。轮数、候选次数均为整个会话的累计上限。"""
    if min(max_attempts, max_turns) < 1:
        raise ValueError("调用轮数和候选次数必须为正数")
    prompt = out_dir / "prompt.json"
    protocol_file = out_dir / "acceptance_protocol.json"
    protocol = getattr(runtime, "acceptance_protocol", None)
    if protocol is None and isinstance(runtime, DockerRuntime):
        raise ValueError("DockerRuntime 缺少正式 TV 验收协议")
    if protocol is not None:
        if not isinstance(protocol, dict) or protocol.get("criterion") != TV_CRITERION:
            raise ValueError("运行时的验收协议缺少受支持的 TV 判据")
        protocol = json.loads(_canonical(protocol))
    case_file = out_dir / "public_case.json"
    public_case = getattr(runtime, "public_case", None)
    seed = out_dir / "seed.py"
    supplied = Path(from_candidate).read_bytes() if from_candidate is not None else None
    if not resume:
        if protocol is None and supplied is not None and max_attempts < 2:
            raise ValueError("种子占用首个候选，--max-iters 至少为 2，以便失败后修订")
        if (out_dir / ".chat-replay").exists():
            raise FileExistsError("新会话的输出目录已有私有重放记录")
        if os.path.lexists(case_file):
            raise FileExistsError("新会话的输出目录已有冻结公开用例")
        if (os.path.lexists(protocol_file) or os.path.lexists(out_dir / "holdout_selection.json")
                or any(out_dir.glob("attempt_*"))):
            raise FileExistsError("新会话的输出目录已有验收记录")
        out_dir.mkdir(parents=True, exist_ok=True)
        if supplied is not None:
            if any((out_dir / name).exists() for name in ("prompt.json", "tools.jsonl", "trace.json", "seed.py")):
                raise FileExistsError("新种子会话的输出目录已有会话文件")
            _publish(seed, supplied)
        elif seed.exists():
            raise FileExistsError("输出目录已有种子文件")
        _write(prompt, messages)
    trace = out_dir / "trace.json"
    with prompt.open(encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            saved = json.loads(protocol_file.read_bytes()) if protocol_file.exists() else None
            if _canonical(saved) != _canonical(protocol):
                raise ValueError("本次验收协议与已有会话的版本、阈值或必测能力不一致")
        elif protocol is not None:
            _write(protocol_file, protocol)
        if json.load(lock) != messages:
            raise ValueError("本次初始提示与已有 prompt.json 不同")
        if os.path.lexists(case_file):
            if PublicCase.read(case_file) != public_case:
                raise ValueError("本次公开用例与会话冻结的输入不同")
        elif public_case is not None:
            if resume and (out_dir / "tools.jsonl").exists():
                raise ValueError("已有会话缺少冻结的公开用例")
            _publish(case_file, public_case.to_bytes())
            case_file.chmod(0o400)
        if seed.exists():
            frozen = seed.read_bytes()
            if supplied is not None and supplied != frozen:
                raise ValueError("本次初始候选与会话冻结的种子不同")
            first = out_dir / "attempt_1.py"
            if not first.exists():
                _publish(first, frozen)
            elif first.read_bytes() != frozen:
                return _invalid_report("首个候选与已冻结种子不同")
        elif supplied is not None:
            raise ValueError("已有会话未使用初始候选，无法追加种子")
        previous = json.loads(trace.read_bytes()) if resume and trace.exists() else {}
        with (out_dir / "tools.jsonl").open("a+b" if resume else "x+b", buffering=0) as ledger:
            try:
                timeline = _timeline(out_dir, ledger, previous, seeded=seed.exists()) if resume or seed.exists() else {}
            except ValueError as exc:
                return {**previous, **_invalid_report(str(exc))}
            try:
                return _continue(list(messages), chat, runtime, out_dir, max_attempts, max_turns, log,
                                 ledger, timeline, previous, protocol)
            except PortError as exc:
                return {**previous, **_invalid_report(str(exc))}


def _continue(messages, chat, runtime, out_dir, max_attempts, max_turns, log, ledger, timeline, previous, protocol):
    trace = out_dir / "trace.json"
    turns = max(previous.get("turns", 0), max(timeline, default=0))
    attempts = sum(isinstance(item, Path) for item in timeline.values())
    if turns > max_turns or attempts > max_attempts:
        return {**previous, "ok": False, "stage": "budget", "turns": turns,
                "error": f"总预算低于已有记录（{turns} 轮，{attempts} 个候选）"}
    summary = {"ok": False, "history": [], "tool_calls": 0, "turns": turns}
    frozen = None
    if protocol is not None:
        summary.update(criterion=TV_CRITERION, acceptance_protocol=protocol)
        public_policy = {k: protocol[k] for k in ("criterion", "threshold", "severe_threshold", "samples",
                         "decode_steps", "prefix_block_size", "prefix_limitation", "capabilities", "hf_attention")
                         if k in protocol}
        messages.append({"role": "user", "content": "本次冻结的 TV 验收政策\n" + _canonical(public_policy)})
        selection_path = out_dir / "holdout_selection.json"
        holdouts = list(out_dir.glob("attempt_*.holdout.json"))
        if selection_path.exists():
            try:
                frozen = json.loads(selection_path.read_bytes())
            except (OSError, ValueError) as exc:
                return {**summary, **_invalid_report(f"无法读取独立验收冻结记录：{exc}")}
            candidates = [item for item in timeline.values() if isinstance(item, Path)]
            if (not isinstance(frozen, dict) or frozen.get("public_attempts") != len(candidates)
                    or any(not item.with_suffix(".report.json").exists() for item in candidates)
                    or any(path.with_suffix("").with_suffix(".py").name != frozen.get("path") for path in holdouts)):
                return {**summary, **_invalid_report("独立验收与已冻结的公开记录不符")}
        elif holdouts or previous.get("frozen"):
            return {**summary, **_invalid_report("已有独立验收，缺少冻结候选记录")}
    terminal = False
    last_candidate = max((turn for turn, item in timeline.items() if isinstance(item, Path)), default=None)
    for turn, item in sorted(timeline.items()):
        assistant = _load_thinking_reply(out_dir, turn)
        if isinstance(item, list):
            _replay_tools(messages, item, assistant)
            summary["tool_calls"] += len(item)
            continue
        terminal = _judge_candidate(item, turn, runtime, summary, messages, log,
                                    diagnose_missing=turn == last_candidate, assistant=assistant,
                                    replay_only=frozen is not None)
        if terminal:
            break
    if frozen is None and not terminal and len(summary["history"]) < max_attempts:
        pending = previous.get("pending", {}).get("path")
        pending_done = any(item["path"] == pending for item in summary["history"])
        force_next = previous.get("stage") == "turn_limit" or (previous.get("synthesis_due") and not pending_done)
        for turn in range(turns + 1, max_turns + 1):
            # 从上个候选开始分配本阶段的预算，连续查工具不会推迟本次截止轮。
            remaining_attempts = max_attempts - len(summary["history"])
            start = summary["history"][-1]["turn"] if summary["history"] else 0
            span = (max_turns - start + remaining_attempts - 1) // remaining_attempts
            deadline = min(max_turns, max(2, start + span))
            code_only = force_next or turn >= deadline or turn == max_turns
            force_next = False
            summary.update(turns=turn, stage="chat", synthesis_due=bool(code_only))
            summary.pop("error", None)
            _write(trace, summary, replace=True)
            instruction = (f"第 {turn}/{max_turns} 轮。当前是第 {len(summary['history']) + 1}/{max_attempts} 份候选，"
                           f"最迟第 {deadline} 轮提交完整 Python 文件。")
            if code_only:
                instruction += "本轮工具已关闭，唯一有效的回复是含配置声明入口类的完整 Python 源码。"
            elif protocol is not None and summary["history"]:
                instruction += "先看公开 TV、硬错误与覆盖，按保留候选的质量继续改进。"
            elif summary["history"]:
                instruction += "先读上一份公开引擎报告。只查能区分当前故障原因的证据，随后提交完整修订。"
            else:
                instruction += "先实现能装入引擎并走通前向的完整版本，查清主要计算与状态后即可提前提交。"
            if not code_only:
                instruction += ("把已知地址且彼此独立的查询放进同一条回复的多个 tool_calls，例如同时读取不同模块的源码、"
                                "权重目录和引擎接口。需要上一步返回的模块名或 run_id 时，等拿到结果再查。"
                                "取证必须使用 API 的 tool_calls 字段；提交时一次给出完整 Python 源码。")
            instruction += "源码会直接保存为 .py。正文禁止解释文字、Markdown 围栏和模拟工具调用的标签。发送前检查全文可被 Python 解析。"
            request = [*messages, {"role": "user", "content": instruction}]
            log(f"请求 agent，第 {turn}/{max_turns} 轮")
            try:
                response = chat(request, [] if code_only else TOOLS)
            except (OSError, PortError) as exc:
                summary.update(stage="api", error=str(exc))
                break
            calls = response.get("tool_calls") or []
            assistant = response if isinstance(response, ThinkingReply) else None
            if assistant is not None and not (code_only and calls):
                _save_thinking_reply(out_dir, turn, assistant)
            if calls:
                if code_only:
                    summary.update(stage="synthesis", error="本轮要求完整候选，模型仍请求了工具")
                    force_next = True
                    continue
                messages.append(response)
                for call in calls:
                    fn = call["function"]
                    name = fn["name"]
                    raw = fn.get("arguments")
                    args = None
                    try:
                        if name not in TOOL_NAMES:
                            raise ValueError(f"没有工具 {name}")
                        args = json.loads(raw)
                        if not isinstance(args, dict):
                            raise ValueError("参数必须是 JSON 对象")
                        log(f"  调用 {name}")
                        result = runtime.call(name, args)
                    except (OSError, TypeError, ValueError, RuntimeError) as exc:
                        result = {"ok": False, "error": str(exc)[:2000]}
                    event = {"turn": turn, "id": call["id"], "tool": name, "arguments": args,
                             "result": result}
                    if raw != json.dumps(args, ensure_ascii=False):
                        event["raw_arguments"] = raw
                    if call is calls[0] and response.get("content"):
                        event["assistant_content"] = response["content"]
                    ledger.write((json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n").encode())
                    summary["tool_calls"] += 1
                    messages.append(_tool_reply(event))
                continue

            code = _candidate_text(response)
            attempt = len(summary["history"]) + 1
            candidate = out_dir / f"attempt_{attempt}.py"
            _write(trace, {**summary, "pending": {"path": candidate.name, "turn": turn,
                   "sha256": hashlib.sha256(code.encode()).hexdigest()}}, replace=True)
            _publish(candidate, code)
            terminal = _judge_candidate(candidate, turn, runtime, summary, messages, log, assistant=assistant)
            summary.pop("synthesis_due", None)
            if terminal or attempt >= max_attempts:
                break
        else:
            summary["stage"] = "turn_limit"
    if (protocol is not None and summary.get("outcome") != "evaluation_error"
            and (terminal or frozen is not None or len(summary["history"]) == max_attempts
                 or summary["turns"] >= max_turns)):
        _finish_tv(out_dir, summary, runtime, log, frozen)
    _write(trace, summary, replace=True)
    return summary
