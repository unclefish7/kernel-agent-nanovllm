import io
import hashlib
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

from nanovllm_selector.port.generate import PortError, make_chat
from nanovllm_selector.port.explore.session import initial_messages, run_session


CODE = "class ExampleForCausalLM:\n    packed_modules_mapping = {}\n"


def call_message(name, arguments, ident="a"):
    return {"id": ident, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


class Runtime:
    def __init__(self, reports):
        self.calls = []
        self.judged = []
        self.reports = iter(reports)

    def call(self, name, args):
        self.calls.append((name, args))
        return {"ok": True, "ref": "model.layers"}

    def evaluate(self, candidate, *, holdout=False):
        self.judged.append((candidate.read_bytes(), holdout))
        return next(self.reports)


def completion(message, *, tokens=0, finish=None):
    if finish is None:
        finish = "tool_calls" if message.get("tool_calls") else "stop"
    return io.BytesIO(json.dumps({
        "model": "returned-alias",
        "usage": {"completion_tokens_details": {"reasoning_tokens": tokens}},
        "choices": [{"message": message, "finish_reason": finish}],
    }).encode())


class ThinkingChatTests(unittest.TestCase):
    def test_cli_explore_defaults_to_max_off_restores_old_payload_and_graph_keeps_its_default(self):
        from nanovllm_selector.port import iterate

        cases = [(True, None, "max"), (True, "off", None), (False, None, None),
                 (False, "off", None), (False, "max", "max")]
        for explore, effort, expected in cases:
            reply = completion({"role": "assistant", "content": CODE})
            with (
                self.subTest(explore=explore, effort=effort),
                TemporaryDirectory() as directory,
                patch.dict(os.environ, {"TEST_API_CREDENTIAL": "fixture"}),
                patch.object(iterate, "load_dotenv", return_value=[]),
                patch("nanovllm_selector.port.explore.session.initial_messages", return_value=[]),
                patch("nanovllm_selector.port.explore.runtime.DockerRuntime", return_value=Runtime([{"ok": True}] * 2)),
                patch.object(iterate, "load_graph", return_value={}),
                patch.object(iterate, "build_messages", return_value=[]),
                patch.object(iterate, "subprocess_evaluate", return_value=lambda _: {"ok": True}),
                patch("urllib.request.urlopen", return_value=reply) as wire,
                redirect_stdout(io.StringIO()) as log,
            ):
                argv = ["--model", directory, "--out-dir", directory, "--api-key-env", "TEST_API_CREDENTIAL"]
                argv += ["--explore"] if explore else ["--graph", "fixture"]
                if effort is not None:
                    argv.extend(["--reasoning-effort", effort])
                self.assertEqual(iterate.main(argv), 0)
                body = json.loads(wire.call_args.args[0].data)
                self.assertEqual(body.get("reasoning_effort"), expected)
                self.assertEqual('"reasoning_tokens"' in log.getvalue(), expected == "max")
                if expected:
                    self.assertEqual((body["thinking"], body["max_tokens"]), ({"type": "enabled"}, 65536))
                elif explore:
                    self.assertEqual((body["thinking"], body["max_tokens"]), ({"type": "disabled"}, 16384))
                else:
                    self.assertNotIn("thinking", body)
                    self.assertNotIn("max_tokens", body)

    def test_interrupted_tool_batch_replays_only_ids_with_recorded_results(self):
        calls = [call_message("read_code", {"ref": ident}, ident) for ident in ("a", "b")]
        tool = {"role": "assistant", "content": None, "tool_calls": calls, "reasoning_content": ""}
        for completed in (0, 1):
            with self.subTest(completed=completed), TemporaryDirectory() as directory, patch.dict(
                os.environ, {"TEST_API_CREDENTIAL": "fixture"}
            ):
                client = dict(api_key_env="TEST_API_CREDENTIAL", reasoning_effort="max")
                args = dict(messages=[], out_dir=Path(directory), max_attempts=1, max_turns=2)
                runtime = Runtime([])
                with patch.object(runtime, "call", side_effect=[{"ok": True}] * completed + [KeyboardInterrupt()]), patch(
                    "urllib.request.urlopen", return_value=completion(tool)
                ), self.assertRaises(KeyboardInterrupt):
                    run_session(chat=make_chat(**client), runtime=runtime, **args)
                runtime = Runtime([{"ok": True}, {"ok": True}])
                with patch("urllib.request.urlopen", return_value=completion({"role": "assistant", "content": CODE})) as wire:
                    result = run_session(chat=make_chat(**client), runtime=runtime, resume=True, **args)
                messages = json.loads(wire.call_args.args[0].data)["messages"]
                expected = [{**tool, "tool_calls": calls[:completed]}] if completed else []
                self.assertEqual([m for m in messages if m["role"] == "assistant"], expected)
                self.assertEqual([m["tool_call_id"] for m in messages if m["role"] == "tool"], ["a"][:completed])
                self.assertEqual(runtime.calls, [])
                self.assertEqual(result["tool_calls"], completed)

    def test_resume_rejects_private_reply_mismatched_to_ledger_or_frozen_code(self):
        tool = {"role": "assistant", "content": None, "tool_calls": [call_message("read_code", {})],
                "reasoning_content": "fixture"}
        code = {"role": "assistant", "content": CODE, "reasoning_content": "fixture"}
        for turn in (1, 2):
            with self.subTest(turn=turn), TemporaryDirectory() as directory, patch.dict(
                os.environ, {"TEST_API_CREDENTIAL": "fixture"}
            ):
                out = Path(directory)
                args = dict(messages=[], out_dir=out, max_attempts=2, max_turns=8)
                with patch("urllib.request.urlopen", side_effect=[completion(tool), completion(code), OSError("中断")]):
                    run_session(chat=make_chat(api_key_env="TEST_API_CREDENTIAL", reasoning_effort="max"),
                                runtime=Runtime([{"ok": False, "stage": "class"}]), **args)
                path = out / ".chat-replay" / f"turn_{turn}.json"
                saved = json.loads(path.read_bytes())
                if turn == 1:
                    saved["message"]["tool_calls"][0]["function"]["arguments"] = '{"ref":"other"}'
                else:
                    saved["message"]["content"] = CODE + "# other"
                path.write_text(json.dumps(saved))
                original_trace = (out / "trace.json").read_bytes()
                result = run_session(chat=lambda *_: self.fail("记录不匹配应停止重放"),
                                     runtime=Runtime([]), resume=True, **args)
                self.assertEqual(result["outcome"], "evaluation_error")
                self.assertEqual((out / "attempt_1.py").read_text(), CODE)
                self.assertEqual((out / "trace.json").read_bytes(), original_trace)

    def test_private_history_is_sent_only_to_its_original_endpoint(self):
        tool = {"role": "assistant", "content": None, "tool_calls": [call_message("read_code", {})],
                "reasoning_content": "fixture-private"}
        with patch.dict(os.environ, {"TEST_API_CREDENTIAL": "fixture"}), patch(
            "urllib.request.urlopen", side_effect=[completion(tool), completion({"role": "assistant", "content": CODE})]
        ) as wire:
            options = dict(api_key_env="TEST_API_CREDENTIAL", reasoning_effort="max")
            reply = make_chat(**options)([], [{"type": "function"}])
            make_chat(**options, api_base="https://another.invalid")(
                [reply, {"role": "tool", "tool_call_id": "a", "content": "公开结果"}], [])
        messages = json.loads(wire.call_args.args[0].data)["messages"]
        self.assertNotIn("fixture-private", json.dumps(messages))
        self.assertTrue(any("公开结果" in (m.get("content") or "") for m in messages))

    def test_old_non_thinking_evidence_remains_usable_when_enabling_thinking(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"TEST_API_CREDENTIAL": "fixture"}):
            out = Path(directory)
            (out / "prompt.json").write_text("[]")
            event = {"turn": 1, "id": "old-id", "tool": "observe", "arguments": {"run_id": "old-run"},
                     "result": {"value": "old-value"}}
            (out / "tools.jsonl").write_text(json.dumps(event) + "\n")
            with patch("urllib.request.urlopen", return_value=completion({"role": "assistant", "content": CODE})) as wire:
                result = run_session(messages=[], chat=make_chat(api_key_env="TEST_API_CREDENTIAL", reasoning_effort="max"),
                                     runtime=Runtime([{"ok": True}, {"ok": True}]), out_dir=out,
                                     max_attempts=1, max_turns=2, resume=True)
            self.assertTrue(result["ok"])
            messages = json.loads(wire.call_args.args[0].data)["messages"]
            for m in messages:
                self.assertFalse(m.get("tool_calls") or m["role"] == "tool")
                self.assertNotIn("reasoning_content", m)
            for value in ("old-id", "observe", "old-run", "old-value"):
                self.assertIn(value, json.dumps(messages))

    def test_provider_error_bodies_cannot_publish_private_history(self):
        raw = b'{"error": {"message": "fixture-private"}}'
        for response in (HTTPError("https://example.invalid", 400, "bad", {}, io.BytesIO(raw)), io.BytesIO(raw)):
            with self.subTest(kind=type(response).__name__), patch.dict(os.environ, {"TEST_API_CREDENTIAL": "fixture"}), patch(
                "urllib.request.urlopen", side_effect=[response]
            ), self.assertRaises(PortError) as caught:
                make_chat(api_key_env="TEST_API_CREDENTIAL", reasoning_effort="max")([], [])
            self.assertNotIn("fixture-private", str(caught.exception))

    def test_truncated_response_reports_actual_usage_before_rejection(self):
        metrics = []
        with patch.dict(os.environ, {"TEST_API_CREDENTIAL": "fixture"}), patch(
            "urllib.request.urlopen", return_value=completion({"content": CODE}, tokens=141, finish="length")
        ), self.assertRaisesRegex(PortError, "length"):
            make_chat(api_key_env="TEST_API_CREDENTIAL", reasoning_effort="max", on_metadata=metrics.append)([], [])
        self.assertEqual(metrics, [{"model": "returned-alias", "reasoning_tokens": 141, "finish_reason": "length"}])

    def test_resume_replays_private_fields_without_publishing_them(self):
        tool = {"role": "assistant", "content": "", "tool_calls": [call_message("read_code", {})],
                "reasoning_content": "fixture-private-1\n"}
        code = {"role": "assistant", "content": "```py\n" + CODE + "```", "reasoning_content": " fixture-private-2 "}
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"TEST_API_CREDENTIAL": "fixture"}):
            out = Path(directory)
            args = dict(messages=[], out_dir=out, max_turns=8, max_attempts=2)
            client = dict(api_key_env="TEST_API_CREDENTIAL", reasoning_effort="max")
            with patch("urllib.request.urlopen", side_effect=[completion(tool), completion(code), OSError("中断")]) as wire:
                first = run_session(chat=make_chat(**client), runtime=Runtime([{"ok": False, "stage": "class"}]), **args)
                self.assertEqual(first["stage"], "api")
                before = json.loads(wire.call_args.args[0].data)["messages"]
            runtime = Runtime([{"ok": True}, {"ok": True}])
            with patch("urllib.request.urlopen", return_value=completion({"role": "assistant", "content": CODE})) as wire:
                self.assertTrue(run_session(chat=make_chat(**client), runtime=runtime, resume=True, **args)["ok"])
                after = json.loads(wire.call_args.args[0].data)["messages"]
            self.assertEqual(after[:-1], before[:-1])
            self.assertIn("第 3/8 轮", before[-1]["content"])
            self.assertEqual(after[-1]["content"], before[-1]["content"].replace("第 3/8 轮", "第 4/8 轮"))
            self.assertEqual([m for m in after if m["role"] == "assistant"], [tool, code])
            self.assertEqual(runtime.calls, [])
            private_files = [p for p in out.rglob("*") if p.is_file() and b"fixture-private" in p.read_bytes()]
            self.assertTrue(private_files)
            for path in private_files:
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                self.assertEqual(path.parent.name, ".chat-replay")
                self.assertEqual((path.parent / ".gitignore").read_text().strip(), "*")
            self.assertNotIn("fixture-private", json.dumps(first))

    def test_fresh_explore_max_preserves_tool_and_failed_candidate_on_the_wire(self):
        from nanovllm_selector.port import iterate

        first = {"role": "assistant", "content": None,
                 "tool_calls": [call_message("read_code", {}), call_message("observe", {}, "b")],
                 "reasoning_content": "  fixture-tool\r\n原样  "}
        candidate = {"role": "assistant", "content": "```python\n" + CODE + "```",
                     "reasoning_content": "\nfixture-candidate\t"}
        replies = [completion(first, tokens=17), completion(candidate, tokens=23),
                   completion({"role": "assistant", "content": CODE}, tokens=0)]
        runtime = Runtime([{"ok": False, "stage": "class", "error": "需要修订"}, {"ok": True}, {"ok": True}])
        with TemporaryDirectory() as directory, patch.object(iterate, "load_dotenv", return_value=[]), patch(
            "nanovllm_selector.port.explore.session.initial_messages", return_value=[]
        ), patch("nanovllm_selector.port.explore.runtime.DockerRuntime", return_value=runtime), patch.dict(
            os.environ, {"TEST_API_CREDENTIAL": "fixture"}
        ), patch("urllib.request.urlopen", side_effect=replies) as transport, redirect_stdout(io.StringIO()) as log:
            self.assertEqual(iterate.main(["--explore", "--reasoning-effort", "max", "--model", directory,
                                          "--out-dir", directory, "--max-iters", "2", "--max-turns", "4",
                                          "--api-key-env", "TEST_API_CREDENTIAL"]), 0)
            bodies = [json.loads(item.args[0].data) for item in transport.call_args_list]
            self.assertEqual(len(bodies), 3)
            for body in bodies:
                self.assertEqual(body["thinking"], {"type": "enabled"})
                self.assertEqual(body["reasoning_effort"], "max")
                self.assertEqual(body["max_tokens"], 65536)
            self.assertNotIn("tools", bodies[1])
            self.assertEqual([m for m in bodies[1]["messages"] if m["role"] == "assistant"], [first])
            self.assertEqual([m for m in bodies[2]["messages"] if m["role"] == "assistant"], [first, candidate])
            self.assertIn("需要修订", bodies[2]["messages"][-2]["content"])
            self.assertEqual((Path(directory) / "attempt_1.py").read_text(), CODE)
            self.assertNotIn("fixture-", log.getvalue())
            metrics = [json.loads(line) for line in log.getvalue().splitlines() if line.startswith('{"model"')]
            self.assertEqual(metrics, [{"model": "returned-alias", "reasoning_tokens": n, "finish_reason": reason}
                                       for n, reason in [(17, "tool_calls"), (23, "stop"), (0, "stop")]])

    def test_high_low_and_default_payloads(self):
        for effort, tools in [(None, None), (None, []), ("off", []), ("high", None), ("low", [])]:
            with self.subTest(effort=effort, tools=tools), patch.dict(os.environ, {"TEST_API_CREDENTIAL": "fixture"}), patch(
                "urllib.request.urlopen", return_value=completion({"role": "assistant", "content": CODE})
            ) as transport:
                options = {"reasoning_effort": effort} if effort else {}
                make_chat(api_key_env="TEST_API_CREDENTIAL", **options)([], tools)
                body = json.loads(transport.call_args.args[0].data)
                if effort in ("high", "low"):
                    self.assertEqual((body["thinking"], body["reasoning_effort"]), ({"type": "enabled"}, effort))
                else:
                    self.assertNotIn("reasoning_effort", body)
                    if tools is None:
                        self.assertNotIn("thinking", body)
                        self.assertNotIn("max_tokens", body)
                    else:
                        self.assertEqual((body["thinking"], body["max_tokens"]), ({"type": "disabled"}, 16384))


class SessionTests(unittest.TestCase):
    def test_public_error_table_is_complete_in_next_request_and_on_resume(self):
        seed_digest = hashlib.sha256(CODE.encode()).hexdigest()
        table = {"scope": "public", "candidate_sha256": seed_digest,
                 "rows": [[i, [0.012345678901234567, True]] * 17 for i in range(100)],
                 "first_exceedance": {"step": 0}, "replay": {"input_ids": [42, 73]}}
        self.assertGreater(len(json.dumps(table)), 30000)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            seed = root / "original.py"
            seed.write_text(CODE)
            runtime = Runtime([{"ok": False, "stage": "compare"}])
            seen = []
            def interrupted(messages, tools):
                seen.append(messages[-2]["content"])
                raise OSError("测试暂停")
            args = dict(messages=[], out_dir=root / "out", max_attempts=2, max_turns=5,
                        chat=interrupted, runtime=runtime)
            with patch.object(runtime, "public_errors", create=True, return_value=table) as measure:
                run_session(from_candidate=seed, **args)
                run_session(resume=True, **args)
            self.assertEqual(measure.call_count, 1)
            for feedback in seen:
                self.assertEqual(json.loads(feedback.splitlines()[-1]), table)
            self.assertEqual(len(seen), 2)
            self.assertEqual(json.loads((args["out_dir"] / "attempt_1.public_errors.json").read_bytes()), table)

    def test_supplemental_measurement_does_not_decide_acceptance_or_disclose_holdout(self):
        with TemporaryDirectory() as directory:
            seed = Path(directory) / "original.py"
            seed.write_text(CODE)
            for passed in (True, False):
                runtime = Runtime([{"ok": True, "stage": "compare"},
                                   {"ok": passed, "stage": "compare", "text": "private fixture"}])
                out = Path(directory) / str(passed)
                with patch.object(runtime, "public_errors", create=True, side_effect=ValueError("公开测量失败")) as measure:
                    result = run_session(messages=[], chat=None, runtime=runtime, out_dir=out,
                                         from_candidate=seed, max_attempts=2, max_turns=1)
                self.assertEqual(measure.call_count, 1)
                self.assertEqual(result["ok"], passed)
                sidecar = (out / "attempt_1.public_errors.json").read_text()
                self.assertNotIn("private fixture", sidecar)
                self.assertIn("公开测量失败", sidecar)

    def test_trial_feedback_only_replays_measurements_from_the_formal_checkpoint(self):
        seed_digest = hashlib.sha256(CODE.encode()).hexdigest()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            seed = root / "seed.py"
            seed.write_text(CODE)
            runtime = Runtime([{"ok": False, "stage": "trial", "checkpoint_sha256": "a" * 64}])
            table = {"scope": "public", "candidate_sha256": seed_digest, "checkpoint_sha256": "b" * 64,
                     "rows": ["foreign measurement"]}
            received = []
            def chat(messages, tools):
                received.append(messages[-2]["content"])
                raise OSError("测试暂停")
            with patch.object(runtime, "public_errors", create=True, return_value=table):
                run_session(messages=[], chat=chat, runtime=runtime, out_dir=root / "out",
                            from_candidate=seed, max_attempts=2, max_turns=4)
            self.assertIn("checkpoint", received[0])
            self.assertNotIn("foreign measurement", received[0])

    def test_publication_preserves_frozen_bytes_and_requires_both_cases(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            model = root / "checkpoint"
            model.mkdir()
            (model / "config.json").write_text('{"model_type":"fixture-lm"}')
            original = b"\xef\xbb\xbf" + CODE.replace("\n", "\r\n").encode()
            seed = root / "original.py"
            seed.write_bytes(original)
            for passed in (False, True):
                runtime = Runtime([{"ok": True}, {"ok": passed}])
                runtime.model_dir = model
                out = root / str(passed)
                result = run_session(messages=[], chat=None, runtime=runtime, out_dir=out,
                                     from_candidate=seed, max_turns=1, max_attempts=2)
                published = out / "model_fixture_lm.py"
                self.assertEqual(published.exists(), passed)
                if passed:
                    self.assertEqual(result["accepted_model"], published.name)
                    self.assertEqual(published.read_bytes(), original)

    def test_public_numeric_mismatch_writes_focused_diagnosis_and_reuses_it_on_resume(self):
        for prefill_error, length in ((True, 256), (False, 768)):
            with self.subTest(prefill=prefill_error), TemporaryDirectory() as root:
                out = Path(root) / "session"
                seed = Path(root) / "previous.py"
                seed.write_text(CODE)
                report = {"stage": "compare", "ok": False, "criterion": "exact", "lengths": [128, 256, 768],
                          "comparisons": [{"length": 128, "ok": True}, {"length": 256, "ok": not prefill_error},
                                          {"length": 768, "ok": not prefill_error}],
                          "decode": {"ok": False, "items": [{"ok": False}]}}
                seen = []
                feedback = []
                first = {"engine_path": "model.layers.0.test_boundary", "kind": "shape_mismatch",
                         "engine": {"raw_shapes": [[1, 2, 3]] * 1000}}
                numeric = {"engine_path": "decoder.proj", "hf_path": "decoder.branch",
                           "kind": "value_mismatch", "engine_shape": [8, 2], "hf_shape": [1, 8, 2], "max_abs_diff": 0.25,
                           "previous_match": ["decoder.up", "output", "decoder.up"]}
                if not prefill_error:
                    first = numeric
                class Diagnostics(Runtime):
                    def diagnose(self, candidate, length):
                        seen.append((candidate.name, length))
                        return {"purpose": "prefill_diagnostic", "length": length,
                                "candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
                                "first_difference": first, "first_numeric_difference": numeric,
                                "logits": {"max_abs_diff": 0.125}}
                runtime = Diagnostics([report])
                def interrupted(messages, tools):
                    feedback.append("\n".join(m["content"] for m in messages if m["role"] == "user"))
                    raise OSError("暂停后从文件重放")
                args = dict(messages=[], out_dir=out, max_turns=6, max_attempts=2)
                run_session(chat=interrupted, runtime=runtime, from_candidate=seed, **args)
                self.assertEqual(seen, [("attempt_1.py", length)])
                sidecar = out / "attempt_1.diagnosis.json"
                frozen = sidecar.read_bytes()
                self.assertEqual(json.loads(frozen)["length"], length)
                self.assertEqual(json.loads((out / "attempt_1.report.json").read_bytes()), report)
                def repair(messages, tools):
                    feedback.append("\n".join(m["content"] for m in messages if m["role"] == "user"))
                    return {"role": "assistant", "content": CODE + "# 第二次"}
                result = run_session(chat=repair, runtime=Runtime([{"ok": True}, {"ok": True}]), resume=True, **args)
                self.assertTrue(result["ok"])
                self.assertEqual(len(feedback), 2)
                for content in feedback:
                    self.assertIn('"decoder.proj"', content)
                    for evidence in ("实际调用的函数", "所有影响输出的输入", "只改变一个因素", "前缀命中"):
                        self.assertIn(evidence, content)
                    payload = json.loads(next(line for line in content.splitlines()
                                              if line.startswith("{") and '"first_difference"' in line))
                    self.assertEqual(payload["first_difference"]["kind"], first["kind"])
                    self.assertEqual(payload["first_difference"]["engine_path"], first["engine_path"])
                    if prefill_error:
                        self.assertEqual(payload.get("first_numeric_difference"), numeric)
                    else:
                        self.assertEqual(payload["first_difference"], numeric)
                        self.assertNotIn("first_numeric_difference", payload)
                self.assertEqual(sidecar.read_bytes(), frozen)
                self.assertEqual(seen, [("attempt_1.py", length)])

    def test_only_public_numeric_failures_run_diagnosis_and_errors_keep_official_report(self):
        numeric = {"ok": False, "stage": "compare", "generation_prefill": {"ok": False}}
        for reports, count in (([{"ok": True}, numeric], 0),
                               ([{"ok": False, "stage": "engine"}, {"ok": True}, {"ok": True}], 0),
                               ([{"ok": False, "stage": "compare", "error": "前缀计数不符"},
                                 {"ok": True}, {"ok": True}], 0),
                               ([numeric, {"ok": True}, {"ok": True}], 1)):
            with self.subTest(reports=reports), TemporaryDirectory() as root:
                out = Path(root) / "session"
                seed = Path(root) / "old.py"
                seed.write_text(CODE)
                calls = []
                class Unavailable(Runtime):
                    def diagnose(self, candidate, length):
                        calls.append(length)
                        raise OSError("观测失败")
                result = run_session(messages=[], chat=lambda *_: {"role": "assistant", "content": CODE},
                                     runtime=Unavailable(reports), out_dir=out, from_candidate=seed,
                                     max_turns=2, max_attempts=2)
                self.assertEqual(result["ok"], len(reports) == 3)
                self.assertEqual(calls, [128] * count)
                self.assertEqual(json.loads((out / "attempt_1.report.json").read_bytes()), reports[0])
                if count:
                    self.assertIn("观测失败", (out / "attempt_1.diagnosis.json").read_text())
                else:
                    self.assertFalse(list(out.glob("*.diagnosis.json")))

    def test_seed_is_first_frozen_verdict_then_repair_uses_its_actual_failure(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            seed, out = folder / "previous.py", folder / "new"
            original = b"\xef\xbb\xbf" + CODE.replace("\n", "\r\n").encode() + "# 旧候选".encode()
            seed.write_bytes(original)
            runtime = Runtime([{"ok": False, "stage": "engine", "error": "新引擎的实际错误"},
                               {"ok": True}, {"ok": True}])
            def chat(messages, tools):
                self.assertEqual(runtime.judged, [(original, False)])
                self.assertTrue(any("新引擎的实际错误" in (m.get("content") or "") for m in messages))
                return {"role": "assistant", "content": CODE}
            result = run_session(messages=[], chat=chat, runtime=runtime, out_dir=out,
                                 max_attempts=2, max_turns=1, from_candidate=seed)
            self.assertTrue(result["ok"])
            self.assertEqual([item["turn"] for item in result["history"]], [0, 1])
            self.assertEqual((out / "attempt_1.py").read_bytes(), original)
            self.assertEqual((out / "attempt_2.py").read_bytes(), CODE.encode())
            self.assertEqual(runtime.judged, [(original, False), (CODE.encode(), False), (CODE.encode(), True)])
            self.assertEqual(seed.read_bytes(), original)

    def test_cli_seed_passes_both_cases_without_chat_and_resume_verifies_actual_bytes(self):
        from nanovllm_selector.port import iterate

        with TemporaryDirectory() as root:
            seed = Path(root) / "candidate.py"
            seed.write_bytes(CODE.encode())
            out = Path(root) / "session"
            runtime = Runtime([{"ok": True}, {"ok": True}])
            argv = ["--explore", "--model", root, "--out-dir", str(out), "--max-iters", "2"]
            with patch.object(iterate, "load_dotenv", return_value=[]), patch(
                "nanovllm_selector.port.explore.session.initial_messages", return_value=[]
            ), patch("nanovllm_selector.port.explore.runtime.DockerRuntime", return_value=runtime), patch(
                "nanovllm_selector.port.generate.make_chat", side_effect=AssertionError("已验证种子无需请求模型")
            ), redirect_stdout(io.StringIO()):
                self.assertEqual(iterate.main([*argv, "--from-candidate", str(seed)]), 0)
                reports = {p: p.read_bytes() for p in out.glob("attempt_1.*")}
                self.assertEqual(iterate.main([*argv, "--resume"]), 0)
                other = seed.with_name("same.py")
                other.write_bytes(seed.read_bytes())
                self.assertEqual(iterate.main([*argv, "--resume", "--from-candidate", str(other)]), 0)
                other.write_bytes(b"# changed")
                with self.assertRaisesRegex(ValueError, "种子|初始候选"):
                    iterate.main([*argv, "--resume", "--from-candidate", str(other)])
                self.assertEqual(runtime.judged, [(CODE.encode(), False), (CODE.encode(), True)])
                self.assertEqual({p: p.read_bytes() for p in reports}, reports)
                self.assertEqual(json.loads((out / "trace.json").read_bytes())["turns"], 0)

    def test_new_seed_rejects_a_stale_report_and_requires_room_for_revision(self):
        with TemporaryDirectory() as root:
            seed = Path(root) / "p.py"
            seed.write_text(CODE)
            out = Path(root) / "session"
            args = dict(messages=[], chat=None, runtime=Runtime([]), out_dir=out, max_turns=2, from_candidate=seed)
            with self.assertRaisesRegex(ValueError, "2|修订"):
                run_session(max_attempts=1, **args)
            out.mkdir(exist_ok=True)
            stale = out / "attempt_1.report.json"
            stale.write_bytes(b'{"ok":true}')
            with self.assertRaises((FileExistsError, ValueError)):
                run_session(max_attempts=2, **args)
            self.assertEqual(stale.read_bytes(), b'{"ok":true}')
            self.assertFalse((out / "attempt_1.py").exists())

    def test_resume_legacy_history_in_turn_order_and_synthesize_after_old_cap(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            prompt = [{"role": "user", "content": "原始任务"}]
            (out / "prompt.json").write_text(json.dumps(prompt))
            old_code = CODE + "# 原始候选\n"
            (out / "attempt_1.py").write_text(old_code)
            report = {"ok": False, "stage": "compare", "error": "首轮误差"}
            old_report = json.dumps(report)
            (out / "attempt_1.report.json").write_text(old_report)
            events = [{"turn": t, "id": ident, "tool": name, "arguments": args, "result": result}
                      for t, ident, name, args, result in [
                          (1, "real-1", "run_model", {"target": "hf"}, {"run_id": "hf-real"}),
                          (1, "real-2", "read_code", {}, {"source": "x" * 40000, "run_id": "saved-id"}),
                          (3, "real-3", "observe", {"run_id": "hf-real"}, {"value": 42})]]
            original = "".join(json.dumps(e) + "\n" for e in events)
            (out / "tools.jsonl").write_text(original)
            (out / "trace.json").write_text(json.dumps({"stage": "turn_limit", "turns": 3, "history": []}))
            runtime = Runtime([{"ok": False, "stage": "compare"}, {"ok": True}, {"ok": True}])
            responses = iter([{"role": "assistant", "content": CODE + "# 续写"},
                              {"role": "assistant", "tool_calls": [call_message("observe", {"run_id": "hf-real"}, "new")]},
                              {"role": "assistant", "content": CODE + "# 修订"}])
            calls = []
            def chat(messages, tools):
                calls.append((list(messages), tools))
                return next(responses)
            result = run_session(messages=prompt, chat=chat, runtime=runtime, out_dir=out,
                                 max_attempts=4, max_turns=12, resume=True)
            self.assertTrue(result["ok"])
            self.assertEqual((result["turns"], result["tool_calls"], len(result["history"])), (6, 4, 3))
            replay, tools = calls[0]
            self.assertEqual(tools, [])
            self.assertEqual([c["id"] for c in replay[1]["tool_calls"]], ["real-1", "real-2"])
            self.assertEqual([m["tool_call_id"] for m in replay if m["role"] == "tool"], ["real-1", "real-2", "real-3"])
            self.assertTrue(json.loads(replay[3]["content"])["truncated"])
            self.assertEqual(json.loads(replay[3]["content"])["run_id"], "saved-id")
            self.assertLess(len(replay[3]["content"]), 30000)
            self.assertEqual(replay[4]["content"], old_code)
            self.assertIn("首轮误差", replay[5]["content"])
            self.assertEqual(json.loads(replay[6]["tool_calls"][0]["function"]["arguments"]), {"run_id": "hf-real"})
            self.assertEqual(runtime.calls, [("observe", {"run_id": "hf-real"})])
            ledger = (out / "tools.jsonl").read_text()
            self.assertTrue(ledger.startswith(original))
            self.assertEqual(json.loads(ledger.splitlines()[-1])["turn"], 5)
            self.assertEqual((out / "attempt_1.report.json").read_text(), old_report)

    def test_resume_pending_candidate_and_terminal_holdout_without_another_chat(self):
        for existing in ("code", "public", "holdout"):
            with self.subTest(existing=existing), TemporaryDirectory() as directory:
                out = Path(directory)
                code = CODE + "# 已冻结\n"
                (out / "prompt.json").write_text("[]")
                (out / "tools.jsonl").write_text("")
                (out / "attempt_1.py").write_text(code)
                public = '{"ok":true}'
                if existing != "code":
                    (out / "attempt_1.report.json").write_text(public)
                if existing == "holdout":
                    (out / "attempt_1.holdout.json").write_text('{"ok":false,"error":"独立集"}')
                runtime = Runtime(([{"ok": True}] if existing == "code" else []) + [{"ok": False}])
                result = run_session(messages=[], chat=lambda *_: self.fail("已有候选应先验收"),
                                     runtime=runtime, out_dir=out, max_attempts=1, max_turns=1, resume=True)
                self.assertEqual((result["ok"], result["stage"], result["turns"]), (False, "holdout", 1))
                phases = {"code": [False, True], "public": [True], "holdout": []}[existing]
                self.assertEqual(runtime.judged, [(code.encode(), h) for h in phases])
                if existing != "code":
                    self.assertEqual((out / "attempt_1.report.json").read_text(), public)
                result = run_session(messages=[], chat=lambda *_: self.fail("禁止针对独立集修订"),
                                     runtime=Runtime([]), out_dir=out, max_attempts=9, max_turns=20, resume=True)
                self.assertEqual(result["stage"], "holdout")

    def test_resume_checks_prompt_and_digest_before_using_previous_report(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            args = dict(chat=lambda *_: {"role": "assistant", "content": CODE}, runtime=Runtime([{"ok": True}, {"ok": True}]),
                        out_dir=out, max_attempts=2, max_turns=4)
            run_session(messages=[], **args)
            with self.assertRaisesRegex(ValueError, "prompt|提示"):
                run_session(messages=[{"role": "user", "content": "不同"}], resume=True, **args)
            (out / "attempt_1.py").write_text(CODE + "# 已变动\n")
            self.assertEqual(run_session(messages=[], resume=True, **args)["outcome"], "evaluation_error")

    def test_public_and_holdout_check_report_digest_and_candidate_again_after_judging(self):
        for phase in (False, True):
            for damage in ("摘要错配", "验收期间文件改变"):
                with self.subTest(holdout=phase, damage=damage), TemporaryDirectory() as directory:
                    out = Path(directory)
                    runs = []
                    class Judge:
                        def evaluate(self, candidate, *, holdout=False):
                            runs.append(holdout)
                            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
                            if holdout == phase:
                                if damage == "摘要错配":
                                    digest = "0" * 64
                                else:
                                    candidate.write_bytes(candidate.read_bytes() + b"# changed\n")
                            return {"ok": True, "candidate_sha256": digest}
                    result = run_session(messages=[], chat=lambda *_: {"role": "assistant", "content": CODE},
                                         runtime=Judge(), out_dir=out, max_attempts=3, max_turns=6)
                    self.assertFalse(result["ok"])
                    self.assertEqual(result["outcome"], "evaluation_error")
                    self.assertEqual(runs, [False, True] if phase else [False])
                    self.assertEqual(len(list(out.glob("attempt_*.py"))), 1)

    def test_resume_rejects_mispaired_public_or_holdout_without_rewriting_reports(self):
        for phase in ("report", "holdout"):
            with self.subTest(phase=phase), TemporaryDirectory() as directory:
                out = Path(directory)
                (out / "prompt.json").write_text("[]")
                (out / "attempt_1.py").write_text(CODE)
                digest = hashlib.sha256(CODE.encode()).hexdigest()
                saved = {}
                for name in ("report", "holdout"):
                    path = out / f"attempt_1.{name}.json"
                    saved[path] = json.dumps({"ok": True, "candidate_sha256": "0" * 64 if name == phase else digest})
                    path.write_text(saved[path])
                result = run_session(messages=[], chat=lambda *_: self.fail("摘要不符应终止"), runtime=Runtime([]),
                                     out_dir=out, max_attempts=4, max_turns=8, resume=True)
                self.assertFalse(result["ok"])
                self.assertEqual(result["outcome"], "evaluation_error")
                self.assertEqual({path: path.read_text() for path in saved}, saved)

    def test_lower_total_ceiling_cannot_launch_an_already_saved_out_of_budget_attempt(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "prompt.json").write_text("[]")
            (out / "attempt_1.py").write_text(CODE)
            (out / "attempt_1.report.json").write_text('{"ok":false}')
            (out / "attempt_2.py").write_text(CODE + "# 第二轮\n")
            for attempts, turns in ((1, 4), (2, 1)):
                result = run_session(messages=[], chat=lambda *_: self.fail("超过总预算"), runtime=Runtime([]),
                                     out_dir=out, max_attempts=attempts, max_turns=turns, resume=True)
                self.assertEqual(result["stage"], "budget")
                self.assertFalse((out / "attempt_2.report.json").exists())

    def test_reserves_code_and_feedback_turns_warns_before_code_and_enforces_totals(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            seen = []
            def chat(messages, tools):
                seen.append((messages[-1].get("content", ""), bool(tools)))
                if tools:
                    return {"role": "assistant", "tool_calls": [call_message("read_code", {}, str(len(seen)))]}
                return {"role": "assistant", "content": CODE}
            runtime = Runtime([{"ok": False, "stage": "compare"}] * 4)
            result = run_session(messages=[], chat=chat, runtime=runtime, out_dir=out, max_attempts=4, max_turns=9)
            self.assertEqual(len(runtime.judged), 4)
            first_code = next(i for i, (_, tools) in enumerate(seen) if not tools)
            for instruction, tools in seen:
                self.assertIn("完整 Python 源码", instruction)
                self.assertIn("正文禁止", instruction)
                if tools:
                    self.assertIn("tool_calls", instruction)
                else:
                    self.assertIn("工具已关闭", instruction)
            self.assertLessEqual(first_code + 1, 6)
            self.assertIn("完整", seen[first_code - 1][0])
            self.assertTrue(seen[first_code + 1][1], "收到数值失败后必须能继续查询差异来源")
            before = len(seen)
            again = run_session(messages=[], chat=chat, runtime=runtime, out_dir=out,
                                max_attempts=4, max_turns=20, resume=True)
            self.assertEqual((len(seen), again["turns"]), (before, result["turns"]))

    def test_default_budget_runs_engine_early_then_revises_from_the_failure(self):
        with TemporaryDirectory() as directory:
            submissions = []
            turns = []
            def chat(messages, tools):
                turns.append(messages[-1]["content"])
                if tools:
                    return {"role": "assistant", "tool_calls": [call_message("read_code", {}, str(len(turns)))]}
                submissions.append(len(turns))
                if len(submissions) > 1:
                    self.assertTrue(any("shape from candidate.forward" in str(m.get("content")) for m in messages))
                return {"role": "assistant", "content": CODE + f"# {len(submissions)}\n"}
            runtime = Runtime([{"ok": False, "stage": "engine", "error": "shape from candidate.forward"},
                               {"ok": False, "stage": "compare"}, {"ok": True}, {"ok": True}])
            result = run_session(messages=[], chat=chat, runtime=runtime, out_dir=Path(directory),
                                 max_attempts=3, max_turns=40)
            self.assertTrue(result["ok"])
            self.assertEqual(submissions, [14, 27, 40])
            self.assertIn("第 2/40 轮", turns[1])

    def test_decode_feedback_identifies_step_and_scope_of_layer_observations(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            class Diagnostics(Runtime):
                def diagnose(self, candidate, length):
                    return {"length": length, "compared": 278, "unpaired": {"engine_paths": 7},
                            "first_numeric_difference": None, "logits": {"max_abs_diff": 0}}
            report = {"ok": False, "stage": "compare", "lengths": [128],
                      "comparisons": [{"ok": True, "length": 128}], "generation_prefill": {"ok": True},
                      "decode": {"ok": False, "items": [{"ok": True, "step": 1, "input_token": 11},
                                                        {"ok": False, "step": 2, "input_token": 23}]}}
            runtime = Diagnostics([report, {"ok": True}, {"ok": True}])
            instructions = []
            def chat(messages, tools):
                instructions.append("\n".join(m["content"] for m in messages if m["role"] == "user"))
                return {"role": "assistant", "content": CODE}
            result = run_session(messages=[], chat=chat, runtime=runtime, out_dir=out, max_attempts=2, max_turns=4)
            self.assertTrue(result["ok"])
            for fragment in ("decode 第 2 步", "23", "只观测了 prefill", '"compared": 278', '"engine_paths": 7'):
                self.assertIn(fragment, instructions[1])

    def test_decode_replay_uses_public_tokens_through_first_failure_without_a_shared_prefix(self):
        for prefix in (0, 64):
            with self.subTest(prefix=prefix), TemporaryDirectory() as directory:
                steps = []
                class Diagnostics(Runtime):
                    def diagnose(self, candidate, length, *, decode_ids=()):
                        steps.append((length, list(decode_ids)))
                        return {"purpose": "decode_diagnostic" if decode_ids else "prefill_diagnostic",
                                "decode_ids": list(decode_ids), "length": length, "compared": 12}
                report = {"stage": "compare", "ok": False, "lengths": [128], "cached_prefix_tokens": [0, prefix],
                          "comparisons": [{"ok": True, "length": 128}], "generation_prefill": {"ok": True},
                          "decode": {"ok": False, "items": [
                              {"step": i, "ok": i == 1, "input_token": i + 10} for i in (1, 2, 3)]}}
                runtime = Diagnostics([report, {"ok": True}, {"ok": True}])
                feedback = []
                def chat(messages, tools):
                    feedback.append(str(messages))
                    return {"role": "assistant", "content": CODE}
                run_session(messages=[], chat=chat, runtime=runtime, out_dir=Path(directory), max_attempts=2, max_turns=4)
                self.assertEqual(steps, [(128, [] if prefix else [11, 12])])
                self.assertIn("只观测了 prefill" if prefix else "decode 第 2 步的可配对模块边界", feedback[-1])

    def test_last_turn_cannot_dispatch_tools_even_if_provider_returns_them(self):
        with TemporaryDirectory() as directory:
            runtime = Runtime([])
            def chat(messages, tools):
                self.assertEqual(tools, [])
                return {"role": "assistant", "tool_calls": [call_message("read_code", {})]}
            result = run_session(messages=[], chat=chat, runtime=runtime, out_dir=Path(directory),
                                 max_attempts=1, max_turns=1)
            self.assertFalse(result["ok"])
            self.assertEqual(runtime.calls, [])

    def test_interrupted_synthesis_retries_without_redoing_a_torn_tool_event(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "prompt.json").write_text("[]")
            line = json.dumps({"turn": 1, "id": "a", "tool": "observe", "arguments": {"run_id": "r"},
                               "result": {"ok": True}}).encode() + b"\n"
            (out / "tools.jsonl").write_bytes(line + b'{"partial":"\xe4\xb8')
            (out / "trace.json").write_text('{"turns":2,"stage":"turn_limit"}')
            def interrupted(messages, tools):
                self.assertFalse(tools)
                raise OSError("连接中断")
            args = dict(messages=[], runtime=Runtime([{"ok": True}, {"ok": True}]), out_dir=out,
                        max_attempts=2, max_turns=14, resume=True)
            self.assertEqual(run_session(chat=interrupted, **args)["turns"], 3)
            def retry(messages, tools):
                self.assertFalse(tools)
                return {"role": "assistant", "content": CODE}
            self.assertTrue(run_session(chat=retry, **args)["ok"])
            self.assertEqual((out / "tools.jsonl").read_bytes(), line)

    def test_cli_completed_resume_needs_no_chat_credentials(self):
        from nanovllm_selector.port import iterate

        with TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "prompt.json").write_text("[]")
            (out / "attempt_1.py").write_text(CODE)
            (out / "attempt_1.report.json").write_text('{"ok":true}')
            (out / "attempt_1.holdout.json").write_text('{"ok":true}')
            with patch.object(iterate, "load_dotenv", return_value=[]), patch(
                "nanovllm_selector.port.explore.session.initial_messages", return_value=[]
            ), patch("nanovllm_selector.port.explore.runtime.DockerRuntime", return_value=Runtime([])), patch(
                "nanovllm_selector.port.generate.make_chat", side_effect=AssertionError("不应初始化 API")
            ), redirect_stdout(io.StringIO()):
                self.assertEqual(iterate.main(["--explore", "--resume", "--model", directory, "--out-dir", directory]), 0)

    def test_a_valid_graph_from_another_checkpoint_is_not_given_as_evidence(self):
        graph = {"model": {"config_sha256": "0" * 64}}
        with TemporaryDirectory() as directory, patch("nanovllm_selector.port.prompt._check_agent_graph"), patch(
            "nanovllm_selector.port.prompt._render_graph", return_value="UNRELATED_GRAPH"
        ):
            model = Path(directory)
            config = model / "config.json"
            config.write_text("{}")
            conversation = initial_messages(model, config, config, config, graph)
        self.assertNotIn("UNRELATED_GRAPH", conversation[-1]["content"])

    def test_tool_call_ids_repair_and_frozen_holdout(self):
        sequence = iter([
            {"role": "assistant", "tool_calls": [call_message("read_code", {"target": "hf"}),
                                                  call_message("shell", {}, "b")]},
            {"role": "assistant", "content": CODE},
            {"role": "assistant", "content": CODE + "\n# v2"},
        ])
        histories = []

        def chat(messages, tools):
            histories.append(list(messages))
            return next(sequence)

        runtime = Runtime([{"ok": False, "stage": "compare", "error": "差异"},
                           {"ok": True}, {"ok": True}])
        with TemporaryDirectory() as directory:
            out = Path(directory)
            result = run_session(messages=[], chat=chat, runtime=runtime, out_dir=out,
                                 max_attempts=2, max_turns=5)
            self.assertTrue(result["ok"])
            self.assertEqual([holdout for _, holdout in runtime.judged], [False, False, True])
            self.assertEqual(runtime.judged[1][0], runtime.judged[2][0])
            self.assertEqual(runtime.calls, [("read_code", {"target": "hf"})])
            replies = [m for m in histories[1] if m["role"] == "tool"]
            self.assertEqual([m["tool_call_id"] for m in replies], ["a", "b"])
            self.assertFalse(json.loads(replies[1]["content"])["ok"])
            self.assertEqual(len(list(out.glob("attempt_*.py"))), 2)
            self.assertTrue((out / "tools.jsonl").is_file())

    def test_failed_holdout_is_reported_without_tuning_on_it(self):
        runtime = Runtime([{"ok": True}, {"ok": False, "stage": "compare"}])
        with TemporaryDirectory() as directory:
            result = run_session(messages=[], chat=lambda *_: {"role": "assistant", "content": CODE},
                                 runtime=runtime, out_dir=Path(directory), max_attempts=3, max_turns=6)
            self.assertFalse(result["ok"])
            self.assertEqual(len(runtime.judged), 2)

    def test_chat_keeps_native_calls_and_excludes_private_reasoning(self):
        msg = {"role": "assistant", "content": None, "tool_calls": [call_message("observe", {})],
               "reasoning_content": "private"}
        response = io.BytesIO(json.dumps({"choices": [{"message": msg, "finish_reason": "tool_calls"}]}).encode())
        with patch.dict(os.environ, {"TEST_API_CREDENTIAL": "unused"}), patch(
            "urllib.request.urlopen", return_value=response
        ) as request:
            result = make_chat(api_key_env="TEST_API_CREDENTIAL")([], [{"type": "function"}])
        self.assertEqual(result["tool_calls"], msg["tool_calls"])
        self.assertNotIn("reasoning_content", result)
        self.assertIn("tools", json.loads(request.call_args.args[0].data))
