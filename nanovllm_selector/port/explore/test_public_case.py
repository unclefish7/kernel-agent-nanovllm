"""自定义公开输入的宿主、恢复与隔离评测契约；测试只使用临时夹具。"""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nanovllm_selector.port import iterate
from . import runtime
from .test_runtime import capture_report
from .test_session import CODE


class PublicCaseTests(unittest.TestCase):
    def test_builtin_prompts_leave_room_for_all_decode_steps_on_short_checkpoints(self):
        from nanovllm_selector.port.explore.judge import _builtin_lengths

        self.assertEqual(_builtin_lengths([128, 256, 768], 1024), [128, 256, 768])
        self.assertEqual(_builtin_lengths([255], 256), [248])
        self.assertEqual(_builtin_lengths([128, 256, 768], 256), [41, 82, 248])
        with self.assertRaisesRegex(ValueError, "上下文"):
            _builtin_lengths([128, 256, 768], 9)

    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=runtime.ROOT / "tmp", prefix="public-case-test-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text('{"architectures":["ExampleForCausalLM"]}')
        (self.model / "model.safetensors").write_bytes(b"fixture")
        self.source = self.root / "input.json"
        self.data = {"text": "清晨记录公开读数。\n" * 100, "lengths": [300, 540, 777]}
        self.canonical = json.dumps(self.data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        self.digest = hashlib.sha256(self.canonical).hexdigest()
        self.public_pass = {"ok": True, "stage": "compare", "holdout": False, "lengths": self.data["lengths"],
                            "prompt_sha256": hashlib.sha256(self.data["text"].encode()).hexdigest(),
                            "public_case_sha256": self.digest}
        self.source.write_text(json.dumps(self.data, indent=2))
        self.out = self.root / "session"
        self.seed = self.root / "seed.py"
        self.seed.write_text(CODE)
        material = self.model / "config.json"
        self.cli = ["--explore", "--model", str(self.model), "--out-dir", str(self.out), "--device", "cpu",
                    "--spec", str(material), "--template", str(material), "--kernels", str(material),
                    "--max-iters", "2", "--max-turns", "1"]
        self.start_args = ("--public-case", self.source, "--from-candidate", self.seed)

    def run_cli(self, *extra):
        # 此夹具重放旧精确报告。新协议的会话冻结与独立集隔离另见 test_session。
        ctor = runtime.DockerRuntime
        def legacy_runtime(*args, **kwargs):
            actual = ctor(*args, **kwargs)
            return SimpleNamespace(model_dir=actual.model_dir, public_case=actual.public_case,
                                   evaluate=actual.evaluate, diagnose=actual.diagnose)

        with (patch.object(iterate, "load_dotenv", return_value=[]),
              patch.object(runtime, "DockerRuntime", side_effect=legacy_runtime), redirect_stdout(io.StringIO())):
            return iterate.main([*self.cli, *map(str, extra)])

    def test_strict_schema_and_resource_limits(self):
        from .public_case import PublicCase

        case = PublicCase.read(self.source)
        self.assertEqual(case.sha256, self.digest)
        self.assertEqual(case.text, self.data["text"])
        invalid = [None, [], {"text": "x"}, {**self.data, "extra": True},
                   *({**self.data, "text": bad} for bad in (None, "", " \t", 1)),
                   *({**self.data, "lengths": bad} for bad in
                     ([], "3", [True], [1.5], [0], [-1], [2, 2], [2, 1], [1025], list(range(1, 8))))]
        for value in invalid:
            with self.subTest(value=value):
                self.source.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    PublicCase.read(self.source)
        for raw in (b'{"lengths":[1],"text":"a","text":"b"}', b'[' * 4000, b' ' * 65537):
            self.source.write_bytes(raw)
            with self.assertRaises(ValueError):
                PublicCase.read(self.source)

    def test_only_custom_prompt_includes_public_conditions_and_generalization_instructions(self):
        from .public_case import PublicCase
        from .session import initial_messages

        material = self.model / "config.json"
        args = (self.model, material, material, material)
        default = initial_messages(*args)
        custom = initial_messages(*args, public_case=PublicCase.read(self.source))
        self.assertEqual(custom[0], default[0])
        extra = custom[-1]["content"].removeprefix(default[-1]["content"])
        self.assertNotEqual(extra, custom[-1]["content"])
        for term in (self.digest, "原生源码", "实际调用", "新旧词元长度", "硬编码", "prompt_chunks"):
            self.assertIn(term, extra)
        self.assertNotIn("holdout", extra.lower())

    def test_cli_freezes_conditions_and_restores_or_rejects_before_judging(self):
        calls = []

        def evaluate(rt, candidate, *, holdout):
            calls.append(holdout)
            self.assertEqual(rt.public_case.sha256, self.digest)
            return {"ok": True, "holdout": True} if holdout else self.public_pass

        with (patch.object(runtime.DockerRuntime, "evaluate", evaluate),
              patch("nanovllm_selector.port.generate.make_chat", side_effect=AssertionError("不应调用模型"))):
            self.assertEqual(self.run_cli(*self.start_args), 0)
            prompt = json.loads((self.out / "prompt.json").read_bytes())
            self.assertIn(self.digest, prompt[-1]["content"])
            self.assertIn("清晨记录公开读数", prompt[-1]["content"])
            self.assertIn("540", prompt[-1]["content"])
            frozen = self.out / "public_case.json"
            self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(), self.digest)
            self.source.write_bytes(self.canonical)
            self.assertEqual(self.run_cli("--resume", "--public-case", self.source), 0)
            self.source.unlink()
            self.assertEqual(self.run_cli("--resume"), 0)
            self.source.write_text(json.dumps({**self.data, "lengths": [540]}))
            with self.assertRaisesRegex(ValueError, "公开|提示"):
                self.run_cli("--resume", "--public-case", self.source)
            frozen.chmod(0o600)
            frozen.write_bytes(self.source.read_bytes())
            with self.assertRaisesRegex(ValueError, "公开|提示"):
                self.run_cli("--resume")
            self.assertEqual(calls, [False, True])

    def test_cli_rejects_non_explore_and_invalid_case_before_creating_output(self):
        with patch.object(iterate, "load_dotenv", side_effect=AssertionError("应先解析输入")), redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                iterate.main([*self.cli[1:], "--graph", "unused", "--public-case", str(self.source)])
            self.assertIn("--public-case 需要 --explore", err.getvalue())
            self.source.write_text('{"text":"x","lengths":[false]}')
            with self.assertRaises(SystemExit):
                iterate.main([*self.cli, "--public-case", str(self.source)])
            self.assertIn("lengths", err.getvalue())
        self.assertFalse(self.out.exists())

    def test_custom_public_failure_reaches_agent_without_a_cold_diagnosis(self):
        messages = []

        def evaluate(rt, candidate, *, holdout):
            self.assertFalse(holdout)
            return {**self.public_pass, "ok": False, "comparisons": [{"ok": False, "length": 540}]}

        def chat(request, tools):
            messages.extend(m["content"] for m in request if m["role"] == "user")
            raise OSError("夹具结束")
        with (patch.object(runtime.DockerRuntime, "evaluate", evaluate),
              patch.object(runtime.DockerRuntime, "diagnose", side_effect=AssertionError("用例不应触发冷诊断")) as cold,
              patch("nanovllm_selector.port.generate.make_chat", return_value=chat)):
            self.assertEqual(self.run_cli(*self.start_args), 1)
        cold.assert_not_called()
        self.assertIn(self.digest, "\n".join(messages))
        self.assertIn('"length": 540', "\n".join(messages))
        self.assertFalse(list(self.out.glob("*.diagnosis.json")))

    def test_replay_rejects_a_saved_public_report_from_a_different_case(self):
        with (patch.object(runtime.DockerRuntime, "evaluate", side_effect=[self.public_pass, {"ok": True}]) as judge,
              patch("nanovllm_selector.port.generate.make_chat", side_effect=AssertionError("不应请求模型"))):
            self.assertEqual(self.run_cli(*self.start_args), 0)
            path = self.out / "attempt_1.report.json"
            for replacement in ({"ok": True}, {**self.public_pass, "public_case_sha256": "0" * 64},
                                {**self.public_pass, "lengths": [128]},
                                {**self.public_pass, "prompt_sha256": "0" * 64}):
                path.write_text(json.dumps(replacement))
                self.assertEqual(self.run_cli("--resume"), 1)
                self.assertEqual(json.loads(path.read_bytes()), replacement)
            self.assertEqual(judge.call_count, 2)

    def test_legacy_default_session_resumes_and_cannot_switch_to_custom(self):
        with (patch.object(runtime.DockerRuntime, "evaluate", side_effect=[{"ok": True}, {"ok": True}]) as judge,
              patch("nanovllm_selector.port.generate.make_chat", side_effect=AssertionError("不应请求模型"))):
            self.assertEqual(self.run_cli("--from-candidate", self.seed), 0)
            self.assertEqual(self.run_cli("--resume"), 0)
            with self.assertRaisesRegex(ValueError, "提示|公开"):
                self.run_cli("--resume", "--public-case", self.source)
            self.assertFalse((self.out / "public_case.json").exists())
            self.assertEqual(judge.call_count, 2)

    def test_independent_failure_ends_custom_session_before_chat(self):
        independent = {"ok": False, "stage": "compare", "holdout": True, "error": "独立夹具的内容"}
        with (patch.object(runtime.DockerRuntime, "evaluate", side_effect=[self.public_pass, independent]),
              patch("nanovllm_selector.port.generate.make_chat", side_effect=AssertionError("独立报告不能进入对话"))):
            self.assertEqual(self.run_cli(*self.start_args), 1)
            self.assertEqual(self.run_cli("--resume"), 1)
            self.assertNotIn(independent["error"], (self.out / "prompt.json").read_text())
            self.assertEqual((self.out / "tools.jsonl").read_bytes(), b"")

    def test_runtime_mounts_frozen_public_case_and_requires_host_identity(self):
        from .public_case import PublicCase

        rt = runtime.DockerRuntime(self.model, self.out, image="local-worker", device="cpu",
                                   public_case=PublicCase.read(self.source))
        self.source.write_text('{"text":"changed","lengths":[1]}')
        for damage in (None, "engine", "reference", "missing", "text", "lengths", "holdout"):
            holdout = damage == "holdout"
            calls, capture = [], {}

            def invoke(job, command, *, mounts, scratch=None, collect=None):
                phase = "engine" if collect is not None else "reference"
                calls.append(phase)
                mounts = {dst: src for src, dst in mounts}
                self.assertEqual("--holdout" in command, holdout)
                self.assertEqual("--public-case" in command, not holdout)
                if holdout:
                    self.assertNotIn("/public_case.json", mounts)
                else:
                    case = mounts[command[command.index("--public-case") + 1]]
                    self.assertEqual(case.read_bytes(), self.canonical)
                    self.assertEqual(case.stat().st_mode & 0o222, 0)
                if collect is not None:
                    capture.update(capture_report(self.model, mounts["/candidate.py"], collect, holdout))
                    if not holdout:
                        capture["public_case_sha256"] = self.digest
                    response = dict(capture)
                else:
                    self.assertNotIn("/candidate.py", mounts)
                    binding = json.loads((mounts["/trial"] / "binding.json").read_bytes())
                    self.assertEqual(binding.get("public_case_sha256"), None if holdout else self.digest)
                    response = {**capture, "ok": True, "stage": "compare", "outcome": "passed"}
                    if not holdout:
                        response.update(self.public_pass)
                if phase == damage:
                    response["public_case_sha256"] = "0" * 64
                if phase == "reference":
                    if damage == "missing":
                        del response["public_case_sha256"]
                    if damage == "text":
                        response["prompt_sha256"] = "0" * 64
                    if damage == "lengths":
                        response["lengths"] = [1]
                return response

            with self.subTest(damage=damage), patch.object(rt, "_invoke", side_effect=invoke):
                result = rt.evaluate_exact(self.seed, holdout=holdout)
                self.assertEqual(result["ok"], damage in (None, "holdout"), result)
                if not result["ok"]:
                    self.assertEqual(result["outcome"], "evaluation_error")
                self.assertEqual(calls, ["engine"] if damage == "engine" else ["engine", "reference"])
