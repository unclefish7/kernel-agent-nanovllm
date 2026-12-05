"""离线检查宿主与 Docker 的交接。测试临时目录始终位于仓库中。"""

import csv
import hashlib
import importlib.util
import io
import json
import os
import shutil
import socket
import subprocess
import tarfile
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch


MODULE = "nanovllm_selector.port.explore.runtime"


def capture_report(model, candidate, trial, holdout):
    from nanovllm_selector.port.explore.judge import checkpoint_sha256

    trial.mkdir()
    metadata, logits = b'{"version":2}', b"tensor bytes"
    (trial / "engine.json").write_bytes(metadata)
    (trial / "engine.safetensors").write_bytes(logits)
    request = b"holdout" if holdout else b"public"
    return {
        "ok": True, "stage": "engine", "outcome": "captured", "holdout": holdout,
        "candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        "checkpoint_sha256": checkpoint_sha256(model),
        "engine_json_sha256": hashlib.sha256(metadata).hexdigest(),
        "logits_sha256": hashlib.sha256(logits).hexdigest(),
        "request_sha256": hashlib.sha256(request).hexdigest(),
    }


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec(MODULE), "缺少宿主 Docker 运行时")
        from nanovllm_selector.port.explore import runtime

        self.module = runtime
        root = Path(__file__).resolve().parents[3] / "tmp"
        with_dir = tempfile.TemporaryDirectory(prefix="explore-runtime-test-", dir=root)
        self.addCleanup(with_dir.cleanup)
        self.root = Path(with_dir.name)
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text("{}")
        self.out = self.root / "session"
        self.runtime = runtime.DockerRuntime(self.model, self.out, image="local-worker", device="cpu")

    def test_tv_gate_keeps_exact_mismatch_as_diagnostic(self):
        source = self.root / "candidate.py"
        source.write_text("pass")
        frozen = hashlib.sha256(source.read_bytes()).hexdigest()
        policy = {"checkpoint_sha256": "a" * 64}
        self.runtime.__dict__["acceptance_protocol"] = policy
        exact = {"ok": False, "outcome": "candidate_failed", "stage": "compare", "criterion": "exact",
                 "candidate_sha256": frozen, "checkpoint_sha256": policy["checkpoint_sha256"], "matched": 2,
                 "total": 12, "error": "有 10 个位置未逐项全等"}
        tv = {"ok": True, "outcome": "passed", "quality_rank": [0.93, 0.95, -0.045],
              "candidate_sha256": frozen}
        with patch.object(self.runtime, "evaluate_exact", return_value=exact), \
                patch("nanovllm_selector.port.explore.tv_acceptance.measure", return_value=tv) as measure:
            report = self.runtime.evaluate(source)
        measure.assert_called_once_with(self.runtime, source, holdout=False, policy=policy)
        self.assertTrue(report["ok"])
        self.assertFalse(report["exact_diagnostic"]["ok"])
        self.assertNotIn("error", report)
        self.assertEqual(report["criterion"], "matched_tv_v2")

    def test_exact_pass_cannot_hide_tv_coverage_failure(self):
        self.runtime.__dict__["acceptance_protocol"] = {"checkpoint_sha256": "weights"}
        exact = dict(ok=True, stage="compare", candidate_sha256="candidate", checkpoint_sha256="weights")
        tv = dict(ok=False, outcome="candidate_failed", candidate_sha256="candidate", quality_rank=[0, 0, 0],
                  error="应命中256，实际命中0")
        with patch.object(self.runtime, "evaluate_exact", return_value=exact), \
                patch("nanovllm_selector.port.explore.tv_acceptance.measure", return_value=tv):
            result = self.runtime.evaluate(self.root / "candidate.py", holdout=True)
        self.assertTrue(result["holdout"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], tv["error"])

    def test_trial_numeric_failure_keeps_hard_verdict_and_public_tv_feedback(self):
        policy = {"checkpoint_sha256": "weights"}
        self.runtime.__dict__["acceptance_protocol"] = policy
        exact = dict(ok=False, stage="trial", outcome="candidate_failed", error="decode_1 非有限",
                     candidate_sha256="candidate", checkpoint_sha256="weights",
                     invalid_scores={"reason": "nonfinite_logits", "row": "decode_1"})
        for outcome in ("passed", "reference_unreliable", "candidate_failed"):
            tv = dict(ok=outcome == "passed", outcome=outcome, quality_rank=[1, 1, 0],
                      scope="public", rows=[{"id": 0}], candidate_sha256="candidate", checkpoint_sha256="weights")
            with self.subTest(outcome=outcome), patch.object(self.runtime, "evaluate_exact", return_value=exact), \
                    patch("nanovllm_selector.port.explore.tv_acceptance.measure", return_value=tv):
                report = self.runtime.evaluate(self.root / "candidate.py")
                self.assertFalse(report["ok"])
                self.assertEqual((report["outcome"], report["stage"], report["error"]),
                                 ("candidate_failed", "trial", exact["error"]))
                self.assertIn("tv_report", report)
                self.assertEqual(report["tv_report"], tv)
                self.assertEqual(report["invalid_scores"], exact["invalid_scores"])
        for holdout, overrides in ((True, {}), (False, {"outcome": "evaluation_error"}),
                                   (False, {"invalid_scores": {}}), (False, {"stage": "runtime"})):
            with self.subTest(holdout=holdout, overrides=overrides), \
                    patch.object(self.runtime, "evaluate_exact", return_value={**exact, **overrides}), \
                    patch("nanovllm_selector.port.explore.tv_acceptance.measure") as measure:
                report = self.runtime.evaluate(self.root / "candidate.py", holdout=holdout)
                self.assertNotIn("tv_report", report)
                measure.assert_not_called()

    def test_tool_checks_session_protocol_before_first_worker(self):
        (self.out / "acceptance_protocol.json").write_text(json.dumps({"worker_source_sha256": "0" * 64}))
        with patch.object(self.module, "_bounded_command", return_value=(0, b"{}", b"")) as docker:
            report = self.runtime.call("read_code", {"target": "engine"})
        self.assertEqual(report["outcome"], "evaluation_error")
        self.assertIn("源码", report["error"])
        self.assertFalse((self.out / ".worker-source.sha256").exists())
        docker.assert_not_called()

    def test_workers_share_frozen_sources_and_restarted_runtime_detects_drift(self):
        # 在独立的小型工作树内改源码，观察真正传给 docker run 的只读挂载。
        repo = self.module.ROOT
        for base in ("nanovllm_selector/extract", "nanovllm_selector/port", "nanovllm_selector/port/explore",
                     "nano-vllm/nanovllm", "nano-vllm/nanovllm/engine", "nano-vllm/nanovllm/layers",
                     "nano-vllm/nanovllm/models", "nano-vllm/nanovllm/utils"):
            dest = self.root / base
            dest.mkdir(parents=True, exist_ok=True)
            for src in (repo / base).glob("*.py"):
                if not src.name.startswith("test_"):
                    shutil.copyfile(src, dest / src.name)
        (self.model / "model.safetensors").write_bytes(b"weights")
        selector = self.root / "nanovllm_selector"
        engine = self.root / "nano-vllm/nanovllm"
        (selector / "outputs").mkdir()
        (selector / "outputs/attempt_1.py").touch()
        (selector / "port/explore/tv_holdout.jsonl.gz").touch()
        (engine / "outputs").mkdir()
        (engine / "outputs/attempt_1.py").touch()
        extension = engine / "layers/operators"
        extension.mkdir()
        layer = extension / "gated.py"
        layer.write_bytes(b"# new engine layer")
        hidden = (engine / "test_engine.py", extension / "attempt_9.py", selector / "port/explore/seed.py",
                  engine / "tests/nested.py", engine / "candidates/generated.py")
        for path in hidden:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        (extension / "linked.py").symlink_to(selector / "outputs/attempt_1.py")
        watched = ("port/explore/measurement.py", "engine/model_runner.py")
        before = [(root / path).read_bytes() for root, path in zip((selector, engine), watched)]
        seen = []

        def docker(cmd, *args, **kwargs):
            if cmd[:3] == ["docker", "image", "inspect"]:
                return 0, b"sha256:" + b"a" * 64, b""
            if cmd[:2] == ["docker", "run"]:
                mounts = {}
                for arg in cmd:
                    if arg.startswith("--mount="):
                        fields, = csv.reader([arg.removeprefix("--mount=")])
                        mount = dict(f.split("=", 1) for f in fields if "=" in f)
                        self.assertIn("readonly", fields)
                        mounts[mount["dst"]] = Path(mount["src"])
                roots = [mounts["/workspace/nanovllm_selector"], mounts["/workspace/nano-vllm/nanovllm"]]
                self.assertFalse((roots[0] / "extract").exists())
                self.assertFalse((roots[0] / "deprecated").exists())
                for root in roots:
                    self.assertFalse((root / "outputs").exists())
                    self.assertFalse(any(p.suffix != ".py" for p in root.rglob("*") if p.is_file()))
                self.assertEqual((roots[1] / "layers/operators/gated.py").read_bytes(), b"# new engine layer")
                self.assertFalse((roots[1] / "layers/operators/linked.py").exists())
                for path in hidden:
                    index = int(path.is_relative_to(engine))
                    self.assertFalse((roots[index] / path.relative_to((selector, engine)[index])).exists())
                seen.append([(root / path).read_bytes() for root, path in zip(roots, watched)])
            return 0, b'{"ok":false,"stage":"engine","error":"fixture"}', b""

        candidate = self.root / "candidate.py"
        candidate.write_bytes(b"class Candidate: pass")
        with patch.object(self.module, "ROOT", self.root), patch.object(self.module, "_bounded_command", docker):
            def restart():
                return self.module.DockerRuntime(self.model, self.out, image="local-worker", device="cpu")

            rt = restart()
            policy = rt.acceptance_protocol
            self.assertRegex(policy.get("worker_source_sha256", ""), r"^[0-9a-f]{64}$")
            self.assertEqual(restart().acceptance_protocol, policy)
            for path in hidden:
                path.write_bytes(b"# historical fixture")
            self.assertEqual(restart().acceptance_protocol, policy)
            layer.unlink()
            self.assertNotEqual(restart().acceptance_protocol, policy)
            layer.write_bytes(b"# new engine layer")
            (selector / watched[0]).write_bytes(b"# changed selector")
            self.assertNotEqual(restart().acceptance_protocol, policy)
            (selector / watched[0]).write_bytes(before[0])
            (engine / watched[1]).write_bytes(b"# changed engine")
            self.assertNotEqual(restart().acceptance_protocol, policy)
            (selector / watched[0]).write_bytes(b"# changed selector")
            with ThreadPoolExecutor(max_workers=2) as pool:
                tool = pool.submit(rt.call, "read_code", {"target": "engine"})
                exact = pool.submit(rt.evaluate_exact, candidate)
                tool.result()
                exact.result()
            self.assertEqual(seen, [before, before])
            # 独立调用旧工具接口时也不能在同一输出目录混用两套源码。
            stale = restart().call("read_code", {"target": "engine"})
            self.assertEqual(stale.get("outcome"), "evaluation_error")
            self.assertEqual(len(seen), 2)

    def test_explore_and_evaluate_record_and_reuse_the_resolved_image(self):
        image_id = "sha256:" + "a" * 64
        commands = []

        def docker(cmd, *args, **kwargs):
            commands.append(cmd)
            if cmd[:3] == ["docker", "image", "inspect"]:
                return 0, image_id.encode(), b""
            if cmd[:3] == ["docker", "exec", "-i"]:
                return 1, b'{"ok":false,"stage":"engine","error":"test"}', b""
            return 0, b"", b""

        candidate = self.root / "candidate.py"
        candidate.write_text("class Test: pass\n")
        with patch.object(self.module, "_bounded_command", side_effect=docker):
            evidence = self.runtime.call("run_model", {"target": "hf", "prompt_ids": [1]})
            report = self.runtime.evaluate_exact(candidate)
        self.assertEqual(sum(c[:3] == ["docker", "image", "inspect"] for c in commands), 1)
        self.assertEqual([c[-2] for c in commands if c[:2] == ["docker", "run"]], [image_id] * 2)
        for reply in (evidence, report):
            self.assertEqual(reply["worker_image"], {"name": "local-worker", "id": image_id})

    def test_attention_choice_is_passed_to_each_worker(self):
        runtime = self.module.DockerRuntime(self.model, self.out, image="local-worker", device="cpu",
                                            hf_attention="eager")
        calls = []
        def docker(cmd, *args, **kwargs):
            calls.append(cmd)
            if cmd[:3] == ["docker", "image", "inspect"]:
                return 0, b"sha256:" + b"a" * 64, b""
            return 0, b'{"ok":true}', b""
        with patch.object(self.module, "_bounded_command", side_effect=docker):
            runtime.call("read_code", {"target": "hf", "view": "tree"})
        launch, = [cmd for cmd in calls if cmd[:2] == ["docker", "run"]]
        self.assertIn("--env=NANOVLLM_HF_ATTENTION=eager", launch)

    def test_archive_accepts_only_bounded_regular_files_under_fresh_root(self):
        def archive(members):
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as writer:
                for name, kind in members:
                    item = tarfile.TarInfo(name)
                    item.type = kind
                    item.size = 3 if item.isfile() else 0
                    writer.addfile(item, io.BytesIO(b"abc"))
            buf.seek(0)
            return buf

        dest = self.root / "received"
        self.module._receive_files(archive([("./a", tarfile.DIRTYPE),
                                            ("./a/b", tarfile.REGTYPE)]), dest)
        self.assertEqual((dest / "a/b").read_bytes(), b"abc")
        for i, members in enumerate([
            [("../other", tarfile.REGTYPE)], [("/other", tarfile.REGTYPE)],
            [("linked", tarfile.SYMTYPE)], [("linked", tarfile.LNKTYPE)],
            [("pipe", tarfile.FIFOTYPE)], [("a/" * 32 + "b", tarfile.REGTYPE)],
            [("file", tarfile.REGTYPE), ("file", tarfile.REGTYPE)],
        ]):
            with self.subTest(members=members), self.assertRaises(ValueError):
                self.module._receive_files(archive(members), self.root / f"bad-{i}")
        with patch.object(self.module, "MAX_ARTIFACT_BYTES", 2), self.assertRaises(ValueError):
            self.module._receive_files(archive([("large", tarfile.REGTYPE)]), self.root / "large")
        with patch.object(self.module, "MAX_ENTRIES", 1), self.assertRaises(ValueError):
            self.module._receive_files(archive([("a", tarfile.REGTYPE), ("b", tarfile.REGTYPE)]),
                                       self.root / "many")

    def test_run_ids_and_read_only_history_survive_runtime_restart(self):
        requests = []

        def invoke(job, command, *, request=None, mounts=(), scratch=None, collect=None):
            requests.append((request, dict((dst, src) for src, dst in mounts), scratch))
            if collect:
                collect.mkdir()
                args = request["arguments"]
                (collect / "manifest.json").write_text(json.dumps(
                    {"run_id": args["run_id"], "provenance": {"target": args["target"]}}))
            return {"ok": True, "status": "ok"}

        with patch.object(self.module.DockerRuntime, "_invoke", side_effect=invoke):
            args = {"target": "hf", "prompt_ids": [1]}
            first = self.runtime.call("run_model", args)
            another = self.module.DockerRuntime(self.model, self.out, image="local-worker", device="cpu")
            second = another.call("run_model", {"target": "probe", "prompt_ids": [2], "probe": "pass"})
            observed = another.call("observe", {"run_id": first["run_id"]})
        self.assertTrue(observed["ok"])
        self.assertNotIn("run_id", args)
        self.assertNotEqual(first["run_id"], second["run_id"])
        for (payload, mounts, scratch), reply in zip(requests, (first, second)):
            self.assertEqual(payload["arguments"]["run_id"], reply["run_id"])
            self.assertEqual(scratch, "/runs/" + reply["run_id"])
            self.assertEqual(mounts["/runs"], self.out / "runs")
        self.assertIsNone(requests[-1][2])
        self.assertTrue((self.out / "runs" / first["run_id"] / "manifest.json").is_file())

    def test_probe_cannot_publish_with_hf_provenance_or_overwrite_an_existing_id(self):
        def mislabel(job, command, *, request, mounts, scratch, collect):
            collect.mkdir()
            (collect / "manifest.json").write_text(json.dumps(
                {"run_id": request["arguments"]["run_id"], "provenance": {"target": "hf"}}))
            return {"ok": True}

        with patch.object(self.runtime, "_invoke", side_effect=mislabel):
            result = self.runtime.call("run_model", {"target": "probe", "run_id": "hf-existing"})
        self.assertFalse(result["ok"])
        self.assertEqual(list((self.out / "runs").iterdir()), [])

    def test_run_model_explains_missing_invalid_and_incompatible_target(self):
        for fields, words in [
            ({}, ("缺少", "target", "hf", "probe")),
            ({"target": "other"}, ("target", "hf", "probe")),
            ({"target": "hf", "probe": "pass"}, ("target", "hf", "探针", "probe")),
        ]:
            args = dict(prompt_ids=[1], prompt_chunks=[1], watch=[], **fields)
            with self.subTest(fields=fields), patch.object(self.runtime, "_invoke") as invoke:
                result = self.runtime.call("run_model", args)
                self.assertFalse(result["ok"])
                for word in words:
                    self.assertIn(word, result["error"])
                invoke.assert_not_called()
                self.assertEqual(args, dict(prompt_ids=[1], prompt_chunks=[1], watch=[], **fields))

    def test_run_model_only_mounts_the_hosts_frozen_public_case_for_public_tokens(self):
        from .public_case import PublicCase

        case = PublicCase("公开的测量文本", (2, 4))
        seen = []

        def invoke(job, command, *, request, mounts, **options):
            paths = {dst: src for src, dst in mounts}
            extra = {dst: src for dst, src in paths.items() if dst != "/runs"}
            if extra:
                self.assertEqual(command[command.index("--public-case") + 1], "/public_case.json")
                path = extra["/public_case.json"]
                self.assertEqual(path.parent, job)
                self.assertEqual(path.stat().st_mode & 0o777, 0o444)
                self.assertEqual(path.read_bytes(), case.to_bytes())
            else:
                self.assertNotIn("--public-case", command)
            self.assertNotIn("--holdout", command)
            self.assertNotIn(case.text, json.dumps(request, ensure_ascii=False))
            seen.append(set(extra))
            return {"ok": False, "error": "测试到达 worker"}

        public = {"target": "hf", "public_prompt_length": 2}
        with patch.object(self.runtime, "_invoke", side_effect=invoke):
            self.runtime.call("run_model", public)
            self.runtime.public_case = case
            self.runtime.call("run_model", public)
            self.runtime.call("run_model", {"target": "probe", "public_prompt_length": 4, "probe": "pass"})
            self.runtime.call("run_model", {"target": "hf", "prompt_ids": [1]})
            self.runtime.call("observe", {"run_id": "previous"})
            (self.out / "public_case.json").write_bytes(case.to_bytes())
            self.runtime.public_case = None
            self.runtime.call("run_model", public)
        self.assertEqual(seen, [set(), {"/public_case.json"}, {"/public_case.json"}, set(), set(), {"/public_case.json"}])

    def test_completed_hf_calibration_mismatch_can_still_be_observed(self):
        def unreliable(job, command, *, request, mounts, scratch, collect):
            collect.mkdir()
            run_id = request["arguments"]["run_id"]
            (collect / "manifest.json").write_text(json.dumps(
                {"run_id": run_id, "provenance": {"target": "hf"}}))
            return {"ok": False, "status": "unreliable", "calibration": {"status": "mismatch"}}

        with patch.object(self.runtime, "_invoke", side_effect=unreliable):
            result = self.runtime.call("run_model", {"target": "hf", "prompt_ids": [1]})
        self.assertFalse(result["ok"])
        self.assertTrue((self.out / "runs" / result["run_id"] / "manifest.json").is_file())

    def test_run_mount_can_be_traversed_with_private_host_umask(self):
        def check(job, command, *, request, mounts):
            root = dict((dst, src) for src, dst in mounts)["/runs"]
            self.assertEqual(root.stat().st_mode & 0o005, 0o005)
            return {"status": "not_captured"}

        previous = os.umask(0o077)
        try:
            with patch.object(self.runtime, "_invoke", side_effect=check):
                self.runtime.call("observe", {"run_id": "absent"})
        finally:
            os.umask(previous)

    def test_candidate_is_snapshotted_and_only_engine_data_reaches_reference(self):
        candidate = self.root / "candidate.py"
        original = b"class TestForCausalLM: pass\n"
        candidate.write_bytes(original)
        (self.model / "model.safetensors").write_bytes(b"weights")
        digest = hashlib.sha256(original).hexdigest()
        commands = []
        capture = {}

        def invoke(job, command, *, request=None, mounts=(), scratch=None, collect=None):
            commands.append(command)
            mounts = {dst: src for src, dst in mounts}
            self.assertIn("--holdout", command)
            if "engine" in command:
                self.assertEqual(mounts["/candidate.py"].read_bytes(), original)
                self.assertEqual(scratch, "/trial")
                candidate.write_text("# 改动晚于快照\n")
                capture.update(capture_report(self.model, mounts["/candidate.py"], collect, True))
                return capture
            self.assertEqual(set(mounts), {"/trial"})
            trial = mounts["/trial"]
            self.assertEqual({p.name for p in trial.iterdir()}, {"engine.json", "engine.safetensors", "binding.json"})
            self.assertEqual(command[command.index("--binding") + 1], "/trial/binding.json")
            self.assertEqual(command[command.index("--candidate-sha256") + 1], digest)
            self.assertIsNone(scratch)
            binding = json.loads((trial / "binding.json").read_bytes())
            self.assertEqual(binding, {"version": 1, **{key: capture[key] for key in
                             ("candidate_sha256", "checkpoint_sha256", "holdout", "engine_json_sha256",
                              "logits_sha256")}})
            return {**capture, "ok": False, "stage": "compare", "outcome": "candidate_failed"}

        with patch.object(self.runtime, "_invoke", side_effect=invoke):
            report = self.runtime.evaluate_exact(candidate, holdout=True)
        self.assertEqual(len(commands), 2)
        self.assertEqual(report["candidate_sha256"], digest)
        self.assertEqual(report["stage"], "compare")
        self.assertFalse(report["ok"])

    def test_mismatched_engine_or_reference_is_an_evaluation_error(self):
        candidate = self.root / "candidate.py"
        candidate.write_text("pass")
        (self.model / "model.safetensors").write_bytes(b"weights")
        for phase, field in (
            ("engine", "checkpoint_sha256"), ("engine", "engine_json_sha256"), ("engine", "logits_sha256"),
            ("engine", "holdout"), ("reference", "checkpoint_sha256"), ("reference", "request_sha256"),
            ("reference", "candidate_sha256"), ("reference", "missing_candidate"),
        ):
            calls = []
            capture = {}

            def invoke(job, command, *, mounts, scratch=None, collect=None):
                role = "engine" if collect is not None else "reference"
                calls.append(role)
                if role == "engine":
                    capture.update(capture_report(self.model, mounts[0][0], collect, False))
                    reply = dict(capture)
                else:
                    reply = {**capture, "ok": True, "stage": "compare", "outcome": "passed"}
                if role == phase:
                    if field == "missing_candidate":
                        del reply["candidate_sha256"]
                    else:
                        reply[field] = True if field == "holdout" else "a" * 64
                return reply

            with self.subTest(phase=phase, field=field), patch.object(self.runtime, "_invoke", side_effect=invoke):
                report = self.runtime.evaluate_exact(candidate)
                self.assertEqual((report["ok"], report["outcome"]), (False, "evaluation_error"))
                self.assertEqual(calls, ["engine"] if phase == "engine" else ["engine", "reference"])
                if phase == "reference" and field == "candidate_sha256":
                    self.assertEqual(report["candidate_sha256"], "a" * 64)
                elif field == "missing_candidate":
                    self.assertNotIn("candidate_sha256", report)

    def test_concurrent_judges_keep_separate_candidate_and_holdout_bindings(self):
        (self.model / "model.safetensors").write_bytes(b"weights")
        both_engines = Barrier(2, timeout=10)
        candidates = [self.root / "a.py", self.root / "b.py"]
        for path in candidates:
            path.write_text(path.stem)

        def invoke(job, command, *, mounts, scratch=None, collect=None):
            holdout = "--holdout" in command
            if collect is not None:
                report = capture_report(self.model, mounts[0][0], collect, holdout)
                both_engines.wait()
                return report
            binding = json.loads((mounts[0][0] / "binding.json").read_bytes())
            request = b"holdout" if holdout else b"public"
            return {**binding, "ok": True, "stage": "compare", "outcome": "passed",
                    "request_sha256": hashlib.sha256(request).hexdigest()}

        with patch.object(self.runtime, "_invoke", side_effect=invoke), ThreadPoolExecutor(2) as pool:
            results = [pool.submit(self.runtime.evaluate_exact, path, holdout=bool(i)) for i, path in enumerate(candidates)]
            for i, (future, path) in enumerate(zip(results, candidates)):
                report = future.result()
                self.assertTrue(report["ok"], report)
                self.assertIs(report["holdout"], bool(i))
                self.assertEqual(report["candidate_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(list(self.out.iterdir()), [])

    def test_engine_must_identify_the_frozen_candidate_before_reference_runs(self):
        candidate = self.root / "candidate.py"
        candidate.write_text("pass")
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        for mode in ("missing", "other", "changed_snapshot", "engine_binding_file"):
            def capture(job, command, *, mounts, scratch=None, collect=None):
                self.assertIn("engine", command)
                collect.mkdir()
                (collect / "engine.json").write_bytes(b"{}")
                (collect / "engine.safetensors").write_bytes(b"rows")
                result = {"ok": True, "stage": "engine", "candidate_sha256": digest}
                if mode == "missing":
                    del result["candidate_sha256"]
                elif mode == "other":
                    result["candidate_sha256"] = "f" * 64
                elif mode == "changed_snapshot":
                    snapshot = dict((dst, src) for src, dst in mounts)["/candidate.py"]
                    snapshot.chmod(0o600)
                    snapshot.write_text("pass # changed")
                else:
                    (collect / "binding.json").write_text("{}")
                return result

            with self.subTest(mode=mode), patch.object(self.runtime, "_invoke", side_effect=capture):
                result = self.runtime.evaluate_exact(candidate)
                self.assertEqual((result["ok"], result["outcome"]), (False, "evaluation_error"))

    def test_host_rejects_linked_candidate_and_output_paths(self):
        source = self.root / "original.py"
        source.write_text("pass")
        candidate = self.root / "candidate.py"
        candidate.symlink_to(source)
        self.assertFalse(self.runtime.evaluate_exact(candidate)["ok"])
        candidate.unlink()
        os.link(source, candidate)
        self.assertFalse(self.runtime.evaluate_exact(candidate)["ok"])
        redirected = self.root / "redirected"
        redirected.symlink_to(self.out, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.module.DockerRuntime(self.model, redirected / "x", image="local-worker")
        with self.assertRaises(ValueError):
            self.module.DockerRuntime(self.model, self.model / "output", image="local-worker")
        self.assertFalse((self.model / "output").exists())

    def test_engine_input_errors_and_oversized_trial_do_not_reach_reference(self):
        candidate = self.root / "candidate.py"
        candidate.write_text("pass")
        failure = {"ok": False, "outcome": "evaluation_error", "stage": "input", "error": "无词表"}
        with patch.object(self.runtime, "_invoke", return_value=failure):
            result = self.runtime.evaluate_exact(candidate)
        self.assertEqual((result["stage"], result["outcome"]), ("input", "evaluation_error"))

        def oversized(job, command, *, mounts, scratch, collect):
            collect.mkdir()
            (collect / "engine.json").write_bytes(b"0" * 65537)
            (collect / "engine.safetensors").write_bytes(b"data")
            return {"ok": True, "stage": "engine", "candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest()}

        with patch.object(self.runtime, "_invoke", side_effect=oversized):
            result = self.runtime.evaluate_exact(candidate)
        self.assertFalse(result["ok"])
        self.assertIn("engine.json", result["error"])
        self.assertEqual(result.get("candidate_sha256"), hashlib.sha256(candidate.read_bytes()).hexdigest())

    def test_only_inductor_loading_triton_hip_driver_is_an_environment_error(self):
        candidate = self.root / "candidate.py"
        candidate.write_text("pass")
        installed = "hip_utils.cpython-312-x86_64-linux-gnu.so"
        driver = f"/tmp/triton/23TEXOBCVW353YGPBQ2CSVMWKSIYWL3HKWKGKUARCDWLFNLK6BAA/{installed}"
        observed = f"InductorError: ImportError: {driver}: failed to map segment from shared object"
        for error, outcome in (
            (observed + "\n\nSet TORCHDYNAMO_VERBOSE=1 for the internal stack trace", "evaluation_error"),
            ("Traceback (most recent call last):\n" + "torch._inductor.exc." + observed, "evaluation_error"),
            (observed.replace(driver, f"/candidate/{installed}"), "candidate_failed"),
            (observed.replace(installed, "candidate.so"), "candidate_failed"),
            (observed.replace("failed to map segment from shared object", "undefined symbol: op"),
             "candidate_failed"),
            ("InductorError: RuntimeError: shape mismatch", "candidate_failed"),
        ):
            with self.subTest(error=error), patch.object(self.runtime, "_invoke", return_value={
                    "ok": False, "stage": "engine", "error": error}):
                report = self.runtime.evaluate_exact(candidate)
                self.assertEqual((report["ok"], report["outcome"]), (False, outcome))
                self.assertEqual(report["error"], error)

    def test_diagnosis_uses_one_isolated_frozen_candidate_and_returns_only_diagnostics(self):
        candidate = self.root / "layer.py"
        candidate.write_bytes(b"# input")
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        first = {"engine_path": "decoder.aux", "kind": "shape_mismatch"}
        numeric = {"engine_path": "decoder.layers.3.mlp", "max_abs_diff": 0.125}

        def diagnose(job, command, *, mounts, reply_limit):
            self.assertEqual(len(mounts), 1)
            snapshot, destination = mounts[0]
            self.assertEqual((destination, command[-3:]), ("/candidate.py", ["/model", "/candidate.py", "76"]))
            self.assertEqual(reply_limit, 64 << 10)
            candidate.write_bytes(b"# later")
            self.assertEqual(snapshot.read_bytes(), b"# input")
            self.assertEqual(snapshot.stat().st_mode & 0o222, 0)
            return {"purpose": "prefill_diagnostic", "candidate_sha256": digest, "length": 76,
                    "compared": 27, "first_difference": first, "first_numeric_difference": numeric,
                    "logits": {"different_elements": 2},
                    "outcome": "passed", "ok": True}

        with patch.object(self.runtime, "_invoke", side_effect=diagnose) as worker:
            report = self.runtime.diagnose(candidate, length=76)
        self.assertEqual(worker.call_count, 1)
        self.assertEqual(report["candidate_sha256"], digest)
        self.assertEqual(report["first_difference"], first)
        self.assertEqual(report.get("first_numeric_difference"), numeric)
        self.assertFalse(report["trusted_for_acceptance"])
        self.assertNotIn("ok", report)
        self.assertNotIn("outcome", report)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_decode_diagnosis_binds_the_ordered_token_history_to_report(self):
        candidate = self.root / "layer.py"
        candidate.write_bytes(b"# candidate")
        base = {"purpose": "decode_diagnostic", "length": 65, "decode_ids": [4, 11],
                "candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(), "logits": {}}
        for history in ([4, 11], [11, 4]):
            with self.subTest(history=history), patch.object(self.runtime, "_invoke",
                    return_value={**base, "decode_ids": history}) as worker:
                report = self.runtime.diagnose(candidate, 65, decode_ids=[4, 11])
                self.assertEqual(json.loads(worker.call_args.args[1][-1]), [4, 11])
                self.assertEqual("error" in report, history != [4, 11])
                self.assertFalse(report["trusted_for_acceptance"])

    def test_diagnosis_rejects_excess_length_and_a_report_from_another_candidate(self):
        candidate = self.root / "layer.py"
        candidate.write_text("pass")
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        with patch.object(self.runtime, "_invoke") as worker:
            for length in (0, -1, 1025, True, "128"):
                with self.subTest(length=length):
                    report = self.runtime.diagnose(candidate, length)
                    self.assertIn("error", report)
                    self.assertEqual(report["candidate_sha256"], digest)
            worker.assert_not_called()
        for field, value in (("candidate_sha256", "b" * 64), ("length", 2), ("purpose", "verdict")):
            reply = {"purpose": "prefill_diagnostic", "length": 1, "candidate_sha256": digest, "logits": {}}
            reply[field] = value
            with self.subTest(field=field), patch.object(self.runtime, "_invoke", return_value=reply):
                report = self.runtime.diagnose(candidate, 1)
                self.assertIn("error", report)
                self.assertNotIn("logits", report)
                self.assertNotIn("outcome", report)
                self.assertEqual(report["candidate_sha256"], digest)

    def test_worker_failure_preserves_last_json_and_docker_diagnostics(self):
        mismatch = {"ok": False, "stage": "compare", "error": "逐项不相等"}
        out = ("preparing\n" + json.dumps(mismatch) + "\n").encode()
        self.assertEqual(self.module._last_json(1, out, b"warning"), mismatch)
        for rc, stdout, stderr, expected in [
            (125, b"", b"no such image", "no such image"),
            (1, b"loading\ninvalid", b"missing model", "missing model"),
            (1, b'{"ok":true}', b"killed", "killed"),
        ]:
            with self.subTest(rc=rc), self.assertRaisesRegex(RuntimeError, expected):
                self.module._last_json(rc, stdout, stderr)

    @unittest.skipUnless(os.environ.get("NANOVLLM_TEST_WORKER_IMAGE"), "需要本机 Docker worker 镜像")
    def test_private_compiler_caches_can_load_shared_libraries(self):
        self.runtime.image = os.environ["NANOVLLM_TEST_WORKER_IMAGE"]
        script = """
import ctypes, json, os, pathlib, shutil
assert os.statvfs("/tmp").f_flag & os.ST_NOEXEC
for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR"):
    directory = pathlib.Path(os.environ[key])
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / "library.so"
    shutil.copyfile(next(pathlib.Path("/usr/lib").glob("*/libm.so.6")), library)
    ctypes.CDLL(str(library))
print(json.dumps({"ok": True}))
"""
        with tempfile.TemporaryDirectory(dir=self.root) as job:
            result = self.runtime._invoke(Path(job), [self.module.PYTHON, "-B", "-c", script])
        self.assertTrue(result["ok"])

    @unittest.skipUnless(os.environ.get("NANOVLLM_TEST_WORKER_IMAGE"), "需要本机 Docker worker 镜像")
    def test_model_exposes_only_data_inside_the_private_container(self):
        self.runtime.image = os.environ["NANOVLLM_TEST_WORKER_IMAGE"]
        (self.model / ".env").write_text("fixture")
        (self.model / "config.json").chmod(0o600)
        (self.model / "candidate.py").write_text("# 测试模型目录里混放的候选\n")
        script = """
import json, os, pathlib, resource, socket, sys
p = pathlib.Path
assert (p("/model/config.json")).read_text() == "{}"
assert sorted(entry.name for entry in p("/model").iterdir()) == ["config.json"]
assert os.getuid() != 0 and set(n for _, n in socket.if_nameindex()) == {"lo"}
assert os.stat("/proc/self/ns/ipc").st_ino != int(sys.argv[1])
status = dict(line.split(":", 1) for line in p("/proc/self/status").read_text().splitlines() if ":" in line)
assert int(status["CapEff"], 16) == 0 and int(status["NoNewPrivs"]) == 1
assert resource.getrlimit(resource.RLIMIT_CORE) == (0, 0)
assert not any(p(n).exists() for n in ("/var/run/docker.sock", "/workspace/nanovllm_selector/.env", "/dev/kfd"))
assert not any(p("/workspace/nanovllm_selector", name).exists() for name in ("extract", "deprecated"))
for path in ("/model/config.json", "/workspace/nanovllm_selector/port/explore", "/workspace/nano-vllm/nanovllm"):
    assert os.statvfs(path).f_flag & os.ST_RDONLY
assert not list(p("/dev/dri").glob("renderD*"))
print(json.dumps({"ok": True}))
"""
        with socket.socket(socket.AF_UNIX) as sock, tempfile.TemporaryDirectory(dir=self.root) as job:
            sock.bind(str(self.model / "local.sock"))
            inode = str(os.stat("/proc/self/ns/ipc").st_ino)
            # 双阶段评测会从同一宿主任务目录启动第二个容器。
            for _ in range(2):
                result = self.runtime._invoke(Path(job), [self.module.PYTHON, "-B", "-c", script, inode])
                self.assertTrue(result["ok"])

    @unittest.skipUnless(os.environ.get("NANOVLLM_TEST_WORKER_IMAGE"), "需要本机 Docker worker 镜像")
    def test_timeout_removes_only_the_allocated_container(self):
        self.runtime.image = os.environ["NANOVLLM_TEST_WORKER_IMAGE"]
        self.runtime.timeout = 1.5
        invoke = self.module._bounded_command
        names = []

        def record(command, *args, **kwargs):
            if command[:2] == ["docker", "run"]:
                names.extend(arg.removeprefix("--name=") for arg in command if arg.startswith("--name="))
            return invoke(command, *args, **kwargs)

        with patch.object(self.module, "_bounded_command", side_effect=record):
            with tempfile.TemporaryDirectory(dir=self.root) as job, self.assertRaises(TimeoutError):
                self.runtime._invoke(Path(job), ["/bin/sleep", "15"])
        name, = names
        listing = subprocess.check_output(["docker", "ps", "-a", "--filter", f"name=^/{name}$", "-q"])
        self.assertEqual(listing.strip(), b"")


if __name__ == "__main__":
    unittest.main()
