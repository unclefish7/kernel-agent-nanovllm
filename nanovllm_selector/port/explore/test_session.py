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


TV_POLICY = {"criterion": "matched_tv_v2", "threshold": 0.01, "severe_threshold": 0.10,
             "samples": 100, "decode_steps": 16, "prefix_block_size": 256, "prefix_limitation": None,
             "public": "a" * 64, "holdout": "b" * 64, "checkpoint_sha256": "c" * 64,
             "worker_image_id": "sha256:" + "d" * 64}


def tv_cases(scope):
    return [dict(scope=scope, id=i, input_ids=[2, 3], forced_ids=[4] * 16, chunk_ends=[1, 2],
                 prefix_ids=[7] * 256, source_suffix_ids=[5]) for i in range(100)]


def tv_verdict(rank=(1, 1, 0), *, holdout=False, outcome="passed", test_prefix=True, prefix_issue=None, **details):
    ok = outcome == "passed"
    from .tv_acceptance import Acceptance

    scope = "holdout" if holdout else "public"
    table = {"scope": scope, "ok": ok, "outcome": outcome, "quality_rank": list(rank),
             "summary": {}, "rows": [], "first_exceedance": None,
             "first_severe": None, "replay": None}
    if ok:
        samples = Acceptance(scope, test_prefix=test_prefix)
        counts = {"full": round((2 * rank[1] - rank[0]) * 100), "chunk": round(rank[0] * 100), "prefix": 100}
        for case in tv_cases(scope):
            row = samples.record(case)
            if test_prefix:
                row["prefix_hit"] = 256
            for path in samples.paths:
                value = -rank[2] if case["id"] >= counts[path] or rank[0] == 1 else 0
                if path == "prefix" and prefix_issue and case["id"] == 0:
                    samples.issue(row, path, *prefix_issue)
                else:
                    samples.scores(row, path, [value] * 17)
        table = samples.finish()
    table.update(details)
    return {"criterion": "matched_tv_v2", "acceptance_protocol": TV_POLICY, "stage": "compare",
            "ok": ok, "outcome": outcome, "quality_rank": list(rank), "tv_report": table,
            "holdout": holdout, "exact_diagnostic": {"ok": False, "criterion": "exact", "stage": "compare"}}


class TVRuntime(Runtime):
    acceptance_protocol = TV_POLICY

    def evaluate(self, candidate, *, holdout=False):
        from .tv_acceptance import digest, freeze_inputs

        report = super().evaluate(candidate, holdout=holdout)
        source = hashlib.sha256(candidate.read_bytes()).hexdigest()
        report.setdefault("candidate_sha256", source)
        report.setdefault("holdout", holdout)
        report.setdefault("exact_diagnostic", {"stage": report["stage"], "ok": False})
        table = report.get("tv_report")
        if table is not None:
            scope = "holdout" if holdout else "public"
            policy = self.acceptance_protocol
            cases = tv_cases(scope)[:len(table.get("rows", []))]
            manifest = freeze_inputs(candidate.parent, scope, policy, cases) if len(cases) == 100 else None
            bindings = dict(input_manifest=manifest,
                            input_manifest_sha256=digest(cases), candidate_sha256=source,
                            checkpoint_sha256=policy["checkpoint_sha256"], worker_image_id=policy["worker_image_id"],
                            protocol_sha256=digest(policy), corpus_sha256=policy[scope],
                            total=policy["samples"], decode_steps=policy["decode_steps"],
                            threshold=policy["threshold"], severe_threshold=policy["severe_threshold"],
                            prefix_limitation=policy["prefix_limitation"])
            for name, value in bindings.items():
                table.setdefault(name, value)
            report.setdefault("checkpoint_sha256", policy["checkpoint_sha256"])
        return report

    def public_errors(self, candidate):
        raise AssertionError("正式 TV 报告已经包含公开误差")


class TVSessionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path(__file__).resolve().parents[3] / "tmp")
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "session"
        self.requests = []

    def chat(self, messages, tools):
        self.requests.append(messages)
        return {"role": "assistant", "content": CODE + f"# 第 {len(self.requests)} 份\n"}

    def session(self, runtime, attempts, *, turns=20, **kwargs):
        return run_session(messages=[], chat=self.chat, runtime=runtime, out_dir=self.out,
                           max_attempts=attempts, max_turns=turns, **kwargs)

    def test_best_public_rank_survives_tie_and_late_hard_failure(self):
        ranks = [(.40, .70, -.02), (.60, .70, -.09), (.60, .80, -.08),
                 (.60, .80, -.05), (.60, .80, -.05)]
        hard = {"path": "chunk", "error": "实际分段不符"}
        gap = {"id": 2, "error": "状态快照缺失"}
        runtime = TVRuntime([*(tv_verdict(r) for r in ranks),
                             tv_verdict(outcome="candidate_failed", first_hard_error=hard,
                                        first_reference_error=gap),
                             tv_verdict((.53, .55, -.07), holdout=True)])
        result = self.session(runtime, 6)
        self.assertTrue(result["ok"])
        winner = (self.out / "attempt_4.py").read_bytes()
        self.assertEqual(runtime.judged, [((self.out / f"attempt_{i}.py").read_bytes(), False)
                                         for i in range(1, 7)] + [(winner, True)])
        self.assertEqual((self.out / result["accepted_model"]).read_bytes(), winner)
        self.assertEqual(result["path"], "attempt_4.py")
        self.assertEqual(result["history"][-1]["first_hard_error"], hard)
        self.assertEqual(result["history"][-1]["first_reference_error"], gap)

    def test_only_zero_worst_tv_is_perfect_and_holdout_result_is_terminal(self):
        private = "独立样本的失败详情"
        runtime = TVRuntime([tv_verdict((1, 1, -.001)), tv_verdict(),
                             tv_verdict(holdout=True, outcome="candidate_failed", error=private)])
        result = self.session(runtime, 5)
        self.assertEqual([h for _, h in runtime.judged], [False, False, True])
        self.assertFalse(result["ok"])
        self.assertEqual(result["stage"], "holdout")
        self.assertIn(private, (self.out / "attempt_2.holdout.json").read_text())
        self.assertFalse(self.session(runtime, 8, resume=True)["ok"])
        self.assertEqual(len(self.requests), 2)
        self.assertNotIn(private, str(self.requests))
        self.assertEqual(len(runtime.judged), 3)

    def test_turn_budget_freezes_earlier_eligible_candidate(self):
        runtime = TVRuntime([tv_verdict((0, 0, -.05)),
                             tv_verdict(outcome="candidate_failed", first_severe={"tv": .11}),
                             tv_verdict(holdout=True)])
        result = self.session(runtime, 5, turns=2)
        self.assertTrue(result["ok"])
        self.assertEqual(result["path"], "attempt_1.py")
        self.assertTrue(self.session(runtime, 7, turns=12, resume=True)["ok"])
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(len(runtime.judged), 3)

    def test_public_feedback_contains_full_tv_rows_replay_and_prefix_hits(self):
        from .tv_acceptance import digest

        cases = tv_cases("public")
        rows = [{"id": case["id"], "case_sha256": digest(case), "prefix_expected": 256,
                 "prefix_hit": 0, "tv": [0.0123456789] * 40} for case in cases]
        detail = {"rows": rows, "first_exceedance": {"tv": .02}, "first_severe": {"tv": .11},
                  "replay": cases[0], "first_hard_error": {"path": "prefix"},
                  "first_reference_error": {"id": 3}}
        runtime = TVRuntime([tv_verdict(outcome="candidate_failed", **detail),
                             tv_verdict(outcome="reference_unreliable", first_reference_error={"id": 9})])
        result = self.session(runtime, 3)
        self.assertFalse(result["ok"])
        self.assertEqual(result["outcome"], "reference_unreliable")
        self.assertEqual(result["history"][-1]["first_reference_error"], {"id": 9})
        self.assertEqual(len(self.requests), 2)
        table = json.loads(self.requests[1][-2]["content"].splitlines()[-1])
        for key, value in detail.items():
            self.assertEqual(table[key], value)
        self.assertFalse(list(self.out.glob("*.holdout.json")))

    def test_resume_binds_protocol_thresholds_capabilities_and_version(self):
        runtime = TVRuntime([tv_verdict(), tv_verdict(holdout=True)])
        self.assertTrue(self.session(runtime, 1)["ok"])
        for change in ({"threshold": .02}, {"severe_threshold": .11},
                       {"prefix_limitation": {"reason": "仅验基础能力"}}, {"criterion": "v2"}):
            runtime.acceptance_protocol = {**TV_POLICY, **change}
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "协议"):
                self.session(runtime, 3, resume=True)
        with self.assertRaisesRegex(ValueError, "协议"):
            self.session(Runtime([]), 3, resume=True)
        self.out = self.out.with_name("old")
        self.assertTrue(self.session(Runtime([{"ok": True}, {"ok": True}]), 1)["ok"])
        with self.assertRaisesRegex(ValueError, "协议"):
            self.session(TVRuntime([]), 3, resume=True)
        self.assertEqual(len(self.requests), 2)

    def test_refuses_foreign_reports_and_invalid_passing_rank(self):
        for i, fields in enumerate(({"criterion": "exact"},
                                    {"acceptance_protocol": {**TV_POLICY, "threshold": .5}},
                                    {"tv_report": {"scope": "holdout", "replay": "private sample"}},
                                    {"quality_rank": [True, 1, 0]}, {"quality_rank": None})):
            self.out = self.out.with_name(str(i))
            runtime = TVRuntime([{**tv_verdict(), **fields}])
            with self.subTest(fields=fields):
                result = self.session(runtime, 2)
                self.assertEqual(result["outcome"], "evaluation_error")
                self.assertEqual([h for _, h in runtime.judged], [False])
                self.assertNotIn("private sample", str(self.requests))

    def test_prompt_and_reports_use_the_frozen_policy_and_public_scope(self):
        policy = {**TV_POLICY, "threshold": .008, "holdout": "独立集内部标识"}
        for i, table in enumerate(({"protocol_sha256": "0" * 64}, {"corpus_sha256": "独立集内部标识"})):
            self.out = self.out.with_name(str(i))
            policy["public"] = "公开集标识"
            report = tv_verdict(**table)
            report["acceptance_protocol"] = policy
            runtime = TVRuntime([report, {**tv_verdict(holdout=True), "acceptance_protocol": policy}])
            runtime.acceptance_protocol = policy
            with self.subTest(table=table):
                result = self.session(runtime, 1)
                self.assertEqual(result["outcome"], "evaluation_error")
                self.assertIn("0.008", str(self.requests[-1]))
                self.assertNotIn(policy["holdout"], str(self.requests[-1]))

    def test_saved_tv_report_requires_candidate_binding_before_replay(self):
        runtime = TVRuntime([tv_verdict(), tv_verdict(holdout=True)])
        self.assertTrue(self.session(runtime, 1)["ok"])
        saved = self.out / "attempt_1.holdout.json"
        report = json.loads(saved.read_text())
        del report["candidate_sha256"]
        saved.write_text(json.dumps(report))
        result = self.session(runtime, 2, resume=True)
        self.assertEqual(result["outcome"], "evaluation_error")
        self.assertFalse(result["ok"])
        self.assertEqual(len(runtime.judged), 2)

    def test_early_engine_failure_returns_error_without_a_tv_table(self):
        early = {"criterion": "matched_tv_v2", "acceptance_protocol": TV_POLICY,
                 "ok": False, "outcome": "candidate_failed", "stage": "engine", "error": "未装载词表权重"}
        runtime = TVRuntime([early, tv_verdict(), tv_verdict(holdout=True)])
        self.assertTrue(self.session(runtime, 2)["ok"])
        self.assertIn(early["error"], self.requests[1][-2]["content"])

    def test_saved_compare_failure_requires_split_checkpoint_stage_and_table_provenance(self):
        for holdout in (False, True):
            self.out = self.out.with_name(str(holdout))
            failure = tv_verdict(holdout=holdout, outcome="candidate_failed")
            runtime = TVRuntime([tv_verdict(), failure] if holdout else [failure])
            self.assertEqual(self.session(runtime, 1)["outcome"], "candidate_failed")
            path = self.out / ("attempt_1.holdout.json" if holdout else "attempt_1.report.json")
            original = path.read_bytes()
            damage = [(None, "holdout", None), (None, "checkpoint_sha256", "e" * 64),
                      (None, "checkpoint_sha256", None), (None, "tv_report", None),
                      (None, "stage", "engine"), (None, "stage", "unknown"),
                      ("exact_diagnostic", "stage", "input"),
                      ("tv_report", "ok", None), ("tv_report", "outcome", None),
                      ("tv_report", "candidate_sha256", None), ("tv_report", "checkpoint_sha256", None),
                      ("tv_report", "protocol_sha256", None), ("tv_report", "corpus_sha256", None),
                      ("tv_report", "worker_image_id", "foreign"), ("tv_report", "scope", None),
                      ("tv_report", "input_manifest", "foreign.inputs.json"),
                      ("tv_report", "replay", tv_cases("public" if holdout else "holdout")[0])]
            requests = len(self.requests)
            for parent, key, value in damage:
                with self.subTest(holdout=holdout, parent=parent, key=key, value=str(value)[:20]):
                    report = json.loads(original)
                    part = report if parent is None else report[parent]
                    if value is None:
                        del part[key]
                    else:
                        part[key] = value
                    path.write_text(json.dumps(report))
                    result = self.session(runtime, 1, resume=True)
                    self.assertEqual(result["outcome"], "evaluation_error")
                    self.assertEqual(json.loads(path.read_bytes()), report)
            self.assertEqual(len(self.requests), requests)
            self.assertEqual([h for _, h in runtime.judged], [False, True] if holdout else [False])

    def test_early_failure_cannot_borrow_a_checkpoint_phase_or_split(self):
        for i, changes in enumerate(({"checkpoint_sha256": "wrong"}, {"stage": "invented"},
                                     {"stage": "trial"}, {"outcome": "reference_unreliable"},
                                     {"exact_diagnostic": {"ok": False, "stage": "input"}})):
            with self.subTest(changes=changes):
                self.out = self.out.with_name(str(i))
                early = {"criterion": "matched_tv_v2", "acceptance_protocol": TV_POLICY,
                         "ok": False, "stage": "engine", "outcome": "candidate_failed",
                         "exact_diagnostic": {"ok": False, "stage": "engine"}, **changes}
                self.assertEqual(self.session(TVRuntime([early]), 1)["outcome"], "evaluation_error")

    def test_fresh_failure_cannot_be_stamped_as_the_current_candidate_or_split(self):
        early = {"criterion": "matched_tv_v2", "acceptance_protocol": TV_POLICY, "stage": "engine",
                 "ok": False, "outcome": "candidate_failed", "holdout": False,
                 "exact_diagnostic": {"ok": False, "stage": "engine"}}
        for key in ("candidate_sha256", "holdout", "class"):
            self.out = self.out.with_name(key)
            source = CODE + f"# 第 {len(self.requests) + 1} 份\n"
            report = {**early, "candidate_sha256": hashlib.sha256(source.encode()).hexdigest()}
            if key == "class":
                del report["exact_diagnostic"]
                report.update(stage="class", error="虚构的语法错误")
            else:
                del report[key]
            runtime = Runtime([report])
            runtime.acceptance_protocol = TV_POLICY
            with self.subTest(key=key):
                result = self.session(runtime, 1)
                self.assertEqual(result["outcome"], "evaluation_error")
                self.assertEqual(self.session(runtime, 2, resume=True)["outcome"], "evaluation_error")
                self.assertEqual(len(runtime.judged), 1)

    def test_public_trial_hard_failure_keeps_its_diagnostic_tv_on_resume(self):
        from .runtime import DockerRuntime

        checkpoint = self.out.parent / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text("{}")
        runtime = DockerRuntime(checkpoint, self.out, device="cpu", image="fixture")
        runtime.__dict__["acceptance_protocol"] = TV_POLICY
        hard = {"reason": "sampling_mismatch", "row": "decode_1"}

        def exact(candidate, *, holdout, cold_requests):
            self.assertTrue(cold_requests)
            trial = candidate.name == "attempt_1.py"
            fields = {"error": "采样交接失败", "invalid_scores": hard} if trial else {}
            return dict(ok=not trial, outcome="candidate_failed" if trial else "passed",
                        stage="trial" if trial else "compare", holdout=holdout,
                        checkpoint_sha256=TV_POLICY["checkpoint_sha256"],
                        candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(), **fields)

        def measure(rt, candidate, *, holdout, policy):
            return TVRuntime([tv_verdict(holdout=holdout)]).evaluate(candidate, holdout=holdout)["tv_report"]

        with (patch.object(runtime, "evaluate_exact", side_effect=exact) as judge,
              patch("nanovllm_selector.port.explore.tv_acceptance.measure", side_effect=measure)):
            result = self.session(runtime, 1)
            self.assertEqual((result["stage"], result["outcome"]), ("trial", "candidate_failed"))
            self.assertFalse((self.out / "holdout_selection.json").exists())
            path = self.out / "attempt_1.report.json"
            saved = path.read_bytes()
            for target, changes in ((None, {"invalid_scores": {}}), (None, {"holdout": True}),
                                    ("tv_report", {"outcome": "candidate_failed"}), ("tv_report", {"rows": []}),
                                    ("tv_report", {"ok": False, "outcome": "evaluation_error"}),
                                    ("tv_report", {"scope": "holdout"}), ("exact_diagnostic", {"ok": True})):
                with self.subTest(target=target, changes=changes):
                    report = json.loads(saved)
                    part = report if target is None else report[target]
                    part.update(changes)
                    path.write_text(json.dumps(report))
                    self.assertEqual(self.session(runtime, 1, resume=True)["outcome"], "evaluation_error")
            path.write_bytes(saved)
            result = self.session(runtime, 2, resume=True)
        self.assertTrue(result["ok"])
        self.assertEqual(result["path"], "attempt_2.py")
        feedback = self.requests[-1][-2]["content"]
        self.assertIn("采样交接失败", feedback)
        table = json.loads(feedback.splitlines()[-1])
        self.assertEqual((table["ok"], table["outcome"]), (True, "passed"))
        self.assertEqual(result["history"][0]["invalid_scores"], hard)
        self.assertEqual([call.kwargs["holdout"] for call in judge.call_args_list], [False, False, True])

    def test_passing_aggregates_cannot_hide_missing_or_invalid_rows_on_either_split(self):
        for i, damage in enumerate((lambda rows: rows.pop(), lambda rows: rows[1].update(id=0),
                                    lambda rows: rows[0]["tv"]["full"].pop(),
                                    lambda rows: rows[0]["tv"].update(chunk=[0] * 16 + [.1001]),
                                    lambda rows: rows[0]["tv"].update(chunk=[0] * 16 + [.025]),
                                    lambda rows: rows[0].update(prefix_expected=0, prefix_hit=0),
                                    lambda rows: rows[0].update(case_sha256="0" * 64))):
            for holdout in (False, True):
                self.out = self.out.with_name(f"{i}-{holdout}")
                report = tv_verdict(holdout=holdout)
                damage(report["tv_report"]["rows"])
                runtime = TVRuntime([tv_verdict(), report] if holdout else [report, tv_verdict(holdout=True)])
                with self.subTest(fault=i, holdout=holdout):
                    result = self.session(runtime, 1)
                    self.assertFalse(result["ok"])
                    self.assertEqual(result["outcome"], "evaluation_error")
                    self.assertFalse((self.out / "model.py").exists())

    def test_base_only_report_can_pass_only_with_frozen_capability_limitation(self):
        for required in (True, False):
            self.out = self.out.with_name(str(required))
            limitation = {"reason": "缺少快照", "evidence": "宿主检查", "checkpoint_sha256": "c" * 64}
            policy = {**TV_POLICY, "prefix_limitation": None if required else limitation}
            reports = [{**tv_verdict(holdout=h, test_prefix=False), "acceptance_protocol": policy}
                       for h in (False, True)]
            runtime = TVRuntime(reports)
            runtime.acceptance_protocol = policy
            self.assertEqual(self.session(runtime, 1)["ok"], not required)
            self.assertEqual([h for _, h in runtime.judged], [False] if required else [False, True])

    def test_separate_prefix_outcomes_survive_freeze_publish_and_resume(self):
        runtime = TVRuntime([tv_verdict(prefix_issue=("reference", "公开缺少快照")),
                             tv_verdict(holdout=True, prefix_issue=("candidate", "独立前缀输出非有限"))])
        result = self.session(runtime, 1)
        self.assertEqual(result["outcome"], "passed")
        self.assertEqual(result["history"][0]["prefix_certification"]["outcome"], "reference_unreliable")
        self.assertEqual(result["holdout_prefix_certification"]["outcome"], "candidate_failed")
        self.assertTrue((self.out / result["accepted_model"]).exists())
        self.assertTrue(self.session(runtime, 1, resume=True)["ok"])
        self.assertEqual([holdout for _, holdout in runtime.judged], [False, True])
        self.assertNotIn("独立前缀输出非有限", str(self.requests))
        saved = self.out / "attempt_1.holdout.json"
        report = json.loads(saved.read_bytes())
        report["tv_report"]["prefix_certification"]["outcome"] = "passed"
        saved.write_text(json.dumps(report))
        self.assertEqual(self.session(runtime, 1, resume=True)["outcome"], "evaluation_error")

    def test_later_reference_gap_preserves_complete_public_candidate(self):
        gap = {"path": "chunk", "error": "缺少同路径参照"}
        runtime = TVRuntime([tv_verdict((1, 1, -.005)),
                             tv_verdict(outcome="reference_unreliable", first_reference_error=gap),
                             tv_verdict(holdout=True)])
        result = self.session(runtime, 2)
        self.assertTrue(result["ok"])
        self.assertEqual(result["path"], "attempt_1.py")
        self.assertEqual(result["history"][-1]["first_reference_error"], gap)

    def test_tv_failure_replays_exact_decode_diagnosis_without_rerunning_it(self):
        failure = tv_verdict(outcome="candidate_failed", first_severe={"tv": .2})
        failure.update(exact_diagnostic={"ok": False, "criterion": "exact", "stage": "compare"},
                       lengths=[12], comparisons=[{"ok": True, "length": 12}],
                       generation_prefill={"ok": True}, cached_prefix_tokens=[0, 0],
                       decode={"items": [{"step": 1, "input_token": 7, "ok": True},
                                         {"step": 2, "input_token": 3, "ok": False}]})
        runtime = TVRuntime([failure])
        with patch.object(runtime, "diagnose", create=True, return_value={
            "purpose": "decode_diagnostic", "decode_ids": [7, 3], "length": 12,
            "first_difference": {"engine_path": "fixture.layers.1"}
        }) as diagnose:
            self.assertFalse(self.session(runtime, 1)["ok"])
            runtime.reports = iter([tv_verdict(), tv_verdict(holdout=True)])
            self.assertTrue(self.session(runtime, 2, resume=True)["ok"])
        diagnose.assert_called_once_with(self.out / "attempt_1.py", 12, decode_ids=[7, 3])
        feedback = self.requests[-1][-2]["content"]
        for term in ("exact", "TV", "fixture.layers.1"):
            self.assertIn(term, feedback)

    def test_interrupted_independent_call_cannot_be_retried_or_tuned_on_resume(self):
        class Interrupted(TVRuntime):
            def evaluate(self, candidate, *, holdout=False):
                if holdout:
                    self.judged.append((candidate.read_bytes(), True))
                    raise KeyboardInterrupt
                return super().evaluate(candidate, holdout=holdout)

        runtime = Interrupted([tv_verdict()])
        with self.assertRaises(KeyboardInterrupt):
            self.session(runtime, 2)
        result = self.session(runtime, 9, resume=True)
        self.assertFalse(result["ok"])
        self.assertEqual(result["outcome"], "evaluation_error")
        self.assertIn("独立", result["error"])
        self.assertEqual(len(self.requests), 1)
        self.assertEqual([h for _, h in runtime.judged], [False, True])

    def test_custom_case_binds_top_level_reference_identity_even_when_exact_failed(self):
        from .public_case import PublicCase

        case = PublicCase("公开样本", (2, 4))
        identity = dict(public_case_sha256=case.sha256, prompt_sha256=hashlib.sha256(case.text.encode()).hexdigest(),
                        lengths=[2, 4])
        runtime = TVRuntime([{**tv_verdict(), **identity}, tv_verdict(holdout=True)])
        runtime.public_case = case
        result = self.session(runtime, 1)
        self.assertTrue(result["ok"])
        self.assertEqual((self.out / "public_case.json").read_bytes(), case.to_bytes())
        path = self.out / "attempt_1.report.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "lengths": [2]}))
        self.assertEqual(self.session(runtime, 4, resume=True)["outcome"], "evaluation_error")
        self.assertEqual(len(runtime.judged), 2)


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
        from nanovllm_selector.deprecated.graph_port import iterate as graph_iterate
        from nanovllm_selector.port import iterate

        cases = [(True, None, "max"), (True, "off", None), (False, None, None),
                 (False, "off", None), (False, "max", "max")]
        for explore, effort, expected in cases:
            reply = completion({"role": "assistant", "content": CODE})
            with (
                self.subTest(explore=explore, effort=effort),
                TemporaryDirectory() as directory,
                patch.dict(os.environ, {"TEST_API_CREDENTIAL": "fixture"}),
                patch.object(iterate if explore else graph_iterate, "load_dotenv", return_value=[]),
                patch("nanovllm_selector.port.explore.session.initial_messages", return_value=[]),
                patch("nanovllm_selector.port.explore.runtime.DockerRuntime", return_value=Runtime([{"ok": True}] * 2)),
                patch.object(graph_iterate, "load_graph", return_value={}),
                patch.object(graph_iterate, "build_messages", return_value=[]),
                patch.object(graph_iterate, "subprocess_evaluate", return_value=lambda _: {"ok": True}),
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
