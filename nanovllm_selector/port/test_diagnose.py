"""单请求逐模块诊断的 CPU 测试。"""

import unittest

import torch
from torch import nn
from nanovllm_selector.port import diagnose as d


class Norm(nn.Module):
    def __init__(self, damage=False):
        super().__init__()
        self.damage = damage

    def forward(self, x, residual=None):
        if residual is None:
            return x * 2
        combined = x + residual
        return combined * 2, combined + int(self.damage)


class Block(nn.Module):
    def __init__(self, damage):
        super().__init__()
        self.ffn_norm = Norm(damage)

    def forward(self, hidden_states, residual=None):
        if residual is None:
            return self.ffn_norm(hidden_states) + hidden_states
        return self.ffn_norm(hidden_states, residual)


class Toy(nn.Module):
    def __init__(self, engine=False, damage=False):
        super().__init__()
        self.layers = nn.ModuleList([Block(damage)])
        self.engine = engine
        if engine:
            self.packed = nn.Linear(4, 5, bias=False)
        else:
            self.left = nn.Linear(4, 2, bias=False)
            self.right = nn.Linear(4, 3, bias=False)

    def forward(self, x):
        if self.engine:
            delta, residual = self.layers[0](x - 1, torch.ones_like(x))
            return self.packed(delta + residual)
        x = self.layers[0](x)
        return torch.cat([self.left(x), self.right(x)], dim=-1)


class TestDiagnosis(unittest.TestCase):
    def boundary_report(self, engine_primary, hf_tail, engine_tail):
        calls = []
        x = torch.arange(4, dtype=torch.float32).reshape(2, 2)

        def run(side, sink):
            calls.append(side)
            model = nn.Module()
            for name in ("start", "aux", "rejoin", "tail"):
                model.add_module(name, nn.Identity())
            def forward():
                hidden = model.start(x[None] if side == "hf" else x)
                model.aux(hidden if side == "hf" else engine_primary)
                model.rejoin(hidden)
                return model.tail(hf_tail[None] if side == "hf" else engine_tail)
            return d.trace(model, forward, side, sink)

        report = d.diagnose_runs(lambda sink: run("hf", sink), lambda sink: run("engine", sink), {})
        return report, calls

    def test_incompatible_input_then_first_comparable_numeric_difference(self):
        x = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        changed = torch.tensor([[0., 1.], [2.5, 3.]])
        for primary, kind in ((torch.arange(2), "shape_mismatch"), (x.long(), "dtype_mismatch")):
            with self.subTest(kind=kind):
                report, calls = self.boundary_report(primary, x, changed)
                first = report["first_difference"]
                self.assertEqual((first["engine_path"], first["engine_phase"], first.get("kind")),
                                 ("aux", "input", kind))
                self.assertEqual((first["engine_dtype"], first["hf_dtype"]), ("torch.int64", "torch.float32"))
                self.assertEqual(first["previous_match"], ["start", "output", "start"])
                numeric = report.get("first_numeric_difference")
                self.assertIsNotNone(numeric)
                self.assertEqual((numeric["engine_path"], numeric["engine_phase"], numeric["hf_path"],
                                  numeric["hf_phase"], numeric["call_index"]), ("tail", "input", "tail", "input", 0))
                self.assertEqual((numeric["engine_shape"], numeric["hf_shape"]), ([2, 2], [1, 2, 2]))
                self.assertEqual(numeric["previous_match"], ["rejoin", "output", "rejoin"])
                self.assertEqual((numeric["different_elements"], numeric["first_flat_index"],
                                  numeric["max_abs_diff"], numeric["engine_value"], numeric["hf_value"]),
                                 (1, 2, 0.5, 2.5, 2.0))
                self.assertEqual(calls, ["hf", "engine", "hf"])

    def test_matching_infinities_at_aligned_boundary_still_report_nonfinite(self):
        x = torch.tensor([[1., float("inf")]])
        report, _ = self.boundary_report(torch.arange(2), x, x)
        numeric = report.get("first_numeric_difference")
        self.assertIsNotNone(numeric)
        self.assertEqual((numeric["engine_path"], numeric["kind"]), ("tail", "nonfinite"))
        self.assertEqual((numeric["different_elements"], numeric["first_flat_index"]), (1, 1))
        self.assertIsNone(numeric["max_abs_diff"])

    def test_structural_difference_alone_has_no_numeric_boundary(self):
        x = torch.ones(2, 2)
        report, _ = self.boundary_report(torch.arange(2), x, x)
        self.assertEqual(report["first_difference"]["kind"], "shape_mismatch")
        self.assertIsNone(report.get("first_numeric_difference"))

    def test_numeric_statistics_preserve_integer_precision_and_imaginary_part(self):
        for ref, actual in ((torch.tensor([2**60]), torch.tensor([2**60 + 1])),
                            (torch.tensor([1+2j]), torch.tensor([1+3j]))):
            with self.subTest(dtype=ref.dtype):
                stats = d._delta(actual, ref[None])
                self.assertEqual((stats["different_elements"], stats["max_abs_diff"]), (1, 1))

    def test_head_projects_all_hf_positions_and_only_last_engine_position(self):
        class LastTokenHead(nn.Module):
            def forward(self, x):
                return x[-1:]

        x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        ref, engine = nn.Module(), nn.Module()
        ref.lm_head, engine.lm_head = nn.Identity(), LastTokenHead()
        report = d.diagnose_runs(lambda sink: d.trace(ref, lambda: ref.lm_head(x[None])[:, -1:], "hf", sink),
                                 lambda sink: d.trace(engine, lambda: engine.lm_head(x), "engine", sink), {})
        self.assertIsNone(report["first_difference"])
        self.assertEqual(report["logits"]["different_elements"], 0)

    def test_actual_execution_paths_packed_slices_and_fused_residual(self):
        x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        for damage in (None, "residual", "packed"):
            with self.subTest(damage=damage):
                ref, engine = Toy(), Toy(True, damage == "residual")
                with torch.no_grad():
                    ref.left.weight.fill_(1)
                    ref.right.weight.fill_(2)
                    engine.packed.weight.copy_(torch.cat([ref.left.weight, ref.right.weight]))
                    if damage == "packed":
                        engine.packed.weight[-1, 0] += 1
                report = d.diagnose_runs(lambda sink: d.trace(ref, lambda: ref(x[None]), "hf", sink),
                                         lambda sink: d.trace(engine, lambda: engine(x), "engine", sink),
                                         {"left": ("packed", 0), "right": ("packed", 1)})
                self.assertGreater(report["compared"], 5)
                bad = report["first_difference"]
                if damage is None:
                    self.assertIsNone(bad)
                elif damage == "residual":
                    self.assertEqual((bad["engine_path"], bad["hf_path"]), ("layers.0.ffn_norm", "layers.0.ffn_norm"))
                    self.assertEqual((bad["engine_phase"], bad["hf_phase"]), ("residual", "input"))
                    self.assertEqual(bad["max_abs_diff"], 1)
                    self.assertEqual(bad["engine_shape"], [3, 4])
                    self.assertEqual(bad["hf_shape"], [1, 3, 4])
                else:
                    self.assertEqual((bad["engine_path"], bad["hf_path"]), ("packed", "right"))
                    self.assertEqual(bad["engine_phase"], "output")
                    self.assertEqual(bad["max_abs_diff"], 24)
