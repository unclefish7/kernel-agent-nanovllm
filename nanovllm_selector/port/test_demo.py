"""人工验收的词元历史与终端分数展示。"""

import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from nanovllm_selector.port import demo


class DemoTests(unittest.TestCase):
    def test_reference_follows_engine_tokens_when_free_generation_diverges(self):
        prompt = [7, 8, 9, 10]
        engine = {"prompt_ids": prompt, "token_ids": [1, 2], "scores": [torch.zeros(4)] * 2}
        batch = MagicMock()
        batch.input_ids = torch.tensor([prompt])
        batch.to.return_value = batch
        batch.keys.return_value = []
        tokenizer = MagicMock(return_value=batch)
        model = SimpleNamespace(device="cpu", generate=lambda **kw: torch.tensor([prompt + [3, 2]]))
        row = torch.ones(4)
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                patch.object(demo, "load_reference_model", return_value=model), \
                patch.object(demo, "reference_trace", return_value=([row], [2 * row])) as trace:
            result = demo.run_hf("model", "prompt", 2, engine=engine)
        self.assertEqual(result["token_ids"], [3, 2])
        self.assertEqual(trace.call_args.args[1:4], ([prompt], [0], [1]))
        self.assertEqual([x.tolist() for x in result["scores"]], [row.tolist(), (2 * row).tolist()])

    def test_same_top_token_with_different_logits_fails_strict_comparison(self):
        row = torch.tensor([0., 2., 1.])
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertFalse(demo.print_scores([row, row], [row, row + 1], exact=True))
            self.assertTrue(demo.print_scores([row], [row + 1], exact=False))
        for key in ("prefill", "decode 1", "cosine", "max_abs_diff", "引擎/HF", "1/2"):
            self.assertIn(key, out.getvalue())
