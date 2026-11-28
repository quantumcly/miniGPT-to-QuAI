# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
"""Raw-token objectives, complete coverage and actual optimizer/RNG recovery."""
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
import datasets
import numpy as np
import torch
from transformers import AutoTokenizer
from dataset.pretrain_corpus import TokenCorpus, write_corpus
from model.model_quai import QuAIConfig, QuAIForCausalLM
from scripts.prepare_pretrain_run import worked_example, split_for
from trainer.chat_training import save_policy, tokenizer_fingerprint
from trainer.pretrain_engine import main, learning_rate, process_lock

ROOT = Path(__file__).resolve().parents[1]


def equal(a, b):
    if isinstance(a, torch.Tensor): return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict): return set(a) == set(b) and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)): return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


class PretrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained(ROOT / "model", local_files_only=True)
        cls.fp = tokenizer_fingerprint(cls.tok)
        torch.set_num_threads(2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def config(self, dropout=0.):
        return QuAIConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, intermediate_size=64, max_position_embeddings=128,
            attention_backend="math", dropout=dropout, output_attention_gate="headwise")

    def cache(self, name="data", count=8):
        rows = [{"text": "文字" * (i + 1) + f"。答案是{i}。", "source": "fixture"} for i in range(count)]
        return write_corpus(rows, self.path / name, self.tok, 128, self.fp)

    def test_chunking_preserves_each_next_token_once_and_eos_only_at_document_end(self):
        texts = ["数字与文字。" * 21, "短句。"]
        report = write_corpus([{"text": x, "source": "natural"} for x in texts], self.path / "chunks", self.tok, 12, self.fp)
        corpus = TokenCorpus(self.path / "chunks", self.fp)
        for document, text in enumerate(texts):
            targets = []
            for i, row in enumerate(corpus.index):
                if row["document"] == document:
                    ids, labels = corpus[i]
                    self.assertEqual(int(labels[0]), -100)
                    targets.extend(labels[1:].tolist())
            expected = self.tok(text, add_special_tokens=False)["input_ids"] + [self.tok.eos_token_id]
            self.assertEqual(targets, expected)
        self.assertEqual(report["truncated_tokens"], 0)
        self.assertEqual(report["target_tokens"], sum(len(self.tok(x, add_special_tokens=False)["input_ids"]) + 1 for x in texts))
        corpus.close()

    def test_corrupt_cache_and_wrong_tokenizer_are_rejected(self):
        self.cache()
        with self.assertRaises(ValueError): TokenCorpus(self.path / "data", "wrong")
        p = self.path / "data/tokens.bin"
        raw = bytearray(p.read_bytes()); raw[3] ^= 1; p.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "cache changed"): TokenCorpus(self.path / "data", self.fp)

    def test_bucketed_order_is_reproducible_and_a_full_permutation(self):
        self.cache()
        c = TokenCorpus(self.path / "data", self.fp)
        a, b = c.order(42, 0, 4), c.order(42, 0, 4)
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(sorted(a.tolist()), list(range(len(c))))
        c.close()

    def test_token_weighted_partial_window_gradient_matches_single_batch(self):
        self.cache(count=3)
        c = TokenCorpus(self.path / "data", self.fp)
        model = QuAIForCausalLM(self.config()).train()
        other = copy.deepcopy(model)
        ids, labels = c.batch([0, 1, 2], self.tok.pad_token_id)
        model(ids, labels=labels).loss.backward()
        total = int((labels[:, 1:] != -100).sum())
        for i in range(3):
            x, y = c.batch([i], self.tok.pad_token_id)
            (other(x, labels=y).loss * int((y[:, 1:] != -100).sum()) / total).backward()
        for (name, a), (_, b) in zip(model.named_parameters(), other.named_parameters()):
            self.assertTrue(torch.allclose(a.grad, b.grad, atol=2e-6, rtol=2e-4), name)
        c.close()

    def train_args(self):
        self.cache("train")
        write_corpus([{"text": "独立验证文本。", "source": "validation"}], self.path / "val", self.tok, 128, self.fp)
        model = QuAIForCausalLM(self.config(.1))
        save_policy(model, self.tok, self.path / "init", "fixture")
        return ["--init", str(self.path / "init/model.pth"), "--corpus", str(self.path / "train"),
            "--validation-corpus", str(self.path / "val"), "--device", "cpu", "--precision", "float32",
            "--attention-backend", "math", "--deterministic", "--batch-size", "1", "--accumulation-steps", "2",
            "--epochs", "1", "--save-every", "1", "--audit-every", "1", "--bucket-size", "4"]

    def test_fp32_model_optimizer_all_rng_and_data_position_resume_exactly(self):
        args = self.train_args()
        with redirect_stdout(io.StringIO()):
            main(args + ["--output", str(self.path / "continuous"), "--max-updates", "3"])
            main(args + ["--output", str(self.path / "split"), "--max-updates", "2"])
            main(args + ["--output", str(self.path / "split"), "--max-updates", "3", "--resume"])
        a = torch.load(self.path / "continuous/training.pt", weights_only=True)
        b = torch.load(self.path / "split/training.pt", weights_only=True)
        for key in ["model", "optimizer", "scaler", "torch_rng", "python_rng", "numpy_rng", "visited", "epoch", "cursor", "step", "tokens_seen", "coverage"]:
            self.assertTrue(equal(a[key], b[key]), key)
        self.assertTrue(all(v.dtype == torch.float32 for v in b["model"].values()))
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "contract differs"):
            main(args + ["--output", str(self.path / "split"), "--max-updates", "4", "--resume", "--learning-rate", ".003"])

    def test_one_complete_epoch_has_exact_token_and_chunk_coverage(self):
        args = self.train_args()
        with redirect_stdout(io.StringIO()): main(args + ["--output", str(self.path / "complete")])
        result = json.loads((self.path / "complete/result.json").read_text())
        expected = json.loads((self.path / "train/manifest.json").read_text())
        self.assertEqual(result["target_tokens"], expected["target_tokens"])
        self.assertEqual(result["coverage"]["fixture"]["chunks"], expected["chunks"])
        self.assertTrue(result["all_chunks_once_per_epoch"])
        self.assertTrue(result["strict_export_finite"])

    def test_math_trace_carries_borrows_and_family_split(self):
        self.assertIn("57+28=85", worked_example(57, 28, "+"))
        self.assertIn("105-99=6", worked_example(105, 99, "-"))
        for a in range(10, 100, 7):
            for b in range(10, 100, 11):
                worked_example(a, b, "+")
                worked_example(max(a, b), min(a, b), "-")
                self.assertEqual(split_for(a, b, "+"), split_for(a + b, a, "-"))

    def test_token_clock_is_not_reset_by_a_partial_run(self):
        self.assertAlmostEqual(learning_rate(50, 100, .01, 0, .1), .0055)
        self.assertAlmostEqual(learning_rate(10, 100, .01, .2, .1), .005)
        self.assertAlmostEqual(learning_rate(100, 100, .01, .2, .1), .001)

    def test_second_writer_cannot_take_a_live_output_lock(self):
        with process_lock(self.path / "lock"):
            with self.assertRaises(OSError):
                with process_lock(self.path / "lock"): pass

    def test_numeric_prefix_does_not_hide_missing_eos_or_wrong_extra_text(self):
        from tools.evaluate_pretrain_run import score_completion
        self.assertTrue(score_completion("15", 15, True)["strict_answer_correct"])
        self.assertFalse(score_completion("15", 15, False)["strict_answer_correct"])
        extra = score_completion("15，然后8+7=16。", 15, True)
        self.assertTrue(extra["numeric_prefix_correct"])
        self.assertTrue(extra["has_extra_text"])
        self.assertFalse(extra["strict_answer_correct"])
        self.assertFalse(score_completion("15.5", 15, True)["numeric_prefix_correct"])


if __name__ == "__main__": unittest.main()
