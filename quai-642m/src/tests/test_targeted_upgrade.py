# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
"""Regression tests for task-focused targets and checkpoint-compatible attention."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import torch
from transformers import AutoTokenizer
from dataset.dialogue import encode_conversation
from model.model_quai import QuAIConfig, QuAIForCausalLM, causal_gqa
from trainer.attention_upgrade import enable_headwise_gate
from trainer.chat_training import load_policy, save_policy
from trainer.objective_audit import audit_objective
from scripts.prepare_arithmetic_curriculum import prepare, family

ROOT = Path(__file__).resolve().parents[1]


class TargetedUpgradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tokenizer = AutoTokenizer.from_pretrained(ROOT / "model", local_files_only=True)

    def config(self, **extra):
        return QuAIConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                              num_key_value_heads=2, head_dim=8, intermediate_size=64,
                              max_position_embeddings=256, attention_backend="math", **extra)

    def test_response_labels_exclude_empty_template_but_preserve_exact_eos(self):
        m = [{"role": "user", "content": "57+28？"}, {"role": "assistant", "content": "85"}]
        ids, labels = encode_conversation(self.tokenizer, m, 128, target_scope="response")
        legacy_ids, legacy = encode_conversation(self.tokenizer, m, 128)
        self.assertEqual(ids, legacy_ids)
        self.assertEqual(self.tokenizer.decode([x for x in labels if x != -100]), "85<|im_end|>")
        self.assertLess(sum(x != -100 for x in labels), sum(x != -100 for x in legacy))

    def test_response_multiturn_preserves_reasoning_and_masks_user_and_tool(self):
        m = [{"role": "user", "content": "PRIVATE_USER assistant 2+3"},
             {"role": "assistant", "content": "5", "reasoning_content": "2+3=5"},
             {"role": "user", "content": "4+4"}, {"role": "assistant", "content": "8"}]
        _, labels = encode_conversation(self.tokenizer, m, 256, target_scope="response")
        text = self.tokenizer.decode([x for x in labels if x != -100])
        self.assertIn("2+3=5", text)
        self.assertNotIn("PRIVATE_USER", text)
        self.assertEqual(labels.count(self.tokenizer.eos_token_id), 2)
        _, last = encode_conversation(self.tokenizer, m, 256, "last", "response")
        self.assertEqual(self.tokenizer.decode([x for x in last if x != -100]), "8<|im_end|>")

    def test_response_rejects_empty_targets_and_unknown_scope(self):
        for scope in ["response", "unknown"]:
            with self.assertRaises(ValueError):
                encode_conversation(self.tokenizer, [{"role": "user", "content": "x"},
                    {"role": "assistant", "content": ""}], 128, target_scope=scope)

    def test_gqa_math_matches_expanded_eager_outputs_and_gradients(self):
        torch.manual_seed(7)
        q = torch.randn(2, 4, 3, 8, requires_grad=True)
        k = torch.randn(2, 2, 7, 8, requires_grad=True)
        v = torch.randn(2, 2, 7, 8, requires_grad=True)
        mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0]])
        eager = causal_gqa(q, k, v, mask, backend="eager")
        math = causal_gqa(q, k, v, mask, backend="math")
        self.assertTrue(torch.allclose(eager, math, atol=1e-6, rtol=1e-5))
        a = torch.autograd.grad(eager.square().sum(), (q, k, v), retain_graph=True)
        b = torch.autograd.grad(math.square().sum(), (q, k, v))
        for x, y in zip(a, b):
            self.assertTrue(torch.allclose(x, y, atol=2e-6, rtol=2e-5))

    def test_cached_chunk_and_token_decode_match_full_forward(self):
        model = QuAIForCausalLM(self.config()).eval()
        ids = torch.tensor([[1, 32, 10, 35, 76, 88, 2]])
        with torch.no_grad():
            full = model(ids).logits
            prefix = model(ids[:, :3], use_cache=True)
            chunk = model(ids[:, 3:], past_key_values=prefix.past_key_values).logits
            token = model(ids[:, 3:4], past_key_values=prefix.past_key_values).logits
        self.assertTrue(torch.allclose(chunk, full[:, 3:], atol=1e-6, rtol=1e-5))
        self.assertTrue(torch.allclose(token, full[:, 3:4], atol=1e-6, rtol=1e-5))

    def test_causality_and_mask_shape_fail_fast(self):
        model = QuAIForCausalLM(self.config()).eval()
        a = torch.tensor([[1, 20, 30, 40]])
        b = a.clone(); b[0, -1] = 99
        self.assertTrue(torch.equal(model(a).logits[:, :-1], model(b).logits[:, :-1]))
        with self.assertRaises(ValueError):
            model(a, attention_mask=torch.ones(1, 3))

    def test_explicit_gate_migration_preserves_logits_and_legacy_tensors(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            original = QuAIForCausalLM(self.config()).eval()
            save_policy(original, self.tokenizer, p / "old", "sft")
            report = enable_headwise_gate(p / "old/model.pth", self.tokenizer, p / "gated")
            self.assertTrue(report["initial_logits_bit_equal_cpu_math"])
            new, _ = load_policy(p / "gated/model.pth", self.tokenizer)
            self.assertEqual(new.config.output_attention_gate, "headwise")
            for key, value in original.state_dict().items():
                self.assertTrue(torch.equal(value, new.state_dict()[key]), key)
            ids = torch.tensor([[1, 20, 30, 2]])
            new(ids, labels=ids).loss.backward()
            self.assertGreater(float(new.model.layers[0].self_attn.output_gate.weight.grad.abs().sum()), 0)
            state = new.state_dict(); state.pop("model.layers.0.self_attn.output_gate.weight")
            torch.save(state, p / "gated/model.pth")
            with self.assertRaises(RuntimeError):
                load_policy(p / "gated/model.pth", self.tokenizer)

    def test_objective_audit_uses_one_shift_and_separates_eos(self):
        logits = torch.zeros(1, 3, 8)
        logits[0, 0, 3] = 9; logits[0, 1, 2] = 9
        labels = torch.tensor([[-100, 3, 2]])
        result = audit_objective(logits, labels, 2)
        self.assertEqual(result["target_tokens"], 2)
        self.assertEqual(result["content_correct_tokens"], 1)
        self.assertEqual(result["eos_correct_tokens"], 1)
        self.assertLess(result["mean_loss"], .002)
        with self.assertRaises(ValueError):
            audit_objective(logits, labels[:, :2], 2)

    def test_bfloat16_forward_uses_an_explicit_float32_objective(self):
        model = QuAIForCausalLM(self.config()).eval()
        ids = torch.tensor([[1, 20, 30, 2]])
        labels = torch.tensor([[-100, -100, 30, 2]])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = model(ids, labels=labels)
        audit = audit_objective(output.logits, labels, 2)
        self.assertEqual(output.loss.dtype, torch.float32)
        self.assertAlmostEqual(float(output.loss.detach()), audit["mean_loss"], places=6)
        with self.assertRaises(ValueError):
            model(ids, labels=labels[:, :2])

    def test_curriculum_keeps_inverse_facts_and_wordings_out_of_other_splits(self):
        self.assertEqual(family(57, 28, "+"), family(85, 57, "-"))
        self.assertEqual(family(57, 28, "+"), family(28, 57, "+"))
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            report = prepare(p / "a", 16, 8, 8, 3)
            prepare(p / "b", 16, 8, 8, 3)
            for name in ["train.jsonl", "development.jsonl", "final.jsonl"]:
                self.assertEqual((p / "a" / name).read_bytes(), (p / "b" / name).read_bytes())
            sets = [{r["group_id"] for r in [json.loads(x) for x in (p / "a" / name).read_text(encoding="utf-8").splitlines()]}
                    for name in ["train.jsonl", "development.jsonl", "final.jsonl"]]
            self.assertTrue(sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2]))
            held = set(report["heldout_values"])
            for row in map(json.loads, (p / "a/train.jsonl").read_text(encoding="utf-8").splitlines()):
                q = row["arithmetic_fact"]
                self.assertFalse(held.intersection([q["a"], q["b"], q["answer"]]))
                self.assertEqual(int(row["conversations"][-1]["content"]), q["answer"])
            with self.assertRaises(ValueError):
                prepare(p / "a", 16, 8, 8, 3)

    def test_prior_reserved_fact_is_excluded_as_an_entire_inverse_family(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            prepare(p / "first", 16, 8, 8, 3)
            row = json.loads((p / "first/train.jsonl").read_text(encoding="utf-8").splitlines()[0])
            fact = row["arithmetic_fact"]
            holdout = p / "reserved.jsonl"
            holdout.write_text(json.dumps(fact) + "\n", encoding="utf-8")
            report = prepare(p / "protected", 16, 8, 8, 3, holdout_facts=[holdout])
            self.assertEqual(report["protected_prior_fact_families"], 1)
            forbidden = row["group_id"]
            for name in ["train.jsonl", "development.jsonl", "final.jsonl"]:
                for item in map(json.loads, (p / "protected" / name).read_text(encoding="utf-8").splitlines()):
                    self.assertNotEqual(item["group_id"], forbidden)

    def test_generalization_section_regression_cannot_hide_in_average(self):
        from copy import deepcopy
        from trainer.chat_evaluation import compare_reports
        baseline = {"protocol": {"version": 3}, "manifest": {"data_sha256": "a", "seed": 42},
                    "mean_turn_accuracy": .5, "all_turns_correct": .5, "mean_seconds": 1,
                    "by_category": {"add": {"accuracy": .5}},
                    "by_section": {"familiar": {"accuracy": .4}, "new_numbers": {"accuracy": .6}}}
        candidate = deepcopy(baseline)
        candidate["mean_turn_accuracy"] = .6
        candidate["by_section"]["familiar"]["accuracy"] = .8
        candidate["by_section"]["new_numbers"]["accuracy"] = .4
        result = compare_reports(baseline, candidate)
        self.assertFalse(result["passed"])
        self.assertAlmostEqual(result["section_deltas"]["new_numbers"], -.2)

    def test_lora_can_explicitly_train_new_output_gates_with_base_frozen(self):
        from trainer.chat_adapters import attach_lora, native_state_dict
        config = self.config()
        config.output_attention_gate = "headwise"
        model = QuAIForCausalLM(config)
        attach_lora(model, rank=2, alpha=4, train_output_gates=True)
        ids = torch.tensor([[1, 20, 30, 2]])
        model(ids, labels=ids).loss.backward()
        self.assertGreater(float(model.model.layers[0].self_attn.output_gate.weight.grad.abs().sum()), 0)
        for name, parameter in model.named_parameters():
            if "output_gate" not in name and "lora_" not in name:
                self.assertFalse(parameter.requires_grad, name)
        merged = QuAIForCausalLM(config)
        merged.load_state_dict(native_state_dict(model), strict=True)
        with self.assertRaises(ValueError):
            attach_lora(QuAIForCausalLM(self.config()), train_output_gates=True)

    def test_optional_fa4_fails_explicitly_for_unsupported_device_and_determinism(self):
        from model.flash_backend import fa4_attention
        q = torch.randn(1, 2, 3, 8)
        k = torch.randn(1, 1, 3, 8)
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            fa4_attention(q, k, k)
        was_deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            with self.assertRaisesRegex(ValueError, "not deterministic"):
                fa4_attention(q, k, k)
        finally:
            torch.use_deterministic_algorithms(was_deterministic)


if __name__ == "__main__":
    unittest.main()
