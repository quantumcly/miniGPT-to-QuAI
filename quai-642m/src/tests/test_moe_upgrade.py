# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
"""MoE upcycling, routing, recomputation and optimizer recovery contracts."""
import copy
import unittest
import torch
from model.model_quai import QuAIConfig, QuAIForCausalLM, MOEFeedForward
from trainer.cpu_adamw import CPUAdamW
from trainer.moe_upgrade import upcycle_dense, parameter_report, collect_router_counts, update_router_bias


def tiny(**changes):
    settings = dict(hidden_size=32, num_hidden_layers=2, intermediate_size=48,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                    vocab_size=64, max_position_embeddings=64, attention_backend='math',
                    output_attention_gate='headwise')
    settings.update(changes)
    return QuAIConfig(**settings)


class MoEUpgradeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(5)

    def test_upcycled_function_and_shared_parameters_preserved(self):
        dense = QuAIForCausalLM(tiny()).eval()
        moe = upcycle_dense(dense, experts=8, top_k=2, expert_width=80).eval()
        ids = torch.randint(1, 64, (2, 9))
        with torch.no_grad():
            torch.testing.assert_close(dense(ids).logits, moe(ids).logits, atol=2e-6, rtol=2e-5)
        for name, value in dense.state_dict().items():
            if '.mlp.' not in name:
                self.assertTrue(torch.equal(value, moe.state_dict()[name]))
        self.assertIs(moe.model.embed_tokens.weight, moe.lm_head.weight)
        self.assertGreater(parameter_report(moe)['total_parameters'], parameter_report(dense)['total_parameters'])

    def test_dispatch_matches_dense_weighted_reference_and_excludes_padding(self):
        cfg = tiny(use_moe=True, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=48)
        layer = MOEFeedForward(cfg).train()
        x = torch.randn(2, 5, 32, requires_grad=True)
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]])
        result = layer(x, mask)
        scores = layer.gate(x.float()).softmax(-1)
        weights, index = scores.topk(2, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        expected = sum(expert(x) * ((index == i) * weights).sum(-1, keepdim=True) for i, expert in enumerate(layer.experts)) * mask[..., None]
        torch.testing.assert_close(result, expected)
        self.assertEqual(int(layer.last_router_counts.sum()), 7 * 2)
        load = torch.nn.functional.one_hot(index[mask.bool()], 8).float().mean((0, 1))
        expected_aux = (load * scores[mask.bool()].mean(0)).sum() * 8 * cfg.router_aux_loss_coef
        torch.testing.assert_close(layer.aux_loss, expected_aux)
        (result.square().mean() + layer.aux_loss).backward()
        self.assertGreater(layer.gate.weight.grad.abs().sum().item(), 0)
        self.assertGreater(x.grad[mask.bool()].abs().sum().item(), 0)

    def test_moe_checkpoint_logits_loss_and_all_gradients_match(self):
        plain = QuAIForCausalLM(tiny(use_moe=True, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=48)).train()
        recomputed = copy.deepcopy(plain)
        recomputed.model.activation_checkpointing = True
        ids = torch.randint(1, 64, (2, 9)); labels = ids.clone()
        for model in (plain, recomputed):
            output = model(ids, labels=labels)
            (output.loss + output.aux_loss).backward()
        torch.testing.assert_close(plain(ids).logits, recomputed(ids).logits)
        for (name, left), (_, right) in zip(plain.named_parameters(), recomputed.named_parameters()):
            if left.grad is None or right.grad is None:
                self.assertIs(left.grad, right.grad, name)
            else:
                torch.testing.assert_close(left.grad, right.grad, msg=name)

    def test_cpu_adamw_matches_torch_and_resumes(self):
        a = torch.nn.Parameter(torch.randn(7, 11)); b = torch.nn.Parameter(a.detach().clone())
        ours, native = CPUAdamW([a], lr=.002, weight_decay=.03), torch.optim.AdamW([b], lr=.002, weight_decay=.03, foreach=False)
        gradients = [torch.randn_like(a) for _ in range(5)]
        for gradient in gradients[:3]:
            a.grad, b.grad = gradient.clone(), gradient.clone()
            ours.step(); native.step()
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-6)
        clone = torch.nn.Parameter(a.detach().clone()); restored = CPUAdamW([clone])
        restored.load_state_dict(copy.deepcopy(ours.state_dict()))
        for gradient in gradients[3:]:
            a.grad, clone.grad = gradient.clone(), gradient.clone()
            ours.step(); restored.step()
        self.assertTrue(torch.equal(a, clone))
        self.assertTrue(all(value.device.type == 'cpu' and value.dtype == torch.float32 for state in restored.state.values() for key, value in state.items() if key != 'step'))
        with self.assertRaises(ValueError):
            restored.load_state_dict(native.state_dict())

    def test_invalid_experts_fail_early(self):
        with self.assertRaises(ValueError): tiny(use_moe=True, num_experts=8, num_experts_per_tok=9)
        with self.assertRaises(ValueError): tiny(use_moe=True, num_experts=1)

    def test_bias_changes_selection_but_not_mixture_weights(self):
        config = tiny(use_moe=True, num_experts=8, num_experts_per_tok=2,
                      moe_intermediate_size=48, router_balance_strategy='bias', router_aux_loss_coef=0.)
        layer = MOEFeedForward(config).train()
        layer.gate.weight.data.zero_()
        layer.router_bias[:2] = torch.tensor([2., 1.])
        x = torch.randn(2, 4, 32)
        actual = layer(x)
        expected = .5 * layer.experts[0](x) + .5 * layer.experts[1](x)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(layer.last_router_counts.tolist(), [8, 8, 0, 0, 0, 0, 0, 0])
        self.assertEqual(float(layer.aux_loss), 0.)

    def test_bias_update_is_outside_forward_and_persists(self):
        model = QuAIForCausalLM(tiny(use_moe=True, num_experts=8, num_experts_per_tok=2,
                    moe_intermediate_size=48, router_balance_strategy='bias', router_aux_loss_coef=0.))
        model.model.activation_checkpointing = True
        ids = torch.randint(1, 64, (2, 8))
        output = model(ids, labels=ids)
        counts = collect_router_counts(model)
        accumulated = collect_router_counts(model, [value.clone() for value in counts])
        for total, value in zip(accumulated, counts): self.assertTrue(torch.equal(total, 2 * value))
        output.loss.backward()
        self.assertTrue(all(torch.count_nonzero(layer.mlp.router_bias) == 0 for layer in model.model.layers))
        update_router_bias(model, accumulated)
        state = model.state_dict()
        restored = QuAIForCausalLM(model.config)
        restored.load_state_dict(state, strict=True)
        for before, after in zip(model.model.layers, restored.model.layers):
            self.assertTrue(torch.equal(before.mlp.router_bias, after.mlp.router_bias))
            self.assertAlmostEqual(float(before.mlp.router_bias.mean()), 0., places=7)


if __name__ == '__main__':
    unittest.main()
