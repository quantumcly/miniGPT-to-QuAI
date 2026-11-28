# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
import copy
import unittest
import torch
from model.model_quai import QuAIConfig,QuAIForCausalLM,MOEFeedForward
from trainer.moe_upgrade import (RouterLoadGuard,load_summary,collect_router_counts,collect_router_observations,
    router_observation_summary,collect_source_router_counts)

def tiny(k=1):
    return QuAIConfig(hidden_size=8,num_hidden_layers=2,intermediate_size=12,num_attention_heads=2,
        num_key_value_heads=1,head_dim=4,vocab_size=32,max_position_embeddings=32,attention_backend='math',
        use_moe=True,num_experts=8,num_experts_per_tok=k,moe_intermediate_size=12,router_balance_strategy='bias',
        router_aux_loss_coef=0.,norm_topk_prob=True,router_diagnostics=True)

class Top1LoadTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(17); torch.set_num_threads(1)

    def test_top1_true_gate_gradient_matches_finite_difference(self):
        layer=MOEFeedForward(tiny())
        with torch.no_grad(): layer.gate.weight.zero_(); layer.gate.weight[0].fill_(.2)
        x=torch.ones(1,1,8); layer(x).sum().backward(); derivative=float(layer.gate.weight.grad[0,0])
        with torch.no_grad():
            original=float(layer.gate.weight[0,0]); eps=.001
            layer.gate.weight[0,0]=original+eps; plus=float(layer(x).sum())
            layer.gate.weight[0,0]=original-eps; minus=float(layer(x).sum())
            layer.gate.weight[0,0]=original
        self.assertGreater(abs(derivative),1e-6)
        self.assertAlmostEqual(derivative,(plus-minus)/(2*eps),delta=2e-5)
        expected=layer.experts[0](x)*torch.sigmoid(layer.gate(x)[...,0:1])
        torch.testing.assert_close(layer(x),expected)

    def test_window_guard_catches_near_idle_without_zero_and_resumes(self):
        guard=RouterLoadGuard(window=2,warmup=2,consecutive=2)
        balanced=[[1000]*8 for _ in range(2)]
        skewed=[[7993,1,1,1,1,1,1,1] for _ in range(2)]
        for step in range(1,3): self.assertFalse(guard.observe(balanced,step)['stop_requested'])
        guard.observe(skewed,3); first=guard.observe(skewed,4)
        self.assertEqual(first['bad_streak'],1); self.assertFalse(first['stop_requested'])
        restored=RouterLoadGuard(window=2,warmup=2,consecutive=2,state=copy.deepcopy(guard.state_dict()))
        guard.observe(skewed,5); restored.observe(skewed,5)
        left=guard.observe(skewed,6); right=restored.observe(skewed,6)
        self.assertEqual(left,right); self.assertTrue(left['stop_requested'])
        self.assertTrue(all(sum(row)>0 and min(row)>0 for row in skewed))
        with self.assertRaises(ValueError): restored.observe(balanced,8)

    def test_padding_recompute_and_source_accounting(self):
        model=QuAIForCausalLM(tiny(2)); model.model.activation_checkpointing=True
        ids=torch.tensor([[1,3,4,5],[1,6,0,0]]); mask=ids.ne(0)
        labels=ids.clone(); labels[~mask]=-100
        result=model(ids,labels=labels,attention_mask=mask)
        counts=collect_router_counts(model)
        observations=collect_router_observations(model)
        grid=torch.tensor([[0,0,0,0],[1,1,1,1]])
        sources=collect_source_router_counts(model,grid,mask,2)
        result.loss.backward()
        self.assertEqual(sources.sum((1,2)).tolist(),[12,12])
        self.assertEqual(sources.sum(2).tolist(),[[8,4],[8,4]])
        summary=router_observation_summary(observations)
        self.assertTrue(all(x['valid_input_tokens']==6 for x in summary))
        self.assertTrue(all(0<=x['normalized_affinity_entropy']<=1.00001 for x in summary))
        self.assertTrue(all(abs(x['mean_selected_gate_mass']-1)<1e-6 for x in summary))
        self.assertTrue(all(int(x.sum())==12 for x in counts))

    def test_balanced_metrics(self):
        report=load_summary([[100]*8])[0]
        self.assertEqual(report['cv'],0.)
        self.assertAlmostEqual(report['normalized_entropy'],1.)
        self.assertAlmostEqual(report['effective_experts'],8.)
        self.assertEqual(report['min_share'],.125)

if __name__=='__main__': unittest.main()
