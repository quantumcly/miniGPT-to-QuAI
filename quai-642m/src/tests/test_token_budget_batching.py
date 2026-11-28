import unittest
import numpy as np
import torch
import torch.nn.functional as F
from trainer.pretrain_engine import microbatches

class TokenBudgetTests(unittest.TestCase):
    def test_no_missing_chunks_and_bounded_padding_allocation(self):
        lengths=np.array([13,17,20,21,100,513,1024,70,80,85])
        indices=np.arange(len(lengths))
        batches=list(microbatches(indices,lengths,4,4096))
        self.assertEqual(np.concatenate(batches).tolist(),indices.tolist())
        self.assertTrue(all(len(batch)*max(lengths[batch])<=4096 for batch in batches))
        self.assertEqual([x.tolist() for x in microbatches(indices,lengths,4)],[[0,1,2,3],[4,5,6,7],[8,9]])

    def test_token_weighted_gradients_are_partition_independent(self):
        torch.manual_seed(17)
        inputs=[torch.randn(length,5) for length in [4,5,7,9,10,13]]
        targets=[torch.randint(0,3,(len(row),)) for row in inputs]
        model=torch.nn.Linear(5,3).double(); indices=np.arange(len(inputs)); lengths=np.array([len(x) for x in inputs])
        gradients=[]
        for budget in [0,24]:
            model.zero_grad(); total=sum(lengths)
            for batch in microbatches(indices,lengths,2,budget):
                x=torch.cat([inputs[i] for i in batch]).double(); y=torch.cat([targets[i] for i in batch])
                (F.cross_entropy(model(x),y,reduction='sum')/total).backward()
            gradients.append([p.grad.clone() for p in model.parameters()])
        for left,right in zip(*gradients): torch.testing.assert_close(left,right,atol=1e-12,rtol=1e-12)

    def test_oversized_chunk_fails(self):
        with self.assertRaises(ValueError): list(microbatches(np.array([0]),np.array([4097]),4,4096))
