import unittest
import torch
from model.flash_backend import validate_right_padding


class FA4PaddingTests(unittest.TestCase):
    def test_right_padding_and_unpadded_cache(self):
        validate_right_padding(torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]]), 4, 4)
        validate_right_padding(torch.ones(2, 4), 1, 4)

    def test_other_masks_fail(self):
        for mask, q in [(torch.tensor([[0, 1, 1, 1]]), 4), (torch.tensor([[1, 0, 1, 0]]), 4),
                        (torch.tensor([[1, 1, 0, 0]]), 1), (torch.zeros(1, 4), 4),
                        (torch.tensor([[1, 2, 1, 1]]), 4)]:
            with self.assertRaises(ValueError):
                validate_right_padding(mask, q, 4)
