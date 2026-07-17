import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls.losses import soft_aed
from dpls.metrics import saed


class TestSAED(unittest.TestCase):
    def test_saed_outputs_scalar(self) -> None:
        scores = torch.tensor([[0.0, 1.0, 2.0]], dtype=torch.float32)
        activation_times = torch.tensor([[2.0, 1.0, 0.0]], dtype=torch.float32)
        predicted = torch.tensor([[0.0, 1.0, 1.0]], dtype=torch.float32)
        truth = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)
        distance = torch.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]], dtype=torch.float32)
        self.assertGreaterEqual(saed(predicted, truth, distance), 0.0)
        self.assertEqual(soft_aed(scores, activation_times).dim(), 0)


if __name__ == "__main__":
    unittest.main()
