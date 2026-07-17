import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls.config import DPLSConfig
from dpls.relation_encoder import AffinityRelationEncoder, CrossCommunityRelationEncoder


class TestRelationEncoder(unittest.TestCase):
    def test_low_budget_message_smaller_than_high_budget(self) -> None:
        config = DPLSConfig(hidden_dim=8, num_attention_heads=4)
        encoder = AffinityRelationEncoder(config)
        node_embeddings = torch.ones(1, 3, 8)
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        low = encoder(node_embeddings, edge_index, torch.tensor([0.1, 0.1], dtype=torch.float32))
        high = encoder(node_embeddings, edge_index, torch.tensor([1.0, 1.0], dtype=torch.float32))
        self.assertLess(float(low.abs().mean().item()), float(high.abs().mean().item()))

    def test_cross_encoder_not_reverse_propagate(self) -> None:
        config = DPLSConfig(hidden_dim=4, num_attention_heads=4)
        encoder = CrossCommunityRelationEncoder(config)
        with torch.no_grad():
            encoder.phi.weight.copy_(torch.eye(4))
        node_embeddings = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]]], dtype=torch.float32)
        edge_index = torch.tensor([[0], [1]], dtype=torch.long)
        sampled = torch.tensor([1.0], dtype=torch.float32)
        out = encoder(node_embeddings, edge_index, sampled)
        self.assertTrue(torch.allclose(out[:, 0, :], torch.zeros_like(out[:, 0, :])))
        self.assertGreater(float(out[:, 1, :].abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
