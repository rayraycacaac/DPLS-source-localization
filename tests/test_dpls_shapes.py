import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls import DPLSBatch, DPLSConfig, DPLSModel


class TestDPLSShapes(unittest.TestCase):
    def test_model_output_shapes(self) -> None:
        config = DPLSConfig(batch_size=2, hidden_dim=16, num_attention_heads=4)
        model = DPLSModel(config)
        batch = DPLSBatch(
            observed_edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long),
            snapshots=torch.zeros(2, config.num_snapshots, 5, config.snapshot_feature_dim),
            snapshot_mask=torch.ones(2, config.num_snapshots, 5),
            node_features=torch.zeros(2, 5, config.node_feature_dim),
            activation_times=torch.zeros(2, 5),
            source_labels=torch.zeros(2, 5),
            event_id=torch.tensor([0, 1]),
            cascade_id=torch.tensor([10, 11]),
            event_embedding=torch.zeros(2, config.event_embedding_dim),
            behavioral_profiles=torch.zeros(2, 5, config.behavioral_profile_dim),
            community_labels=torch.zeros(2, 5, config.community_label_dim),
            num_nodes=torch.tensor([5, 5]),
        )
        outputs = model(batch)
        self.assertEqual(outputs["logits"].shape, (2, 5))
        self.assertEqual(outputs["probabilities"].shape, (2, 5))
        self.assertEqual(outputs["propensity_scores"].shape, (2, 5))
        self.assertEqual(outputs["node_embeddings"].shape, (2, 5, config.hidden_dim))
        self.assertEqual(outputs["cascade_context"].shape, (2, config.hidden_dim))
        self.assertEqual(outputs["beta_aff"].shape, (2,))
        self.assertEqual(outputs["beta_cross"].shape, (2,))
        self.assertEqual(outputs["aff_candidate_count"].shape, (2,))
        self.assertEqual(outputs["cross_candidate_count"].shape, (2,))


if __name__ == "__main__":
    unittest.main()
