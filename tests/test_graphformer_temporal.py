import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls.config import DPLSConfig
from dpls.spatiotemporal_graphformer import SpatiotemporalGraphFormer


class TestGraphformerTemporal(unittest.TestCase):
    def test_shapes_with_different_t_and_n(self) -> None:
        for num_snapshots, num_nodes in [(3, 4), (6, 7)]:
            config = DPLSConfig(
                num_snapshots=num_snapshots,
                snapshot_feature_dim=3,
                node_feature_dim=5,
                hidden_dim=16,
                num_attention_heads=4,
            )
            graphformer = SpatiotemporalGraphFormer(config)
            snapshots = torch.randn(2, num_snapshots, num_nodes, 3)
            node_features = torch.randn(2, num_nodes, 5)
            observed_edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
            snapshot_mask = torch.ones(2, num_snapshots, num_nodes)
            node_embeddings, cascade_context = graphformer(
                snapshots=snapshots,
                node_features=node_features,
                observed_edge_index=observed_edge_index,
                snapshot_mask=snapshot_mask,
            )
            self.assertEqual(node_embeddings.shape, (2, num_nodes, 16))
            self.assertEqual(cascade_context.shape, (2, 16))

    def test_padding_does_not_change_valid_outputs(self) -> None:
        config = DPLSConfig(num_snapshots=5, snapshot_feature_dim=2, node_feature_dim=3, hidden_dim=16, num_attention_heads=4)
        graphformer = SpatiotemporalGraphFormer(config)
        graphformer.eval()
        snapshots = torch.randn(1, 5, 4, 2)
        node_features = torch.randn(1, 4, 3)
        observed_edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        snapshot_mask = torch.tensor(
            [[[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]]],
            dtype=torch.float32,
        )

        base_node_embeddings, base_context = graphformer(snapshots, node_features, observed_edge_index, snapshot_mask)
        padded_variant = snapshots.clone()
        padded_variant[:, 3:, :, :] = torch.randn_like(padded_variant[:, 3:, :, :]) * 100.0
        test_node_embeddings, test_context = graphformer(padded_variant, node_features, observed_edge_index, snapshot_mask)

        self.assertTrue(torch.allclose(base_node_embeddings, test_node_embeddings, atol=1e-5))
        self.assertTrue(torch.allclose(base_context, test_context, atol=1e-5))

    def test_causal_mask_blocks_future_information(self) -> None:
        config = DPLSConfig(num_snapshots=4, snapshot_feature_dim=2, node_feature_dim=2, hidden_dim=16, num_attention_heads=4)
        graphformer = SpatiotemporalGraphFormer(config)
        graphformer.eval()
        snapshots = torch.randn(1, 4, 3, 2)
        node_features = torch.randn(1, 3, 2)
        observed_edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
        snapshot_mask = torch.ones(1, 4, 3)

        _, _, hidden_a = graphformer(
            snapshots,
            node_features,
            observed_edge_index,
            snapshot_mask,
            return_sequence=True,
        )
        altered = snapshots.clone()
        altered[:, 3, :, :] = altered[:, 3, :, :] + 999.0
        _, _, hidden_b = graphformer(
            altered,
            node_features,
            observed_edge_index,
            snapshot_mask,
            return_sequence=True,
        )

        self.assertTrue(torch.allclose(hidden_a[:, :3, :, :], hidden_b[:, :3, :, :], atol=1e-5))

    def test_gradient_flows_to_graphformer(self) -> None:
        config = DPLSConfig(num_snapshots=4, snapshot_feature_dim=2, node_feature_dim=2, hidden_dim=16, num_attention_heads=4)
        graphformer = SpatiotemporalGraphFormer(config)
        snapshots = torch.randn(2, 4, 5, 2, requires_grad=True)
        node_features = torch.randn(2, 5, 2)
        observed_edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
        snapshot_mask = torch.ones(2, 4, 5)
        node_embeddings, cascade_context = graphformer(snapshots, node_features, observed_edge_index, snapshot_mask)
        loss = node_embeddings.sum() + cascade_context.sum()
        loss.backward()

        gradient_found = False
        for name, parameter in graphformer.named_parameters():
            if parameter.requires_grad and parameter.grad is not None:
                gradient_found = True
                break
        self.assertTrue(gradient_found)


if __name__ == "__main__":
    unittest.main()
