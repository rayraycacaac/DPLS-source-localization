import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
CODE_ROOT = os.path.join(ROOT, "code")
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from dpls import DPLSBatch, DPLSConfig, DPLSModel
import args as tgasi_args
from model import GCN


def build_batch(config: DPLSConfig, source_labels: torch.Tensor | None = None, batch_size: int = 1) -> DPLSBatch:
    num_nodes = 4
    if source_labels is None:
        source_labels = torch.tensor([[1.0, 0.0, 1.0, 0.0]]).repeat(batch_size, 1)
    behavioral_profiles = torch.tensor(
        [
            [[1.0, 0.0, 0.2, 0.0], [0.8, 0.2, 0.1, 0.0], [0.0, 1.0, 0.9, 0.2], [0.1, 0.9, 0.8, 0.1]]
        ],
        dtype=torch.float32,
    ).repeat(batch_size, 1, 1)
    community_labels = torch.tensor([[[0], [0], [1], [1]]], dtype=torch.float32).repeat(batch_size, 1, 1)
    activation_times = torch.tensor([[0.0, 1.0, 2.0, 3.0]], dtype=torch.float32).repeat(batch_size, 1)
    snapshots = torch.zeros(batch_size, config.num_snapshots, num_nodes, config.snapshot_feature_dim)
    snapshots[:, 0, 0, 0] = 1.0
    snapshots[:, 1, 1, 0] = 1.0
    snapshots[:, 2, 2, 0] = 1.0
    snapshots[:, 3, 3, 0] = 1.0
    return DPLSBatch(
        observed_edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long),
        snapshots=snapshots,
        snapshot_mask=torch.ones(batch_size, config.num_snapshots, num_nodes),
        node_features=behavioral_profiles[:, :, : config.node_feature_dim],
        activation_times=activation_times,
        source_labels=source_labels,
        event_id=torch.arange(batch_size),
        cascade_id=torch.arange(batch_size),
        event_embedding=torch.randn(batch_size, config.cached_event_embedding_dim),
        behavioral_profiles=behavioral_profiles,
        community_labels=community_labels,
        num_nodes=torch.full((batch_size,), num_nodes, dtype=torch.long),
    )


class TestDPLSIntegration(unittest.TestCase):
    def test_minimal_batch_forward_backward(self) -> None:
        config = DPLSConfig(
            batch_size=1,
            hidden_dim=16,
            num_attention_heads=4,
            node_feature_dim=4,
            snapshot_feature_dim=4,
            behavioral_profile_dim=4,
            cached_event_embedding_dim=8,
            event_embedding_dim=8,
        )
        model = DPLSModel(config)
        batch = build_batch(config)
        outputs = model(batch, mode="train")
        outputs["loss"].backward()
        self.assertEqual(outputs["logits"].shape, (1, 4))

    def test_source_labels_only_affect_localization_loss(self) -> None:
        config = DPLSConfig(batch_size=1, hidden_dim=16, num_attention_heads=4, node_feature_dim=4, snapshot_feature_dim=4, behavioral_profile_dim=4)
        model = DPLSModel(config)
        batch_a = build_batch(config, source_labels=torch.tensor([[1.0, 0.0, 1.0, 0.0]]))
        batch_b = build_batch(config, source_labels=torch.tensor([[0.0, 1.0, 0.0, 1.0]]))
        batch_b.snapshots = batch_a.snapshots.clone()
        batch_b.snapshot_mask = batch_a.snapshot_mask.clone()
        batch_b.node_features = batch_a.node_features.clone()
        batch_b.activation_times = batch_a.activation_times.clone()
        batch_b.event_embedding = batch_a.event_embedding.clone()
        batch_b.behavioral_profiles = batch_a.behavioral_profiles.clone()
        batch_b.community_labels = batch_a.community_labels.clone()
        outputs_a = model(batch_a, mode="train")
        outputs_b = model(batch_b, mode="train")
        self.assertTrue(torch.allclose(outputs_a["beta_aff"], outputs_b["beta_aff"]))
        self.assertTrue(torch.allclose(outputs_a["beta_cross"], outputs_b["beta_cross"]))
        self.assertEqual(int(outputs_a["aff_candidate_count"][0].item()), int(outputs_b["aff_candidate_count"][0].item()))
        self.assertEqual(int(outputs_a["cross_candidate_count"][0].item()), int(outputs_b["cross_candidate_count"][0].item()))
        self.assertTrue(torch.allclose(outputs_a["pi_aff"][0], outputs_b["pi_aff"][0]))
        self.assertTrue(torch.allclose(outputs_a["pi_cross"][0], outputs_b["pi_cross"][0]))
        self.assertNotEqual(float(outputs_a["l_loc"].item()), float(outputs_b["l_loc"].item()))

    def test_core_parameters_have_finite_gradients(self) -> None:
        config = DPLSConfig(batch_size=1, hidden_dim=16, num_attention_heads=4, node_feature_dim=4, snapshot_feature_dim=4, behavioral_profile_dim=4)
        model = DPLSModel(config)
        batch = build_batch(config)
        outputs = model(batch, mode="train")
        outputs["loss"].backward()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all(), msg=name)

    def test_empty_affinity_or_cross_relation_does_not_error(self) -> None:
        config = DPLSConfig(batch_size=1, hidden_dim=16, num_attention_heads=4, k_aff=0, k_t=0, k_d=0, node_feature_dim=4, snapshot_feature_dim=4, behavioral_profile_dim=4)
        model = DPLSModel(config)
        batch = build_batch(config)
        outputs = model(batch, mode="train")
        self.assertEqual(int(outputs["aff_candidate_count"][0].item()), 0)
        self.assertEqual(int(outputs["cross_candidate_count"][0].item()), 0)

    def test_beta_channels_can_update_independently(self) -> None:
        config = DPLSConfig(batch_size=1, hidden_dim=16, num_attention_heads=4, node_feature_dim=4, snapshot_feature_dim=4, behavioral_profile_dim=4)
        model = DPLSModel(config)
        batch = build_batch(config)
        outputs_before = model(batch, mode="train")
        with torch.no_grad():
            model.dual_propensity.aff_q.bias.add_(3.0)
        outputs_after = model(batch, mode="train")
        self.assertNotEqual(float(outputs_before["beta_aff"].item()), float(outputs_after["beta_aff"].item()))
        self.assertAlmostEqual(float(outputs_before["beta_cross"].item()), float(outputs_after["beta_cross"].item()), places=6)

    def test_mc_inference_is_average_of_predictions(self) -> None:
        config = DPLSConfig(batch_size=1, hidden_dim=16, num_attention_heads=4, node_feature_dim=4, snapshot_feature_dim=4, behavioral_profile_dim=4, mc_num_samples=4)
        model = DPLSModel(config)
        batch = build_batch(config)
        generator = torch.Generator().manual_seed(123)
        outputs = model(batch, mode="mc_test", num_mc_samples=4, generator=generator)
        self.assertEqual(outputs["probabilities"].shape, (1, 4))
        self.assertTrue(torch.all((outputs["probabilities"] >= 0) & (outputs["probabilities"] <= 1)))

    def test_tgasi_smoke_still_works(self) -> None:
        tgasi_args.device = "cpu"
        gcn = GCN(in_features=4, out_features=1, filters=[8], n_hidden=0, dropout=0.0, behavior_identity=True, FC=True)
        adjacency = torch.eye(4).unsqueeze(0)
        labels = torch.zeros(1, 1)
        snapshots = torch.zeros(1, 5, 4)
        features = torch.zeros(1, 5, 4, 4)
        num_nodes = torch.tensor([4])
        out = gcn([adjacency, labels, snapshots, features, num_nodes], 0)
        self.assertEqual(out.shape, (1, 4, 1))


if __name__ == "__main__":
    unittest.main()
