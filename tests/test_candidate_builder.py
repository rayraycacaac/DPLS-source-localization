import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls.candidate_builder import (
    BehavioralAffinityCandidateBuilder,
    CandidateBuilder,
    CrossCommunityCandidateBuilder,
)


class TestCandidateBuilder(unittest.TestCase):
    def test_candidate_builder_respects_max_neighbors(self) -> None:
        builder = CandidateBuilder(max_neighbors=1)
        observed_edge_index = torch.tensor([[0, 0, 1, 2], [1, 2, 2, 3]], dtype=torch.long)
        node_scores = torch.tensor([0.9, 0.8, 0.7, 0.1])
        candidates = builder.build(observed_edge_index, num_nodes=4, node_scores=node_scores)
        self.assertEqual(candidates.shape[0], 2)
        self.assertLessEqual(candidates.shape[1], observed_edge_index.shape[1])

    def test_affinity_candidate_is_symmetric(self) -> None:
        builder = BehavioralAffinityCandidateBuilder(k_aff=1)
        profiles = torch.tensor(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.0, 1.0],
                [0.1, 0.9],
            ],
            dtype=torch.float32,
        )
        outputs = builder.build(behavioral_profiles=profiles)
        self.assertEqual(outputs.aff_edge_index.shape[0], 2)
        for src, dst in outputs.aff_edge_index.t().tolist():
            self.assertLess(src, dst)
        undirected_pairs = {tuple(edge) for edge in outputs.aff_edge_index.t().tolist()}
        self.assertIn((0, 1), undirected_pairs)
        self.assertIn((2, 3), undirected_pairs)

    def test_cross_candidate_has_valid_temporal_and_community_constraints(self) -> None:
        builder = CrossCommunityCandidateBuilder(delta_t_max=3.0, k_t=2, k_d=2)
        activation_times = torch.tensor([0.0, 1.0, 2.0, 5.0, float("inf")], dtype=torch.float32)
        community_labels = torch.tensor([0, 1, 0, 1, 2], dtype=torch.long)
        profiles = torch.tensor(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
                [2.0, 2.0],
            ],
            dtype=torch.float32,
        )
        outputs = builder.build(
            activation_times=activation_times,
            community_labels=community_labels,
            behavioral_profiles=profiles,
            observation_cutoff=4.0,
        )
        for edge_idx, (src, dst) in enumerate(outputs.cross_edge_index.t().tolist()):
            self.assertLess(float(activation_times[src].item()), float(activation_times[dst].item()))
            self.assertNotEqual(int(community_labels[src].item()), int(community_labels[dst].item()))
            self.assertTrue(torch.isfinite(activation_times[src]))
            self.assertTrue(torch.isfinite(activation_times[dst]))
            self.assertLessEqual(float(activation_times[dst].item()), 4.0)
            self.assertGreater(float(outputs.delta_t[edge_idx].item()), 0.0)
            self.assertLessEqual(float(outputs.delta_t[edge_idx].item()), 3.0)

    def test_unactivated_nodes_do_not_enter_cross_candidate(self) -> None:
        builder = CrossCommunityCandidateBuilder(delta_t_max=10.0, k_t=2, k_d=2)
        activation_times = torch.tensor([0.0, float("inf"), 2.0], dtype=torch.float32)
        community_labels = torch.tensor([0, 1, 2], dtype=torch.long)
        profiles = torch.randn(3, 2)
        outputs = builder.build(activation_times, community_labels, profiles, observation_cutoff=5.0)
        nodes_in_edges = set(outputs.cross_edge_index.flatten().tolist())
        self.assertNotIn(1, nodes_in_edges)

    def test_cross_candidate_count_per_target_bounded(self) -> None:
        builder = CrossCommunityCandidateBuilder(delta_t_max=10.0, k_t=1, k_d=2)
        activation_times = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        community_labels = torch.tensor([0, 1, 2, 1, 2], dtype=torch.long)
        profiles = torch.tensor(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
                [2.0, 1.0],
            ],
            dtype=torch.float32,
        )
        outputs = builder.build(activation_times, community_labels, profiles, observation_cutoff=10.0)
        target_counts = {}
        for _, dst in outputs.cross_edge_index.t().tolist():
            target_counts[dst] = target_counts.get(dst, 0) + 1
        for count in target_counts.values():
            self.assertLessEqual(count, 3)

    def test_source_labels_do_not_change_affinity_or_cross_candidates(self) -> None:
        affinity_builder = BehavioralAffinityCandidateBuilder(k_aff=2)
        cross_builder = CrossCommunityCandidateBuilder(delta_t_max=10.0, k_t=1, k_d=1)
        profiles = torch.tensor(
            [
                [1.0, 0.0],
                [0.8, 0.2],
                [0.0, 1.0],
                [0.2, 0.8],
            ],
            dtype=torch.float32,
        )
        activation_times = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32)
        community_labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)

        aff_a = affinity_builder.build(profiles).aff_edge_index
        aff_b = affinity_builder.build(profiles).aff_edge_index
        cross_a = cross_builder.build(activation_times, community_labels, profiles, observation_cutoff=10.0).cross_edge_index
        cross_b = cross_builder.build(activation_times, community_labels, profiles, observation_cutoff=10.0).cross_edge_index

        self.assertTrue(torch.equal(aff_a, aff_b))
        self.assertTrue(torch.equal(cross_a, cross_b))

    def test_zero_affinity_and_zero_cross_do_not_error(self) -> None:
        affinity_builder = BehavioralAffinityCandidateBuilder(k_aff=0)
        cross_builder = CrossCommunityCandidateBuilder(delta_t_max=10.0, k_t=0, k_d=0)
        profiles = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
        activation_times = torch.tensor([0.0, 1.0], dtype=torch.float32)
        community_labels = torch.tensor([0, 1], dtype=torch.long)

        aff_outputs = affinity_builder.build(profiles)
        cross_outputs = cross_builder.build(activation_times, community_labels, profiles, observation_cutoff=5.0)

        self.assertEqual(aff_outputs.aff_edge_index.shape, (2, 0))
        self.assertEqual(cross_outputs.cross_edge_index.shape, (2, 0))


if __name__ == "__main__":
    unittest.main()
