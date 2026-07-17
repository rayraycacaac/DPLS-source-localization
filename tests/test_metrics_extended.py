import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls.metrics import (
    all_pair_auc_ap,
    candidate_recall,
    saed,
    source_count_error,
)


class TestMetricsExtended(unittest.TestCase):
    def setUp(self) -> None:
        self.distance = torch.tensor(
            [
                [0.0, 1.0, 2.0, 3.0],
                [1.0, 0.0, 1.0, 2.0],
                [2.0, 1.0, 0.0, 1.0],
                [3.0, 2.0, 1.0, 0.0],
            ]
        )

    def test_saed_all_nodes_not_zero_unless_all_true(self) -> None:
        predicted = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
        true = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        self.assertGreater(saed(predicted, true, self.distance), 0.0)

    def test_saed_perfect_prediction_zero(self) -> None:
        predicted = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
        true = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
        self.assertEqual(saed(predicted, true, self.distance), 0.0)

    def test_saed_extra_false_positive_increases(self) -> None:
        perfect = saed(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), torch.tensor([[1.0, 0.0, 0.0, 0.0]]), self.distance)
        extra = saed(torch.tensor([[1.0, 0.0, 0.0, 1.0]]), torch.tensor([[1.0, 0.0, 0.0, 0.0]]), self.distance)
        self.assertGreater(extra, perfect)

    def test_source_count_error_correct(self) -> None:
        pred = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
        true = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        self.assertEqual(source_count_error(pred, true), 1.0)

    def test_candidate_recall_drops_when_true_edges_missing(self) -> None:
        true_edges = torch.tensor([[0, 1], [1, 2]])
        full_candidates = torch.tensor([[0, 1], [1, 2]])
        partial_candidates = torch.tensor([[0], [1]])
        self.assertEqual(candidate_recall(full_candidates, true_edges, directed=True), 1.0)
        self.assertLess(candidate_recall(partial_candidates, true_edges, directed=True), 1.0)

    def test_all_pair_ap_not_only_on_candidate_set(self) -> None:
        true_edges = torch.tensor([[0], [2]])
        candidate_edge_index = torch.tensor([[0], [1]])
        candidate_scores = torch.tensor([0.9])
        metrics = all_pair_auc_ap(
            num_nodes=3,
            candidate_edge_index=candidate_edge_index,
            candidate_scores=candidate_scores,
            true_edge_index=true_edges,
            directed=True,
        )
        self.assertLess(metrics["all_pair_ap"], 1.0)


if __name__ == "__main__":
    unittest.main()
