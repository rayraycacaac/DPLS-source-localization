import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls.data_contracts import DPLSBatch


def sanitize_first_snapshot(batch: DPLSBatch) -> DPLSBatch:
    snapshots = batch.snapshots.clone()
    snapshots[:, 0] = 0
    return DPLSBatch(
        observed_edge_index=batch.observed_edge_index,
        snapshots=snapshots,
        snapshot_mask=batch.snapshot_mask,
        node_features=batch.node_features,
        activation_times=batch.activation_times,
        source_labels=batch.source_labels,
        event_id=batch.event_id,
        cascade_id=batch.cascade_id,
        event_text=batch.event_text,
        event_embedding=batch.event_embedding,
        behavioral_profiles=batch.behavioral_profiles,
        community_labels=batch.community_labels,
        num_nodes=batch.num_nodes,
    )


class TestLeakageSanitizer(unittest.TestCase):
    def test_sanitizer_clears_first_snapshot(self) -> None:
        batch = DPLSBatch(
            observed_edge_index=torch.tensor([[0], [1]], dtype=torch.long),
            snapshots=torch.ones(1, 5, 4, 1),
            snapshot_mask=torch.ones(1, 5, 4),
            node_features=torch.zeros(1, 4, 2),
            activation_times=torch.zeros(1, 4),
            source_labels=torch.zeros(1, 4),
            event_id=torch.tensor([0]),
            cascade_id=torch.tensor([0]),
            event_embedding=torch.zeros(1, 8),
            num_nodes=torch.tensor([4]),
        )
        sanitized = sanitize_first_snapshot(batch)
        self.assertTrue(torch.all(sanitized.snapshots[:, 0] == 0))
        self.assertTrue(torch.all(sanitized.snapshots[:, 1:] == 1))


if __name__ == "__main__":
    unittest.main()
