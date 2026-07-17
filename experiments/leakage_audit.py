import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls.data_contracts import DPLSBatch


def count_first_snapshot_hits(batch: DPLSBatch) -> int:
    batch.validate()
    first_snapshot = batch.snapshots[:, 0, :, 0]
    predicted_positive = (first_snapshot > 0).to(batch.source_labels.dtype)
    return int((predicted_positive * batch.source_labels).sum().item())


def main() -> None:
    batch = DPLSBatch(
        observed_edge_index=torch.zeros((2, 0), dtype=torch.long),
        snapshots=torch.zeros(1, 5, 4, 1),
        snapshot_mask=torch.ones(1, 5, 4),
        node_features=torch.zeros(1, 4, 2),
        activation_times=torch.zeros(1, 4),
        source_labels=torch.tensor([[1, 0, 1, 0]], dtype=torch.float32),
        event_id=torch.tensor([0]),
        cascade_id=torch.tensor([0]),
        event_embedding=torch.zeros(1, 8),
        num_nodes=torch.tensor([4]),
    )
    print({"first_snapshot_hits": count_first_snapshot_hits(batch)})


if __name__ == "__main__":
    main()
