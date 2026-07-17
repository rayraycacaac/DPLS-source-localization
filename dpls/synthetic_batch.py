from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from .data_contracts import DPLSBatch, dense_adj_to_edge_index


def load_synthetic_bundle(bundle_path: str) -> dict[str, Any]:
    path = Path(bundle_path)
    if path.suffix == ".pt":
        return torch.load(path, map_location="cpu")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_observed_edge_index(bundle: dict[str, Any], workspace_root: Path) -> torch.Tensor:
    topology = bundle["topology"]
    edge_path = workspace_root / topology["edge_path"]
    edges = []
    with edge_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().replace(",", " ").split()
            if len(parts) < 2:
                continue
            edges.append((int(parts[0]), int(parts[1])))
    if not edges:
        return torch.zeros((2, 0), dtype=torch.long)
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def cascade_to_batch(bundle: dict[str, Any], cascade: dict[str, Any], workspace_root: str = ".") -> DPLSBatch:
    root = Path(workspace_root).resolve()
    observed_edge_index = _load_observed_edge_index(bundle, root)
    num_nodes = int(bundle["topology"]["num_nodes"])
    snapshots = torch.tensor(cascade["snapshots"], dtype=torch.float32).unsqueeze(0)
    if snapshots.dim() == 3:
        snapshots = snapshots.unsqueeze(-1)
    snapshot_mask = torch.ones(snapshots.shape[0], snapshots.shape[1], snapshots.shape[2], dtype=torch.float32)
    behavioral_profiles = torch.tensor(
        next(f["behavioral_profiles"] for f in bundle["families"] if f["family_id"] == cascade["family_id"]),
        dtype=torch.float32,
    ).unsqueeze(0)
    community_labels = torch.tensor(
        next(f["community_labels"] for f in bundle["families"] if f["family_id"] == cascade["family_id"]),
        dtype=torch.float32,
    ).view(1, num_nodes, 1)
    source_labels = torch.zeros((1, num_nodes), dtype=torch.float32)
    source_labels[0, torch.tensor(cascade["source_nodes"], dtype=torch.long)] = 1.0
    event_text = next(f["topic_description"] for f in bundle["families"] if f["family_id"] == cascade["family_id"])
    event_embedding = torch.zeros((1, 8), dtype=torch.float32)
    activation_times = torch.tensor(cascade["activation_times"], dtype=torch.float32).unsqueeze(0)
    return DPLSBatch(
        observed_edge_index=observed_edge_index,
        snapshots=snapshots,
        snapshot_mask=snapshot_mask,
        node_features=behavioral_profiles[:, :, : behavioral_profiles.shape[-1]],
        activation_times=activation_times,
        source_labels=source_labels,
        event_id=torch.tensor([0], dtype=torch.long),
        cascade_id=torch.tensor([0], dtype=torch.long),
        event_text=[event_text],
        event_embedding=event_embedding,
        behavioral_profiles=behavioral_profiles,
        community_labels=community_labels,
        num_nodes=torch.tensor([num_nodes], dtype=torch.long),
    )
