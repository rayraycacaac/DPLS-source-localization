from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch


def dense_adj_to_edge_index(adjacency: torch.Tensor) -> torch.Tensor:
    if adjacency.dim() != 2:
        raise ValueError("adjacency must have shape [num_nodes, num_nodes]")
    edge_index = torch.nonzero(adjacency > 0, as_tuple=False).t().contiguous()
    if edge_index.numel() == 0:
        return torch.zeros((2, 0), dtype=torch.long, device=adjacency.device)
    return edge_index.long()


@dataclass
class DPLSBatch:
    observed_edge_index: torch.Tensor
    snapshots: torch.Tensor
    snapshot_mask: torch.Tensor
    node_features: torch.Tensor
    activation_times: torch.Tensor
    source_labels: torch.Tensor
    event_id: torch.Tensor
    cascade_id: torch.Tensor
    event_text: Optional[Any] = None
    event_embedding: Optional[torch.Tensor] = None
    behavioral_profiles: Optional[torch.Tensor] = None
    community_labels: Optional[torch.Tensor] = None
    num_nodes: Optional[torch.Tensor] = None

    def validate(self) -> None:
        # observed_edge_index: [2, num_edges]
        # snapshots: [batch_size, num_snapshots, num_nodes, snapshot_feature_dim]
        # snapshot_mask: [batch_size, num_snapshots, num_nodes]
        # node_features: [batch_size, num_nodes, node_feature_dim]
        # activation_times: [batch_size, num_nodes]
        # source_labels: [batch_size, num_nodes]
        # event_embedding: [batch_size, event_embedding_dim]
        if self.observed_edge_index.dim() != 2 or self.observed_edge_index.shape[0] != 2:
            raise ValueError("observed_edge_index must have shape [2, num_edges]")
        if self.snapshots.dim() != 4:
            raise ValueError("snapshots must have shape [batch_size, num_snapshots, num_nodes, snapshot_feature_dim]")
        if self.snapshot_mask.dim() != 3:
            raise ValueError("snapshot_mask must have shape [batch_size, num_snapshots, num_nodes]")
        if self.node_features.dim() != 3:
            raise ValueError("node_features must have shape [batch_size, num_nodes, node_feature_dim]")
        if self.activation_times.dim() != 2:
            raise ValueError("activation_times must have shape [batch_size, num_nodes]")
        if self.source_labels.dim() != 2:
            raise ValueError("source_labels must have shape [batch_size, num_nodes]")
        if self.event_embedding is None and self.event_text is None:
            raise ValueError("either event_embedding or event_text must be provided")

        batch_size = self.snapshots.shape[0]
        num_snapshots = self.snapshots.shape[1]
        num_nodes = self.snapshots.shape[2]

        if self.snapshot_mask.shape != (batch_size, num_snapshots, num_nodes):
            raise ValueError("snapshot_mask shape does not match snapshots")
        if self.node_features.shape[:2] != (batch_size, num_nodes):
            raise ValueError("node_features shape does not match snapshots")
        if self.activation_times.shape != (batch_size, num_nodes):
            raise ValueError("activation_times shape does not match snapshots")
        if self.source_labels.shape != (batch_size, num_nodes):
            raise ValueError("source_labels shape does not match snapshots")
        if self.event_id.shape[0] != batch_size:
            raise ValueError("event_id must have shape [batch_size]")
        if self.cascade_id.shape[0] != batch_size:
            raise ValueError("cascade_id must have shape [batch_size]")
        if self.event_embedding is not None and self.event_embedding.shape[0] != batch_size:
            raise ValueError("event_embedding must have shape [batch_size, event_embedding_dim]")
        if self.behavioral_profiles is not None and self.behavioral_profiles.shape[:2] != (batch_size, num_nodes):
            raise ValueError("behavioral_profiles shape must match [batch_size, num_nodes, behavioral_profile_dim]")
        if self.community_labels is not None and self.community_labels.shape[:2] != (batch_size, num_nodes):
            raise ValueError("community_labels shape must match [batch_size, num_nodes, community_label_dim]")
        if self.num_nodes is not None and self.num_nodes.shape[0] != batch_size:
            raise ValueError("num_nodes must have shape [batch_size]")


@dataclass
class DPLSOutputs:
    source_logits: torch.Tensor
    source_probabilities: torch.Tensor
    candidate_edge_index: torch.Tensor
    relation_scores: torch.Tensor
    propensity_scores: torch.Tensor
    node_embeddings: torch.Tensor
    cascade_context: torch.Tensor

    def validate(self, batch: DPLSBatch) -> None:
        batch.validate()
        batch_size, _, num_nodes, _ = batch.snapshots.shape
        if self.source_logits.shape != (batch_size, num_nodes):
            raise ValueError("source_logits must have shape [batch_size, num_nodes]")
        if self.source_probabilities.shape != (batch_size, num_nodes):
            raise ValueError("source_probabilities must have shape [batch_size, num_nodes]")
        if self.candidate_edge_index.dim() != 2 or self.candidate_edge_index.shape[0] != 2:
            raise ValueError("candidate_edge_index must have shape [2, num_candidate_edges]")
        if self.relation_scores.dim() != 1:
            raise ValueError("relation_scores must have shape [num_candidate_edges]")
        if self.propensity_scores.shape != (batch_size, num_nodes):
            raise ValueError("propensity_scores must have shape [batch_size, num_nodes]")
        if self.node_embeddings.shape[:2] != (batch_size, num_nodes):
            raise ValueError("node_embeddings must have shape [batch_size, num_nodes, hidden_dim]")
        if self.cascade_context.dim() != 2 or self.cascade_context.shape[0] != batch_size:
            raise ValueError("cascade_context must have shape [batch_size, hidden_dim]")
