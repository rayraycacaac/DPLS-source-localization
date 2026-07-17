import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm

from .config import DPLSConfig


def _empty_relation_output(node_embeddings: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(node_embeddings)


def _candidate_degrees(edge_index: torch.Tensor, num_nodes: int, directed: bool) -> tuple[torch.Tensor, torch.Tensor]:
    device = edge_index.device
    out_degree = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    in_degree = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    if edge_index.numel() == 0:
        return out_degree, in_degree
    ones = torch.ones(edge_index.shape[1], dtype=torch.float32, device=device)
    out_degree.scatter_add_(0, edge_index[0], ones)
    in_degree.scatter_add_(0, edge_index[1], ones)
    if not directed:
        undegree = out_degree + in_degree
        return undegree, undegree
    return out_degree, in_degree


class FixedCandidateNormalizedRelationEncoder(nn.Module):
    def __init__(self, config: DPLSConfig) -> None:
        super().__init__()
        self.hidden_dim = config.hidden_dim
        self.phi = spectral_norm(nn.Linear(config.hidden_dim, config.hidden_dim, bias=False))

    def _aggregate(
        self,
        node_embeddings: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weights: torch.Tensor,
        directed: bool,
    ) -> torch.Tensor:
        # node_embeddings: [batch_size, num_nodes, hidden_dim]
        # edge_index: [2, num_edges]
        # edge_weights: [num_edges]
        batch_size, num_nodes, hidden_dim = node_embeddings.shape
        if edge_index.numel() == 0:
            return _empty_relation_output(node_embeddings)

        transformed = self.phi(node_embeddings)
        out_degree, in_degree = _candidate_degrees(edge_index, num_nodes=num_nodes, directed=directed)
        src = edge_index[0]
        dst = edge_index[1]
        norm = torch.sqrt((1.0 + out_degree[src]) * (1.0 + in_degree[dst]))
        coeff = (edge_weights / norm).to(node_embeddings.dtype)

        output = torch.zeros_like(node_embeddings)
        source_messages = transformed[:, src, :] * coeff.view(1, -1, 1)
        for edge_id in range(edge_index.shape[1]):
            output[:, dst[edge_id], :] += source_messages[:, edge_id, :]
            if not directed:
                output[:, src[edge_id], :] += transformed[:, dst[edge_id], :] * coeff[edge_id]
        return output


class ObservedRelationEncoder(FixedCandidateNormalizedRelationEncoder):
    def forward(self, node_embeddings: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return _empty_relation_output(node_embeddings)
        edge_weights = torch.ones(edge_index.shape[1], device=node_embeddings.device, dtype=node_embeddings.dtype)
        return self._aggregate(node_embeddings, edge_index.to(node_embeddings.device), edge_weights, directed=False)


class AffinityRelationEncoder(FixedCandidateNormalizedRelationEncoder):
    def forward(
        self,
        node_embeddings: torch.Tensor,
        edge_index: torch.Tensor,
        sampled_adjacency: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return _empty_relation_output(node_embeddings)
        return self._aggregate(
            node_embeddings=node_embeddings,
            edge_index=edge_index.to(node_embeddings.device),
            edge_weights=sampled_adjacency.to(node_embeddings.device, dtype=node_embeddings.dtype),
            directed=False,
        )


class CrossCommunityRelationEncoder(FixedCandidateNormalizedRelationEncoder):
    def forward(
        self,
        node_embeddings: torch.Tensor,
        edge_index: torch.Tensor,
        sampled_adjacency: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return _empty_relation_output(node_embeddings)
        return self._aggregate(
            node_embeddings=node_embeddings,
            edge_index=edge_index.to(node_embeddings.device),
            edge_weights=sampled_adjacency.to(node_embeddings.device, dtype=node_embeddings.dtype),
            directed=True,
        )


class RelationEncoder(nn.Module):
    def __init__(self, config: DPLSConfig) -> None:
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(config.hidden_dim * 2, config.relation_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.relation_hidden_dim, 1),
        )

    def forward(self, node_embeddings: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # node_embeddings: [batch_size, num_nodes, hidden_dim]
        # edge_index: [2, num_edges]
        # return: [num_edges]
        if edge_index.numel() == 0:
            return torch.zeros((0,), dtype=node_embeddings.dtype, device=node_embeddings.device)
        src = node_embeddings[:, edge_index[0], :]
        dst = node_embeddings[:, edge_index[1], :]
        edge_feat = torch.cat((src, dst), dim=-1)
        edge_score = self.edge_mlp(edge_feat).mean(dim=0).squeeze(-1)
        return edge_score
