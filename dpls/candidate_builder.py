from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


def _empty_edge_index(device: torch.device) -> torch.Tensor:
    return torch.zeros((2, 0), dtype=torch.long, device=device)


def _canonical_undirected(edge_index: torch.Tensor) -> torch.Tensor:
    if edge_index.numel() == 0:
        return edge_index.long()
    src = torch.minimum(edge_index[0], edge_index[1])
    dst = torch.maximum(edge_index[0], edge_index[1])
    normalized = torch.stack((src, dst), dim=0)
    keep = normalized[0] != normalized[1]
    normalized = normalized[:, keep]
    if normalized.numel() == 0:
        return _empty_edge_index(edge_index.device)
    unique_edges = torch.unique(normalized.t(), dim=0)
    order = torch.argsort(unique_edges[:, 0] * (int(unique_edges[:, 1].max().item()) + 1) + unique_edges[:, 1])
    return unique_edges[order].t().contiguous().long()


def _degree_from_edge_index(edge_index: torch.Tensor, num_nodes: int, directed: bool = False) -> torch.Tensor:
    degree = torch.zeros(num_nodes, dtype=torch.long, device=edge_index.device)
    if edge_index.numel() == 0:
        return degree
    degree.scatter_add_(0, edge_index[0], torch.ones(edge_index.shape[1], dtype=torch.long, device=edge_index.device))
    if not directed:
        degree.scatter_add_(0, edge_index[1], torch.ones(edge_index.shape[1], dtype=torch.long, device=edge_index.device))
    return degree


@dataclass
class AffinityCandidateOutputs:
    aff_edge_index: torch.Tensor
    aff_candidate_features: torch.Tensor
    aff_candidate_degree: torch.Tensor


@dataclass
class CrossCommunityCandidateOutputs:
    cross_edge_index: torch.Tensor
    delta_t: torch.Tensor
    cross_behavior_difference: torch.Tensor
    cross_candidate_degree: torch.Tensor


class CandidateBuilder:
    def __init__(self, max_neighbors: int = 8) -> None:
        self.max_neighbors = max_neighbors

    def build(
        self,
        observed_edge_index: torch.Tensor,
        num_nodes: int,
        node_scores: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if observed_edge_index.dim() != 2 or observed_edge_index.shape[0] != 2:
            raise ValueError("observed_edge_index must have shape [2, num_edges]")
        if observed_edge_index.numel() == 0:
            return _empty_edge_index(observed_edge_index.device)
        if node_scores is None:
            return observed_edge_index.long()

        keep_mask = torch.zeros(observed_edge_index.shape[1], dtype=torch.bool, device=observed_edge_index.device)
        degrees = torch.zeros(num_nodes, dtype=torch.long, device=observed_edge_index.device)
        src_nodes = observed_edge_index[0]
        dst_nodes = observed_edge_index[1]
        edge_priority = node_scores[src_nodes] + node_scores[dst_nodes]
        edge_order = torch.argsort(edge_priority, descending=True)

        for edge_idx in edge_order.tolist():
            src = int(src_nodes[edge_idx])
            dst = int(dst_nodes[edge_idx])
            if degrees[src] >= self.max_neighbors or degrees[dst] >= self.max_neighbors:
                continue
            keep_mask[edge_idx] = True
            degrees[src] += 1
            degrees[dst] += 1

        kept = observed_edge_index[:, keep_mask]
        if kept.numel() == 0:
            return observed_edge_index[:, : min(observed_edge_index.shape[1], self.max_neighbors)].long()
        return kept.long()


class BehavioralAffinityCandidateBuilder:
    def __init__(
        self,
        k_aff: int,
        similarity: str = "cosine",
        missing_value: float = 0.0,
        chunk_size: int = 512,
    ) -> None:
        self.k_aff = k_aff
        self.similarity = similarity
        self.missing_value = missing_value
        self.chunk_size = chunk_size

    def _prepare_profiles(self, behavioral_profiles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if behavioral_profiles.dim() != 2:
            raise ValueError("behavioral_profiles must have shape [num_nodes, behavioral_dim]")
        valid_mask = torch.isfinite(behavioral_profiles).all(dim=1)
        profiles = torch.nan_to_num(behavioral_profiles, nan=self.missing_value, posinf=self.missing_value, neginf=self.missing_value)
        return profiles, valid_mask

    def _chunked_topk(self, profiles: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        num_nodes = profiles.shape[0]
        device = profiles.device
        topk_indices = torch.full((num_nodes, 0), -1, dtype=torch.long, device=device)
        if self.k_aff <= 0 or num_nodes == 0:
            return topk_indices
        if self.similarity != "cosine":
            raise ValueError("only cosine similarity is supported")

        normalized = F.normalize(profiles, p=2, dim=1, eps=1e-12)
        topk_rows = []
        for start in range(0, num_nodes, self.chunk_size):
            end = min(start + self.chunk_size, num_nodes)
            sims = normalized[start:end] @ normalized.t()
            invalid_targets = ~valid_mask.unsqueeze(0).expand(end - start, -1)
            invalid_self = torch.zeros_like(sims, dtype=torch.bool)
            row_ids = torch.arange(start, end, device=device)
            invalid_self[torch.arange(end - start, device=device), row_ids] = True
            sims = sims.masked_fill(invalid_targets | invalid_self, float("-inf"))
            local_k = min(self.k_aff, max(num_nodes - 1, 0))
            if local_k == 0:
                topk_rows.append(torch.full((end - start, 0), -1, dtype=torch.long, device=device))
                continue
            indices = torch.topk(sims, k=local_k, dim=1).indices
            topk_rows.append(indices)
        topk_indices = torch.cat(topk_rows, dim=0)
        return topk_indices

    def build(
        self,
        behavioral_profiles: torch.Tensor,
        observed_edge_index: Optional[torch.Tensor] = None,
    ) -> AffinityCandidateOutputs:
        device = behavioral_profiles.device
        num_nodes = behavioral_profiles.shape[0]
        if self.k_aff <= 0 or num_nodes == 0:
            edge_index = _empty_edge_index(device)
            features = torch.zeros((0, 2), dtype=behavioral_profiles.dtype, device=device)
            degree = torch.zeros(num_nodes, dtype=torch.long, device=device)
            return AffinityCandidateOutputs(edge_index, features, degree)

        profiles, valid_mask = self._prepare_profiles(behavioral_profiles)
        topk_indices = self._chunked_topk(profiles, valid_mask)
        edge_pairs = []
        for node_index in range(num_nodes):
            if not valid_mask[node_index]:
                continue
            for neighbor in topk_indices[node_index].tolist():
                if neighbor < 0:
                    continue
                edge_pairs.append((node_index, neighbor))

        if observed_edge_index is not None and observed_edge_index.numel() > 0:
            for src, dst in observed_edge_index.t().tolist():
                edge_pairs.append((int(src), int(dst)))

        if not edge_pairs:
            edge_index = _empty_edge_index(device)
            features = torch.zeros((0, 2), dtype=behavioral_profiles.dtype, device=device)
            degree = torch.zeros(num_nodes, dtype=torch.long, device=device)
            return AffinityCandidateOutputs(edge_index, features, degree)

        edge_index = torch.tensor(edge_pairs, dtype=torch.long, device=device).t().contiguous()
        edge_index = _canonical_undirected(edge_index)
        degree = _degree_from_edge_index(edge_index, num_nodes=num_nodes, directed=False)

        src_profiles = profiles[edge_index[0]]
        dst_profiles = profiles[edge_index[1]]
        cosine = F.cosine_similarity(src_profiles, dst_profiles, dim=1, eps=1e-12).unsqueeze(1)
        l2_distance = torch.norm(src_profiles - dst_profiles, dim=1, p=2).unsqueeze(1)
        features = torch.cat((cosine, l2_distance), dim=1)
        return AffinityCandidateOutputs(edge_index, features, degree)


class CrossCommunityCandidateBuilder:
    def __init__(self, delta_t_max: float, k_t: int, k_d: int) -> None:
        self.delta_t_max = delta_t_max
        self.k_t = k_t
        self.k_d = k_d

    def build(
        self,
        activation_times: torch.Tensor,
        community_labels: torch.Tensor,
        behavioral_profiles: torch.Tensor,
        observation_cutoff: float,
    ) -> CrossCommunityCandidateOutputs:
        if activation_times.dim() != 1:
            raise ValueError("activation_times must have shape [num_nodes]")
        if community_labels.dim() != 1:
            raise ValueError("community_labels must have shape [num_nodes]")
        if behavioral_profiles.dim() != 2:
            raise ValueError("behavioral_profiles must have shape [num_nodes, behavioral_dim]")

        device = activation_times.device
        num_nodes = activation_times.shape[0]
        if self.k_t <= 0 and self.k_d <= 0:
            return CrossCommunityCandidateOutputs(
                cross_edge_index=_empty_edge_index(device),
                delta_t=torch.zeros((0,), dtype=activation_times.dtype, device=device),
                cross_behavior_difference=torch.zeros((0,), dtype=behavioral_profiles.dtype, device=device),
                cross_candidate_degree=torch.zeros(num_nodes, dtype=torch.long, device=device),
            )

        valid_time = torch.isfinite(activation_times)
        profiles = torch.nan_to_num(behavioral_profiles, nan=0.0, posinf=0.0, neginf=0.0)

        all_edges = []
        all_delta_t = []
        all_behavior_diff = []
        for target in range(num_nodes):
            if not valid_time[target]:
                continue
            target_time = float(activation_times[target].item())
            if target_time > observation_cutoff:
                continue

            valid_predecessors = []
            for source in range(num_nodes):
                if source == target or not valid_time[source]:
                    continue
                source_time = float(activation_times[source].item())
                delta_t = target_time - source_time
                if delta_t <= 0 or delta_t > self.delta_t_max:
                    continue
                if int(community_labels[source].item()) == int(community_labels[target].item()):
                    continue
                behavior_difference = float(torch.norm(profiles[target] - profiles[source], p=2).item())
                valid_predecessors.append((source, delta_t, behavior_difference))

            if not valid_predecessors:
                continue

            time_sorted = sorted(valid_predecessors, key=lambda item: (item[1], item[0]))
            diff_sorted = sorted(valid_predecessors, key=lambda item: (-item[2], item[0]))
            selected = {}
            for source, delta_t, behavior_difference in time_sorted[: self.k_t]:
                selected[source] = (delta_t, behavior_difference)
            for source, delta_t, behavior_difference in diff_sorted[: self.k_d]:
                selected[source] = (delta_t, behavior_difference)

            for source, (delta_t, behavior_difference) in sorted(selected.items(), key=lambda item: item[0]):
                all_edges.append((source, target))
                all_delta_t.append(delta_t)
                all_behavior_diff.append(behavior_difference)

        if not all_edges:
            return CrossCommunityCandidateOutputs(
                cross_edge_index=_empty_edge_index(device),
                delta_t=torch.zeros((0,), dtype=activation_times.dtype, device=device),
                cross_behavior_difference=torch.zeros((0,), dtype=behavioral_profiles.dtype, device=device),
                cross_candidate_degree=torch.zeros(num_nodes, dtype=torch.long, device=device),
            )

        edge_index = torch.tensor(all_edges, dtype=torch.long, device=device).t().contiguous()
        delta_t_tensor = torch.tensor(all_delta_t, dtype=activation_times.dtype, device=device)
        behavior_diff_tensor = torch.tensor(all_behavior_diff, dtype=behavioral_profiles.dtype, device=device)
        degree = _degree_from_edge_index(edge_index, num_nodes=num_nodes, directed=True)
        return CrossCommunityCandidateOutputs(
            cross_edge_index=edge_index,
            delta_t=delta_t_tensor,
            cross_behavior_difference=behavior_diff_tensor,
            cross_candidate_degree=degree,
        )
