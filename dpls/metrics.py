from __future__ import annotations

from typing import Dict, Iterable

import torch
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score, roc_auc_score


def _to_numpy_1d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dim() == 0:
        return tensor.reshape(1)
    return tensor.reshape(-1)


def _binary_predictions_from_scores(
    source_scores: torch.Tensor,
    threshold: float = 0.5,
    top_k: int | None = None,
) -> torch.Tensor:
    if source_scores.dim() != 2:
        raise ValueError("source_scores must have shape [batch_size, num_nodes]")
    if top_k is not None:
        pred = torch.zeros_like(source_scores, dtype=torch.float32)
        k = min(top_k, source_scores.shape[1])
        indices = torch.topk(source_scores, k=k, dim=1).indices
        pred.scatter_(1, indices, 1.0)
        return pred
    return (source_scores >= threshold).to(torch.float32)


def precision_recall_f1(
    predicted_sources: torch.Tensor,
    true_sources: torch.Tensor,
) -> Dict[str, float]:
    pred = _to_numpy_1d(predicted_sources.detach().cpu()).numpy()
    true = _to_numpy_1d(true_sources.detach().cpu()).numpy()
    return {
        "precision": float(precision_score(true, pred, zero_division=0)),
        "recall": float(recall_score(true, pred, zero_division=0)),
        "f1": float(f1_score(true, pred, zero_division=0)),
    }


def average_precision(source_scores: torch.Tensor, source_labels: torch.Tensor) -> float:
    scores = _to_numpy_1d(source_scores.detach().cpu()).numpy()
    labels = _to_numpy_1d(source_labels.detach().cpu()).numpy()
    if labels.sum() == 0:
        return 0.0
    return float(average_precision_score(labels, scores))


def source_count_error(predicted_sources: torch.Tensor, true_sources: torch.Tensor) -> float:
    pred_count = predicted_sources.float().sum(dim=1)
    true_count = true_sources.float().sum(dim=1)
    return float(torch.abs(pred_count - true_count).mean().item())


def _infer_graph_diameter(distance_matrix: torch.Tensor) -> float:
    finite = distance_matrix[torch.isfinite(distance_matrix)]
    if finite.numel() == 0:
        return 0.0
    return float(finite.max().item())


def saed(
    predicted_sources: torch.Tensor,
    true_sources: torch.Tensor,
    distance_matrix: torch.Tensor,
) -> float:
    if predicted_sources.dim() == 1:
        predicted_sources = predicted_sources.unsqueeze(0)
    if true_sources.dim() == 1:
        true_sources = true_sources.unsqueeze(0)
    if distance_matrix.dim() != 2:
        raise ValueError("distance_matrix must have shape [num_nodes, num_nodes]")

    diameter = _infer_graph_diameter(distance_matrix)
    values = []
    for batch_index in range(predicted_sources.shape[0]):
        pred_idx = torch.where(predicted_sources[batch_index] > 0.5)[0]
        true_idx = torch.where(true_sources[batch_index] > 0.5)[0]
        if pred_idx.numel() == 0:
            values.append(diameter)
            continue
        if true_idx.numel() == 0:
            values.append(diameter)
            continue
        d_true_to_pred = distance_matrix[true_idx][:, pred_idx].min(dim=1).values.float().mean()
        d_pred_to_true = distance_matrix[pred_idx][:, true_idx].min(dim=1).values.float().mean()
        values.append(float((0.5 * (d_true_to_pred + d_pred_to_true)).item()))
    return float(sum(values) / max(len(values), 1))


def _edge_key(edge_index: torch.Tensor, directed: bool) -> set[tuple[int, int]]:
    keys: set[tuple[int, int]] = set()
    if edge_index.numel() == 0:
        return keys
    for src, dst in edge_index.t().tolist():
        if directed:
            keys.add((int(src), int(dst)))
        else:
            a, b = sorted((int(src), int(dst)))
            if a != b:
                keys.add((a, b))
    return keys


def candidate_recall(
    candidate_edge_index: torch.Tensor,
    true_edge_index: torch.Tensor,
    directed: bool = True,
) -> float:
    true_edges = _edge_key(true_edge_index, directed=directed)
    if not true_edges:
        return 0.0
    candidate_edges = _edge_key(candidate_edge_index, directed=directed)
    hit = len(true_edges & candidate_edges)
    return float(hit / len(true_edges))


def _all_pair_edge_list(num_nodes: int, directed: bool) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    for src in range(num_nodes):
        for dst in range(num_nodes):
            if src == dst:
                continue
            if not directed and src > dst:
                continue
            edges.append((src, dst))
    return edges


def _score_lookup(edge_index: torch.Tensor, edge_scores: torch.Tensor, directed: bool) -> dict[tuple[int, int], float]:
    lookup: dict[tuple[int, int], float] = {}
    if edge_index.numel() == 0:
        return lookup
    for idx, (src, dst) in enumerate(edge_index.t().tolist()):
        key = (int(src), int(dst)) if directed else tuple(sorted((int(src), int(dst))))
        lookup[key] = float(edge_scores[idx].item())
    return lookup


def candidate_set_auc_ap(
    candidate_edge_index: torch.Tensor,
    candidate_scores: torch.Tensor,
    true_edge_index: torch.Tensor,
    directed: bool = True,
) -> Dict[str, float]:
    if candidate_edge_index.shape[1] == 0:
        return {"candidate_auc": 0.0, "candidate_ap": 0.0}
    true_edges = _edge_key(true_edge_index, directed=directed)
    labels = []
    scores = []
    for idx, edge in enumerate(candidate_edge_index.t().tolist()):
        key = (int(edge[0]), int(edge[1])) if directed else tuple(sorted((int(edge[0]), int(edge[1]))))
        labels.append(1 if key in true_edges else 0)
        scores.append(float(candidate_scores[idx].item()))
    if len(set(labels)) < 2:
        auc = 0.0
    else:
        auc = float(roc_auc_score(labels, scores))
    ap = float(average_precision_score(labels, scores)) if sum(labels) > 0 else 0.0
    return {"candidate_auc": auc, "candidate_ap": ap}


def all_pair_auc_ap(
    num_nodes: int,
    candidate_edge_index: torch.Tensor,
    candidate_scores: torch.Tensor,
    true_edge_index: torch.Tensor,
    directed: bool = True,
) -> Dict[str, float]:
    edge_space = _all_pair_edge_list(num_nodes, directed=directed)
    true_edges = _edge_key(true_edge_index, directed=directed)
    score_map = _score_lookup(candidate_edge_index, candidate_scores, directed=directed)
    labels = []
    scores = []
    for edge in edge_space:
        labels.append(1 if edge in true_edges else 0)
        scores.append(score_map.get(edge, 0.0))
    if len(set(labels)) < 2:
        auc = 0.0
    else:
        auc = float(roc_auc_score(labels, scores))
    ap = float(average_precision_score(labels, scores)) if sum(labels) > 0 else 0.0
    return {"all_pair_auc": auc, "all_pair_ap": ap}


def propensity_pearson_correlation(predicted: torch.Tensor, target: torch.Tensor) -> float:
    pred = _to_numpy_1d(predicted.float())
    gold = _to_numpy_1d(target.float())
    pred_center = pred - pred.mean()
    gold_center = gold - gold.mean()
    denom = torch.sqrt((pred_center.pow(2).sum()) * (gold_center.pow(2).sum())).clamp_min(1e-8)
    return float((pred_center * gold_center).sum().item() / denom.item())


def propensity_spearman_correlation(predicted: torch.Tensor, target: torch.Tensor) -> float:
    pred_rank = torch.argsort(torch.argsort(_to_numpy_1d(predicted.float()))).float()
    gold_rank = torch.argsort(torch.argsort(_to_numpy_1d(target.float()))).float()
    return propensity_pearson_correlation(pred_rank, gold_rank)


def latent_density_mae(predicted_density: torch.Tensor, true_density: torch.Tensor) -> float:
    pred = _to_numpy_1d(predicted_density.float())
    gold = _to_numpy_1d(true_density.float())
    return float(torch.abs(pred - gold).mean().item())


def summarize_metrics(
    source_scores: torch.Tensor,
    source_labels: torch.Tensor,
    activation_times: torch.Tensor,
    k: int,
    predicted_sources: torch.Tensor | None = None,
    distance_matrix: torch.Tensor | None = None,
) -> Dict[str, float]:
    predicted = predicted_sources if predicted_sources is not None else _binary_predictions_from_scores(source_scores, top_k=k)
    metrics = precision_recall_f1(predicted, source_labels)
    metrics["average_precision"] = average_precision(source_scores, source_labels)
    metrics["source_count_error"] = source_count_error(predicted, source_labels)
    if distance_matrix is None:
        num_nodes = source_scores.shape[1]
        distance_matrix = torch.zeros((num_nodes, num_nodes), dtype=source_scores.dtype, device=source_scores.device)
    metrics["saed"] = saed(predicted, source_labels, distance_matrix)
    return metrics
