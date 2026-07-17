import torch
import torch.nn.functional as F


def binary_source_loss(source_logits: torch.Tensor, source_labels: torch.Tensor) -> torch.Tensor:
    # source_logits: [batch_size, num_nodes]
    # source_labels: [batch_size, num_nodes]
    return F.binary_cross_entropy_with_logits(source_logits, source_labels.float())


def soft_aed(source_scores: torch.Tensor, activation_times: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # source_scores: [batch_size, num_nodes]
    # activation_times: [batch_size, num_nodes]
    probabilities = torch.softmax(source_scores, dim=1)
    return torch.sum(probabilities * activation_times.float(), dim=1).mean() + eps * 0.0


def class_balanced_bce_with_logits(
    source_logits: torch.Tensor,
    source_labels: torch.Tensor,
    use_focal_loss: bool = False,
    focal_gamma: float = 0.0,
    focal_alpha: float = 0.25,
) -> torch.Tensor:
    labels = source_labels.float()
    positive = labels.sum().clamp_min(1.0)
    negative = (1.0 - labels).sum().clamp_min(1.0)
    pos_weight = negative / positive
    bce = F.binary_cross_entropy_with_logits(source_logits, labels, reduction="none", pos_weight=pos_weight)
    if use_focal_loss:
        prob = torch.sigmoid(source_logits)
        p_t = prob * labels + (1.0 - prob) * (1.0 - labels)
        alpha_t = focal_alpha * labels + (1.0 - focal_alpha) * (1.0 - labels)
        focal = alpha_t * ((1.0 - p_t).clamp_min(1e-8) ** focal_gamma)
        bce = focal * bce
    return bce.mean()


def bernoulli_kl(pi: torch.Tensor, prior: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if pi.numel() == 0:
        return pi.new_zeros(())
    pi = pi.clamp(eps, 1.0 - eps)
    prior = prior.clamp(eps, 1.0 - eps)
    return (
        pi * (torch.log(pi) - torch.log(prior))
        + (1.0 - pi) * (torch.log(1.0 - pi) - torch.log(1.0 - prior))
    ).mean()


def bernoulli_entropy(pi: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if pi.numel() == 0:
        return pi.new_zeros(())
    pi = pi.clamp(eps, 1.0 - eps)
    return (-(pi * torch.log(pi) + (1.0 - pi) * torch.log(1.0 - pi))).mean()
