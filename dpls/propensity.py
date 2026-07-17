from dataclasses import dataclass

import torch
from torch import nn

from .config import DPLSConfig


@dataclass
class DualPropensityOutputs:
    beta_aff: torch.Tensor
    beta_cross: torch.Tensor
    raw_beta_aff: torch.Tensor
    raw_beta_cross: torch.Tensor
    aff_logit: torch.Tensor
    cross_logit: torch.Tensor


class DualPropensityController(nn.Module):
    def __init__(
        self,
        config: DPLSConfig,
        epsilon_beta: float = 1e-3,
        delta_beta: float = 1e-2,
    ) -> None:
        super().__init__()
        self.epsilon_beta = float(epsilon_beta)
        self.delta_beta = float(delta_beta)
        self.aff_q = nn.Linear(config.hidden_dim, 1)
        self.aff_r = nn.Linear(config.hidden_dim, 1)
        self.cross_q = nn.Linear(config.hidden_dim, 1)
        self.cross_r = nn.Linear(config.hidden_dim, 1)

    def forward(self, event_context: torch.Tensor, cascade_context: torch.Tensor) -> DualPropensityOutputs:
        # event_context: [batch_size, hidden_dim]
        # cascade_context: [batch_size, hidden_dim]
        aff_logit = self.aff_q(event_context) + self.aff_r(cascade_context)
        cross_logit = self.cross_q(event_context) + self.cross_r(cascade_context)

        raw_beta_aff = torch.sigmoid(aff_logit)
        raw_beta_cross = torch.sigmoid(cross_logit)

        if self.training:
            beta_aff = self.epsilon_beta + (1.0 - self.epsilon_beta) * raw_beta_aff
            beta_cross = self.epsilon_beta + (1.0 - self.epsilon_beta) * raw_beta_cross
        else:
            beta_aff = torch.where(raw_beta_aff < self.delta_beta, torch.zeros_like(raw_beta_aff), raw_beta_aff)
            beta_cross = torch.where(raw_beta_cross < self.delta_beta, torch.zeros_like(raw_beta_cross), raw_beta_cross)

        return DualPropensityOutputs(
            beta_aff=beta_aff.squeeze(-1),
            beta_cross=beta_cross.squeeze(-1),
            raw_beta_aff=raw_beta_aff.squeeze(-1),
            raw_beta_cross=raw_beta_cross.squeeze(-1),
            aff_logit=aff_logit.squeeze(-1),
            cross_logit=cross_logit.squeeze(-1),
        )


class ExpectedEdgeBudget(nn.Module):
    def __init__(self, rho_max_aff: float = 1.0, rho_max_cross: float = 1.0) -> None:
        super().__init__()
        self.rho_max_aff = float(rho_max_aff)
        self.rho_max_cross = float(rho_max_cross)

    def forward(
        self,
        beta_aff: torch.Tensor,
        beta_cross: torch.Tensor,
        m_aff: torch.Tensor,
        m_cross: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # beta_*: [batch_size]
        # m_*: [batch_size] or scalar-like tensors
        b_aff = self.rho_max_aff * m_aff.to(beta_aff.dtype) * beta_aff
        b_cross = self.rho_max_cross * m_cross.to(beta_cross.dtype) * beta_cross
        return b_aff, b_cross


class PropensityModule(nn.Module):
    def __init__(self, config: DPLSConfig) -> None:
        super().__init__()
        self.scorer = nn.Linear(config.hidden_dim, 1)

    def forward(self, node_embeddings: torch.Tensor) -> torch.Tensor:
        # node_embeddings: [batch_size, num_nodes, hidden_dim]
        # return: [batch_size, num_nodes]
        return self.scorer(node_embeddings).squeeze(-1)
