import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm

from .config import DPLSConfig


class FusionModule(nn.Module):
    def __init__(self, config: DPLSConfig) -> None:
        super().__init__()
        self.fuse = nn.Linear(config.hidden_dim * 2, config.hidden_dim)

    def forward(self, node_embeddings: torch.Tensor, event_embeddings: torch.Tensor) -> torch.Tensor:
        # node_embeddings: [batch_size, num_nodes, hidden_dim]
        # event_embeddings: [batch_size, hidden_dim]
        event_context = event_embeddings.unsqueeze(1).expand(-1, node_embeddings.shape[1], -1)
        return self.fuse(torch.cat((node_embeddings, event_context), dim=-1))


class FixedRelationFusion(nn.Module):
    def __init__(self, config: DPLSConfig) -> None:
        super().__init__()
        self.w_obs = spectral_norm(nn.Linear(config.hidden_dim, config.hidden_dim, bias=False))
        self.w_aff = spectral_norm(nn.Linear(config.hidden_dim, config.hidden_dim, bias=False))
        self.w_cross = spectral_norm(nn.Linear(config.hidden_dim, config.hidden_dim, bias=False))
        self.norm = nn.LayerNorm(config.hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        z_obs: torch.Tensor,
        z_aff: torch.Tensor,
        z_cross: torch.Tensor,
    ) -> torch.Tensor:
        # all tensors: [batch_size, num_nodes, hidden_dim]
        return self.norm(h + self.w_obs(z_obs) + self.w_aff(z_aff) + self.w_cross(z_cross))
