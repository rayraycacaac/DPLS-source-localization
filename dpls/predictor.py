import torch
from torch import nn

from .config import DPLSConfig


class SourcePredictor(nn.Module):
    def __init__(self, config: DPLSConfig) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(config.hidden_dim, config.predictor_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.predictor_hidden_dim, 1),
        )

    def forward(self, fused_embeddings: torch.Tensor) -> torch.Tensor:
        # fused_embeddings: [batch_size, num_nodes, hidden_dim]
        # return: [batch_size, num_nodes]
        return self.mlp(fused_embeddings).squeeze(-1)
