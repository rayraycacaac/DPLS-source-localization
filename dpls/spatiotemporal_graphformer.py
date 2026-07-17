import torch
from torch import nn

from .config import DPLSConfig


def _masked_mean(values: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    masked = values * mask.unsqueeze(-1).to(values.dtype)
    denom = mask.sum(dim=dim).clamp_min(1).to(values.dtype).unsqueeze(-1)
    return masked.sum(dim=dim) / denom


class ObservedEdgeGraphAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, observed_edge_index: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, num_nodes, hidden_dim]
        # observed_edge_index: [2, num_edges]
        batch_size, num_nodes, _ = x.shape
        device = x.device
        if observed_edge_index.numel() == 0:
            return self.out(x)

        loop_index = torch.arange(num_nodes, device=device, dtype=torch.long).unsqueeze(0).repeat(2, 1)
        edge_index = torch.cat((observed_edge_index.to(device), loop_index), dim=1)
        src_index = edge_index[0]
        dst_index = edge_index[1]

        query = self.query(x).view(batch_size, num_nodes, self.num_heads, self.head_dim)
        key = self.key(x).view(batch_size, num_nodes, self.num_heads, self.head_dim)
        value = self.value(x).view(batch_size, num_nodes, self.num_heads, self.head_dim)

        query_dst = query[:, dst_index, :, :]
        key_src = key[:, src_index, :, :]
        value_src = value[:, src_index, :, :]
        score = (query_dst * key_src).sum(dim=-1) / (self.head_dim ** 0.5)

        attention = torch.zeros_like(score)
        for dst in range(num_nodes):
            mask = dst_index == dst
            if torch.any(mask):
                attention[:, mask, :] = torch.softmax(score[:, mask, :], dim=1)

        attention = self.dropout(attention)
        aggregated = torch.zeros(batch_size, num_nodes, self.num_heads, self.head_dim, device=device, dtype=x.dtype)
        for edge_idx in range(edge_index.shape[1]):
            aggregated[:, dst_index[edge_idx], :, :] += attention[:, edge_idx, :].unsqueeze(-1) * value_src[:, edge_idx, :, :]

        aggregated = aggregated.reshape(batch_size, num_nodes, self.hidden_dim)
        return self.out(aggregated)


class GraphFormerBlock(nn.Module):
    def __init__(self, config: DPLSConfig) -> None:
        super().__init__()
        self.spatial_attn = ObservedEdgeGraphAttention(
            hidden_dim=config.hidden_dim,
            num_heads=config.num_attention_heads,
            dropout=config.dropout,
        )
        self.temporal_attn = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=config.num_attention_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim * 2),
            nn.GELU(),
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
        )
        self.norm1 = nn.LayerNorm(config.hidden_dim)
        self.norm2 = nn.LayerNorm(config.hidden_dim)
        self.norm3 = nn.LayerNorm(config.hidden_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, observed_edge_index: torch.Tensor, snapshot_mask: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, num_snapshots, num_nodes, hidden_dim]
        # snapshot_mask: [batch_size, num_snapshots, num_nodes]
        batch_size, num_snapshots, num_nodes, hidden_dim = x.shape

        spatial_outputs = []
        for time_index in range(num_snapshots):
            spatial_input = x[:, time_index, :, :]
            spatial_out = self.spatial_attn(spatial_input, observed_edge_index)
            spatial_outputs.append(self.norm1(spatial_input + self.dropout(spatial_out)))
        spatial_tensor = torch.stack(spatial_outputs, dim=1)

        temporal_input = spatial_tensor.transpose(1, 2).reshape(batch_size * num_nodes, num_snapshots, hidden_dim)
        temporal_mask = snapshot_mask.transpose(1, 2).reshape(batch_size * num_nodes, num_snapshots) <= 0
        all_padding = temporal_mask.all(dim=1)
        temporal_mask = temporal_mask.clone()
        temporal_mask[all_padding, 0] = False
        causal_mask = torch.triu(
            torch.ones(num_snapshots, num_snapshots, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        temporal_out, _ = self.temporal_attn(
            temporal_input,
            temporal_input,
            temporal_input,
            attn_mask=causal_mask,
            key_padding_mask=temporal_mask,
            need_weights=False,
        )
        temporal_out = temporal_out * (~temporal_mask).unsqueeze(-1).to(temporal_out.dtype)
        temporal_out = self.norm2(temporal_input + self.dropout(temporal_out))
        ffn_out = self.ffn(temporal_out)
        ffn_out = self.norm3(temporal_out + self.dropout(ffn_out))
        return ffn_out.reshape(batch_size, num_nodes, num_snapshots, hidden_dim).transpose(1, 2)


class SpatiotemporalGraphFormer(nn.Module):
    def __init__(self, config: DPLSConfig) -> None:
        super().__init__()
        self.snapshot_proj = nn.Linear(config.snapshot_feature_dim, config.hidden_dim)
        self.node_proj = nn.Linear(config.node_feature_dim, config.hidden_dim)
        self.state_proj = nn.Linear(config.hidden_dim * 2, config.hidden_dim)
        self.layers = nn.ModuleList([GraphFormerBlock(config) for _ in range(config.num_graphformer_layers)])
        self.output_norm = nn.LayerNorm(config.hidden_dim)
        self.temporal_embedding = nn.Embedding(config.num_snapshots, config.hidden_dim) if config.use_temporal_encoding else None

    def forward(
        self,
        snapshots: torch.Tensor,
        node_features: torch.Tensor,
        observed_edge_index: torch.Tensor,
        snapshot_mask: torch.Tensor,
        use_temporal_encoding: bool | None = None,
        return_sequence: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # snapshots: [batch_size, num_snapshots, num_nodes, snapshot_feature_dim]
        # node_features: [batch_size, num_nodes, node_feature_dim]
        # observed_edge_index: [2, num_edges]
        # snapshot_mask: [batch_size, num_snapshots, num_nodes]
        batch_size, num_snapshots, num_nodes, _ = snapshots.shape
        snapshot_embed = self.snapshot_proj(snapshots)
        node_embed = self.node_proj(node_features).unsqueeze(1).expand(-1, num_snapshots, -1, -1)
        hidden = self.state_proj(torch.cat((snapshot_embed, node_embed), dim=-1))

        use_temporal = self.temporal_embedding is not None if use_temporal_encoding is None else use_temporal_encoding
        if use_temporal and self.temporal_embedding is not None:
            time_index = torch.arange(num_snapshots, device=snapshots.device).unsqueeze(0).unsqueeze(2)
            hidden = hidden + self.temporal_embedding(time_index).expand(batch_size, -1, num_nodes, -1)

        hidden = hidden * snapshot_mask.unsqueeze(-1).to(hidden.dtype)
        for layer in self.layers:
            hidden = layer(hidden, observed_edge_index, snapshot_mask)
            hidden = hidden * snapshot_mask.unsqueeze(-1).to(hidden.dtype)

        temporal_mask = snapshot_mask.to(hidden.dtype)
        node_embeddings = _masked_mean(hidden, temporal_mask, dim=1)
        node_embeddings = self.output_norm(node_embeddings)

        node_valid_mask = snapshot_mask.any(dim=1).to(hidden.dtype)
        cascade_context = _masked_mean(node_embeddings, node_valid_mask, dim=1)
        if return_sequence:
            return node_embeddings, cascade_context, hidden
        return node_embeddings, cascade_context
