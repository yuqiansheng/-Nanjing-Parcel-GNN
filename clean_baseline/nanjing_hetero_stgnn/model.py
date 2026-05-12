from __future__ import annotations

import torch
from torch import nn


def _mean_aggregate(edge_index: torch.Tensor, source_state: torch.Tensor, dst_size: int) -> torch.Tensor:
    hidden_dim = source_state.size(-1)
    out = source_state.new_zeros((dst_size, hidden_dim))
    if edge_index.numel() == 0:
        return out

    src_idx = edge_index[0]
    dst_idx = edge_index[1]
    out.index_add_(0, dst_idx, source_state[src_idx])
    deg = source_state.new_zeros((dst_size,))
    deg.index_add_(0, dst_idx, torch.ones_like(dst_idx, dtype=source_state.dtype))
    deg = deg.clamp_min(1.0).unsqueeze(-1)
    return out / deg


class BlockTemporalEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.time_score = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.input_proj(x)
        output, _ = self.gru(projected)
        weight = torch.softmax(self.time_score(output).squeeze(-1), dim=1)
        return (output * weight.unsqueeze(-1)).sum(dim=1)


class StaticNodeEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HeteroMessagePassingLayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dropout = nn.Dropout(dropout)

        self.rel_src = nn.ModuleDict(
            {
                "block_to_block": nn.Linear(hidden_dim, hidden_dim),
                "metro_to_block": nn.Linear(hidden_dim, hidden_dim),
                "block_to_metro": nn.Linear(hidden_dim, hidden_dim),
                "road_to_block": nn.Linear(hidden_dim, hidden_dim),
                "block_to_road": nn.Linear(hidden_dim, hidden_dim),
            }
        )
        self.self_proj = nn.ModuleDict(
            {
                "block": nn.Linear(hidden_dim, hidden_dim),
                "metro": nn.Linear(hidden_dim, hidden_dim),
                "road": nn.Linear(hidden_dim, hidden_dim),
            }
        )
        self.attn = nn.ModuleDict(
            {
                "block": nn.Linear(hidden_dim * 2, 1),
                "metro": nn.Linear(hidden_dim * 2, 1),
                "road": nn.Linear(hidden_dim * 2, 1),
            }
        )
        self.norm = nn.ModuleDict(
            {
                "block": nn.LayerNorm(hidden_dim),
                "metro": nn.LayerNorm(hidden_dim),
                "road": nn.LayerNorm(hidden_dim),
            }
        )
        self.ffn = nn.ModuleDict(
            {
                "block": nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU()),
                "metro": nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU()),
                "road": nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU()),
            }
        )

    def _fuse_messages(self, node_type: str, base_state: torch.Tensor, message_list: list[torch.Tensor]) -> torch.Tensor:
        if not message_list:
            return base_state

        base = self.self_proj[node_type](base_state)
        candidates = [base] + message_list
        stacked = torch.stack(candidates, dim=1)
        base_expanded = base.unsqueeze(1).expand_as(stacked)
        score_input = torch.cat([base_expanded, stacked], dim=-1)
        score = self.attn[node_type](score_input).squeeze(-1)
        weight = torch.softmax(score, dim=1)
        fused = (stacked * weight.unsqueeze(-1)).sum(dim=1)
        updated = self.norm[node_type](base_state + self.dropout(self.ffn[node_type](fused)))
        return updated

    def forward(self, states: dict[str, torch.Tensor], relation_edges: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        block_state = states["block"]
        metro_state = states["metro"]
        road_state = states["road"]

        block_messages = []
        metro_messages = []
        road_messages = []

        block_messages.append(
            _mean_aggregate(
                relation_edges["block_to_block"],
                self.rel_src["block_to_block"](block_state),
                block_state.size(0),
            )
        )
        block_messages.append(
            _mean_aggregate(
                relation_edges["metro_to_block"],
                self.rel_src["metro_to_block"](metro_state),
                block_state.size(0),
            )
        )
        block_messages.append(
            _mean_aggregate(
                relation_edges["road_to_block"],
                self.rel_src["road_to_block"](road_state),
                block_state.size(0),
            )
        )

        metro_messages.append(
            _mean_aggregate(
                relation_edges["block_to_metro"],
                self.rel_src["block_to_metro"](block_state),
                metro_state.size(0),
            )
        )
        road_messages.append(
            _mean_aggregate(
                relation_edges["block_to_road"],
                self.rel_src["block_to_road"](block_state),
                road_state.size(0),
            )
        )

        return {
            "block": self._fuse_messages("block", block_state, block_messages),
            "metro": self._fuse_messages("metro", metro_state, metro_messages),
            "road": self._fuse_messages("road", road_state, road_messages),
        }


class HeteroSTGNNRegressor(nn.Module):
    def __init__(
        self,
        block_input_dim: int,
        metro_input_dim: int,
        road_input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.block_encoder = BlockTemporalEncoder(block_input_dim, hidden_dim, dropout)
        self.metro_encoder = StaticNodeEncoder(metro_input_dim, hidden_dim, dropout)
        self.road_encoder = StaticNodeEncoder(road_input_dim, hidden_dim, dropout)
        self.layers = nn.ModuleList(
            [HeteroMessagePassingLayer(hidden_dim=hidden_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        block_features: torch.Tensor,
        metro_features: torch.Tensor,
        road_features: torch.Tensor,
        relation_edges: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        states = {
            "block": self.block_encoder(block_features),
            "metro": self.metro_encoder(metro_features),
            "road": self.road_encoder(road_features),
        }
        for layer in self.layers:
            states = layer(states, relation_edges)
        logits = self.head(states["block"])
        return torch.softmax(logits, dim=-1)
