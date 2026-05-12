from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, GraphConv, HypergraphConv, SAGEConv, TransformerConv


RECENT_MODEL_INFO: dict[str, dict[str, str]] = {
    "GeoHG": {
        "name": "GeoHG (adapted)",
        "family": "Recent Heterogeneous GNN",
        "note": (
            "Adapted from the GeoHG line of work for space-aware heterogeneous graphs. "
            "It fits this project because the task graph mixes block-block adjacency with "
            "transport-to-block relations and predicts block-level urban indicators."
        ),
        "source": "GeoHG / SIGSPATIAL 2025",
        "paper_url": "https://arxiv.org/abs/2405.14135",
        "mode": "hetero_static",
    },
    "HetGFD": {
        "name": "HetGFD (adapted)",
        "family": "Recent Heterogeneous Diffusion",
        "note": (
            "Adapted from relation-aware diffusion for heterogeneous graphs with partially "
            "observed features. It is especially suitable for task 2 because block features "
            "are intentionally masked and must be recovered from relational context."
        ),
        "source": "HetGFD / ICLR 2025",
        "paper_url": "https://openreview.net/forum?id=TPYwwqF0bv",
        "mode": "hetero_static",
    },
    "SEHTGNN": {
        "name": "SE-HTGNN (adapted)",
        "family": "Recent Heterogeneous Temporal GNN",
        "note": (
            "Adapted from simple and efficient heterogeneous temporal GNNs. It is suitable "
            "because this project has yearly graph snapshots and multiple relation types, "
            "so both temporal evolution and heterogeneous structure matter."
        ),
        "source": "SE-HTGNN / NeurIPS 2025",
        "paper_url": "https://openreview.net/forum?id=FOkbHmaW0I",
        "mode": "hetero_temporal",
    },
    "HHGT": {
        "name": "HHGT (adapted)",
        "family": "Recent Heterogeneous Graph Transformer",
        "note": (
            "Adapted from hierarchical heterogeneous graph transformers. It is suitable "
            "because this project contains multiple relation types, and a transformer-style "
            "relation encoder is a stronger modern baseline than older relational GNNs."
        ),
        "source": "HHGT / arXiv 2024",
        "paper_url": "https://arxiv.org/abs/2407.13158",
        "mode": "hetero_static",
    },
    "HTHGN": {
        "name": "HTHGN (adapted)",
        "family": "Recent Heterogeneous Temporal Hypergraph GNN",
        "note": (
            "Adapted from heterogeneous temporal hypergraph neural networks. It is suitable "
            "because the project has yearly snapshots and potentially higher-order spatial "
            "interactions beyond simple pairwise block adjacency."
        ),
        "source": "HTHGN / IJCAI 2025",
        "paper_url": "https://www.ijcai.org/proceedings/2025/347",
        "mode": "hetero_temporal_hypergraph",
    },
    "MARTHGNN": {
        "name": "MART-HGNN (ours)",
        "family": "Thesis Candidate Model",
        "note": (
            "A missingness-aware adaptive relation-temporal hypergraph GNN tailored to this project. "
            "It extends the HTHGN line with explicit missing-feature awareness, adaptive fusion between "
            "relation-level and higher-order spatial context, temporal attention over yearly snapshots, "
            "and task-specific morphology/POI decoders."
        ),
        "source": "Ours / thesis prototype",
        "paper_url": "",
        "mode": "hetero_temporal_hypergraph",
    },
    "MARTHGNN_NO_MISSING": {
        "name": "MART-HGNN w/o missing mask",
        "family": "Ablation",
        "note": "Ablation of MART-HGNN that removes explicit missing-feature awareness.",
        "source": "Ours / component ablation",
        "paper_url": "",
        "mode": "hetero_temporal_hypergraph",
    },
    "MARTHGNN_NO_HYPER": {
        "name": "MART-HGNN w/o hypergraph branch",
        "family": "Ablation",
        "note": "Ablation of MART-HGNN that disables the higher-order hypergraph context.",
        "source": "Ours / component ablation",
        "paper_url": "",
        "mode": "hetero_temporal_hypergraph",
    },
    "MARTHGNN_NO_TEMPATTN": {
        "name": "MART-HGNN w/o temporal attention",
        "family": "Ablation",
        "note": "Ablation of MART-HGNN that keeps recurrent temporal modeling but removes temporal self-attention.",
        "source": "Ours / component ablation",
        "paper_url": "",
        "mode": "hetero_temporal_hypergraph",
    },
    "MARTHGNN_SHARED_HEAD": {
        "name": "MART-HGNN shared decoder",
        "family": "Ablation",
        "note": "Ablation of MART-HGNN that replaces separate morphology and POI decoders with one shared decoder.",
        "source": "Ours / component ablation",
        "paper_url": "",
        "mode": "hetero_temporal_hypergraph",
    },
}

RECENT_MODEL_ORDER = ["GeoHG", "HetGFD", "SEHTGNN", "HHGT", "HTHGN", "MARTHGNN"]


def _mean_aggregate(src_x: torch.Tensor | None, edge_index: torch.Tensor, dst_size: int) -> torch.Tensor | None:
    if src_x is None or edge_index.numel() == 0:
        return None
    src, dst = edge_index
    out = src_x.new_zeros((dst_size, src_x.size(-1)))
    deg = src_x.new_zeros((dst_size, 1))
    out.index_add_(0, dst, src_x[src])
    deg.index_add_(0, dst, torch.ones((dst.numel(), 1), device=src_x.device, dtype=src_x.dtype))
    return out / deg.clamp_min(1.0)


def _star_hyperedge_index(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    device = edge_index.device
    self_nodes = torch.arange(num_nodes, device=device)
    if edge_index.numel() == 0:
        return torch.stack([self_nodes, self_nodes], dim=0)
    src, dst = edge_index
    vertex_ids = torch.cat([src, self_nodes], dim=0)
    hyperedge_ids = torch.cat([dst, self_nodes], dim=0)
    return torch.stack([vertex_ids, hyperedge_ids], dim=0)


def _augmented_hyperedge_index(snapshot: Any) -> torch.Tensor:
    block_hyper = _star_hyperedge_index(snapshot.block_edge_index, snapshot.block_x.size(0))
    parts = [block_hyper]
    next_offset = int(block_hyper[1].max().item()) + 1 if block_hyper.numel() > 0 else snapshot.block_x.size(0)

    if snapshot.metro_edge_index.numel() > 0:
        metro_vertices = snapshot.metro_edge_index[1]
        metro_hyperedges = snapshot.metro_edge_index[0] + next_offset
        parts.append(torch.stack([metro_vertices, metro_hyperedges], dim=0))
        next_offset += int(snapshot.metro_edge_index[0].max().item()) + 1

    if snapshot.road_edge_index.numel() > 0:
        road_vertices = snapshot.road_edge_index[1]
        road_hyperedges = snapshot.road_edge_index[0] + next_offset
        parts.append(torch.stack([road_vertices, road_hyperedges], dim=0))

    return torch.cat(parts, dim=1)


class RelationFusionLayer(nn.Module):
    def __init__(self, hidden_dim: int, conv_kind: str, use_attention: bool = True, heads: int = 2):
        super().__init__()
        if conv_kind == "gat":
            self.block_conv = GATConv((hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False, add_self_loops=True)
            self.metro_conv = GATConv((hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False, add_self_loops=False)
            self.road_conv = GATConv((hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False, add_self_loops=False)
        elif conv_kind == "sage":
            self.block_conv = SAGEConv((hidden_dim, hidden_dim), hidden_dim)
            self.metro_conv = SAGEConv((hidden_dim, hidden_dim), hidden_dim)
            self.road_conv = SAGEConv((hidden_dim, hidden_dim), hidden_dim)
        else:
            self.block_conv = GraphConv((hidden_dim, hidden_dim), hidden_dim)
            self.metro_conv = GraphConv((hidden_dim, hidden_dim), hidden_dim)
            self.road_conv = GraphConv((hidden_dim, hidden_dim), hidden_dim)

        self.use_attention = use_attention
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        block_x: torch.Tensor,
        metro_x: torch.Tensor | None,
        road_x: torch.Tensor | None,
        snapshot: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        relation_outputs = [F.relu(self.block_conv((block_x, block_x), snapshot.block_edge_index))]
        if metro_x is not None and snapshot.metro_edge_index.numel() > 0:
            relation_outputs.append(F.relu(self.metro_conv((metro_x, block_x), snapshot.metro_edge_index)))
        if road_x is not None and snapshot.road_edge_index.numel() > 0:
            relation_outputs.append(F.relu(self.road_conv((road_x, block_x), snapshot.road_edge_index)))

        rel_stack = torch.stack(relation_outputs, dim=1)
        if self.use_attention and rel_stack.size(1) > 1:
            weights = torch.softmax(self.score(rel_stack).squeeze(-1), dim=1)
            fused = (weights.unsqueeze(-1) * rel_stack).sum(dim=1)
        else:
            fused = rel_stack.mean(dim=1)
        return self.norm(fused + block_x), rel_stack


class OutputHead(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int, dropout: float = 0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class GeoHGAdaptedModel(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int):
        super().__init__()
        self.block_proj = nn.LazyLinear(hidden_dim)
        self.metro_proj = nn.LazyLinear(hidden_dim)
        self.road_proj = nn.LazyLinear(hidden_dim)
        self.layer1 = RelationFusionLayer(hidden_dim, conv_kind="graph", use_attention=True)
        self.layer2 = RelationFusionLayer(hidden_dim, conv_kind="graph", use_attention=True)
        self.head = OutputHead(hidden_dim, output_dim)

    def forward(self, snapshot: Any) -> torch.Tensor:
        block_x = F.relu(self.block_proj(snapshot.block_x))
        metro_x = F.relu(self.metro_proj(snapshot.metro_x)) if snapshot.metro_x is not None else None
        road_x = F.relu(self.road_proj(snapshot.road_x)) if snapshot.road_x is not None else None
        block_x, _ = self.layer1(block_x, metro_x, road_x, snapshot)
        block_x, _ = self.layer2(block_x, metro_x, road_x, snapshot)
        return self.head(block_x)


class HetGFDAdaptedModel(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int, diffusion_steps: int = 3):
        super().__init__()
        self.block_proj = nn.LazyLinear(hidden_dim)
        self.metro_proj = nn.LazyLinear(hidden_dim)
        self.road_proj = nn.LazyLinear(hidden_dim)
        self.virtual_block = nn.Parameter(torch.zeros(hidden_dim))
        self.relation_logits = nn.Parameter(torch.zeros(3))
        self.update = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.steps = diffusion_steps
        self.head = OutputHead(hidden_dim, output_dim)

    def forward(self, snapshot: Any) -> torch.Tensor:
        block_x = F.relu(self.block_proj(snapshot.block_x))
        metro_x = F.relu(self.metro_proj(snapshot.metro_x)) if snapshot.metro_x is not None else None
        road_x = F.relu(self.road_proj(snapshot.road_x)) if snapshot.road_x is not None else None

        missing_mask = snapshot.block_x.abs().sum(dim=1) == 0
        if bool(missing_mask.any()):
            block_x = torch.where(missing_mask.unsqueeze(-1), self.virtual_block.view(1, -1), block_x)

        enabled = [True, metro_x is not None and snapshot.metro_edge_index.numel() > 0, road_x is not None and snapshot.road_edge_index.numel() > 0]
        active_logits = self.relation_logits[[idx for idx, flag in enumerate(enabled) if flag]]
        active_weights = torch.softmax(active_logits, dim=0)

        for _ in range(self.steps):
            messages: list[torch.Tensor] = []
            weights: list[torch.Tensor] = []

            block_msg = _mean_aggregate(block_x, snapshot.block_edge_index, block_x.size(0))
            if block_msg is not None:
                messages.append(block_msg)
                weights.append(active_weights[len(weights)])

            metro_msg = _mean_aggregate(metro_x, snapshot.metro_edge_index, block_x.size(0))
            if metro_msg is not None:
                messages.append(metro_msg)
                weights.append(active_weights[len(weights)])

            road_msg = _mean_aggregate(road_x, snapshot.road_edge_index, block_x.size(0))
            if road_msg is not None:
                messages.append(road_msg)
                weights.append(active_weights[len(weights)])

            mixed = sum(weight * message for weight, message in zip(weights, messages))
            block_x = self.norm(block_x + F.relu(self.update(torch.cat([block_x, mixed], dim=-1))))

        return self.head(block_x)


class SEHTGNNAdaptedModel(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int, num_relations: int):
        super().__init__()
        self.num_relations = num_relations
        self.block_proj = nn.LazyLinear(hidden_dim)
        self.metro_proj = nn.LazyLinear(hidden_dim)
        self.road_proj = nn.LazyLinear(hidden_dim)
        self.layer = RelationFusionLayer(hidden_dim, conv_kind="sage", use_attention=False)
        self.temporal_gru = nn.GRUCell(hidden_dim * num_relations, hidden_dim)
        self.relation_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.step_norm = nn.LayerNorm(hidden_dim)
        self.head = OutputHead(hidden_dim, output_dim)

    def _relation_stack(self, snapshot: Any) -> torch.Tensor:
        block_x = F.relu(self.block_proj(snapshot.block_x))
        metro_x = F.relu(self.metro_proj(snapshot.metro_x)) if snapshot.metro_x is not None else None
        road_x = F.relu(self.road_proj(snapshot.road_x)) if snapshot.road_x is not None else None
        _, rel_stack = self.layer(block_x, metro_x, road_x, snapshot)
        return rel_stack

    def _fuse_sequence(self, snapshots: list[Any]) -> torch.Tensor:
        hidden = None
        fused_steps: list[torch.Tensor] = []
        for snapshot in snapshots:
            rel_stack = self._relation_stack(snapshot)
            rel_flat = rel_stack.reshape(rel_stack.size(0), -1)
            if hidden is None:
                hidden = rel_flat.new_zeros((rel_flat.size(0), self.temporal_gru.hidden_size))
            hidden = self.temporal_gru(rel_flat, hidden)
            context = hidden.unsqueeze(1).expand(-1, rel_stack.size(1), -1)
            score = self.relation_gate(torch.cat([rel_stack, context], dim=-1)).squeeze(-1)
            weight = torch.softmax(score, dim=1)
            fused = (weight.unsqueeze(-1) * rel_stack).sum(dim=1)
            fused_steps.append(self.step_norm(fused + hidden))
        return torch.stack(fused_steps, dim=1)

    def forward_task1(self, snapshots: list[Any]) -> torch.Tensor:
        seq = self._fuse_sequence(snapshots)
        pooled = 0.5 * (seq.mean(dim=1) + seq[:, -1, :])
        return self.head(pooled)

    def forward_task2(self, snapshots: list[Any]) -> torch.Tensor:
        seq = self._fuse_sequence(snapshots)
        flat = seq.reshape(-1, seq.size(-1))
        pred = self.head(flat)
        return pred.reshape(seq.size(0), seq.size(1), -1)


class HHGTAdaptedModel(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int):
        super().__init__()
        self.block_proj = nn.LazyLinear(hidden_dim)
        self.metro_proj = nn.LazyLinear(hidden_dim)
        self.road_proj = nn.LazyLinear(hidden_dim)
        self.block_conv = TransformerConv((hidden_dim, hidden_dim), hidden_dim, heads=2, concat=False, beta=True)
        self.metro_conv = TransformerConv((hidden_dim, hidden_dim), hidden_dim, heads=2, concat=False, beta=True)
        self.road_conv = TransformerConv((hidden_dim, hidden_dim), hidden_dim, heads=2, concat=False, beta=True)
        self.rel_type_embed = nn.Parameter(torch.randn(3, hidden_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            batch_first=True,
        )
        self.relation_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.relation_gate = nn.Linear(hidden_dim, 1)
        self.post_conv = SAGEConv((hidden_dim, hidden_dim), hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = OutputHead(hidden_dim, output_dim)

    def forward(self, snapshot: Any) -> torch.Tensor:
        block_x = F.relu(self.block_proj(snapshot.block_x))
        metro_x = F.relu(self.metro_proj(snapshot.metro_x)) if snapshot.metro_x is not None else None
        road_x = F.relu(self.road_proj(snapshot.road_x)) if snapshot.road_x is not None else None

        relation_tokens = [F.relu(self.block_conv((block_x, block_x), snapshot.block_edge_index))]
        relation_index = [0]
        if metro_x is not None and snapshot.metro_edge_index.numel() > 0:
            relation_tokens.append(F.relu(self.metro_conv((metro_x, block_x), snapshot.metro_edge_index)))
            relation_index.append(1)
        if road_x is not None and snapshot.road_edge_index.numel() > 0:
            relation_tokens.append(F.relu(self.road_conv((road_x, block_x), snapshot.road_edge_index)))
            relation_index.append(2)

        rel_stack = torch.stack(relation_tokens, dim=1)
        rel_stack = rel_stack + self.rel_type_embed[relation_index].unsqueeze(0)
        encoded = self.relation_encoder(rel_stack)
        weights = torch.softmax(self.relation_gate(encoded).squeeze(-1), dim=1)
        fused = (weights.unsqueeze(-1) * encoded).sum(dim=1)
        fused = self.norm(fused + block_x)
        fused = self.norm(F.relu(self.post_conv((fused, fused), snapshot.block_edge_index)) + fused)
        return self.head(fused)


class HTHGNAdaptedModel(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int):
        super().__init__()
        self.block_proj = nn.LazyLinear(hidden_dim)
        self.metro_proj = nn.LazyLinear(hidden_dim)
        self.road_proj = nn.LazyLinear(hidden_dim)
        self.relation_layer = RelationFusionLayer(hidden_dim, conv_kind="sage", use_attention=True)
        self.hyper_conv = HypergraphConv(hidden_dim, hidden_dim, use_attention=False)
        self.step_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.temporal_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.step_norm = nn.LayerNorm(hidden_dim)
        self.head = OutputHead(hidden_dim, output_dim)

    def _snapshot_embedding(self, snapshot: Any) -> torch.Tensor:
        block_x = F.relu(self.block_proj(snapshot.block_x))
        metro_x = F.relu(self.metro_proj(snapshot.metro_x)) if snapshot.metro_x is not None else None
        road_x = F.relu(self.road_proj(snapshot.road_x)) if snapshot.road_x is not None else None
        fused, _ = self.relation_layer(block_x, metro_x, road_x, snapshot)
        hyperedge_index = _star_hyperedge_index(snapshot.block_edge_index, fused.size(0))
        higher = F.relu(self.hyper_conv(fused, hyperedge_index))
        return self.step_norm(F.relu(self.step_proj(torch.cat([fused, higher], dim=-1))) + fused)

    def _fuse_sequence(self, snapshots: list[Any]) -> torch.Tensor:
        hidden = None
        outputs: list[torch.Tensor] = []
        for snapshot in snapshots:
            step = self._snapshot_embedding(snapshot)
            if hidden is None:
                hidden = step.new_zeros(step.shape)
            hidden = self.temporal_gru(step, hidden)
            outputs.append(self.step_norm(hidden + step))
        return torch.stack(outputs, dim=1)

    def forward_task1(self, snapshots: list[Any]) -> torch.Tensor:
        seq = self._fuse_sequence(snapshots)
        pooled = 0.5 * (seq.mean(dim=1) + seq[:, -1, :])
        return self.head(pooled)

    def forward_task2(self, snapshots: list[Any]) -> torch.Tensor:
        seq = self._fuse_sequence(snapshots)
        flat = seq.reshape(-1, seq.size(-1))
        pred = self.head(flat)
        return pred.reshape(seq.size(0), seq.size(1), -1)


class MARTHGNNModel(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        morph_dim: int,
        poi_dim: int,
        use_missing: bool = True,
        use_hyper: bool = True,
        use_temporal_attention: bool = True,
        dual_head: bool = True,
    ):
        super().__init__()
        self.use_missing = use_missing
        self.use_hyper = use_hyper
        self.use_temporal_attention = use_temporal_attention
        self.dual_head = dual_head
        self.block_proj = nn.LazyLinear(hidden_dim)
        self.metro_proj = nn.LazyLinear(hidden_dim)
        self.road_proj = nn.LazyLinear(hidden_dim)
        self.relation_layer = RelationFusionLayer(hidden_dim, conv_kind="sage", use_attention=True)
        self.hyper_conv = HypergraphConv(hidden_dim, hidden_dim, use_attention=False)
        self.missing_embed = nn.Embedding(2, hidden_dim)
        self.context_gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.spatial_proj = nn.Linear(hidden_dim * 3, hidden_dim)
        self.spatial_norm = nn.LayerNorm(hidden_dim)
        self.temporal_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.temporal_attn = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        self.temporal_fuse = nn.Linear(hidden_dim * 2, hidden_dim)
        self.temporal_norm = nn.LayerNorm(hidden_dim)
        if dual_head:
            self.morph_head = OutputHead(hidden_dim, morph_dim)
            self.poi_head = OutputHead(hidden_dim, poi_dim)
            self.shared_head = None
        else:
            self.morph_head = None
            self.poi_head = None
            self.shared_head = OutputHead(hidden_dim, morph_dim + poi_dim)

    def _snapshot_embedding(self, snapshot: Any) -> torch.Tensor:
        block_x = F.relu(self.block_proj(snapshot.block_x))
        metro_x = F.relu(self.metro_proj(snapshot.metro_x)) if snapshot.metro_x is not None else None
        road_x = F.relu(self.road_proj(snapshot.road_x)) if snapshot.road_x is not None else None

        fused, _ = self.relation_layer(block_x, metro_x, road_x, snapshot)
        hyperedge_index = _star_hyperedge_index(snapshot.block_edge_index, fused.size(0))
        higher = F.relu(self.hyper_conv(fused, hyperedge_index))
        if not self.use_hyper:
            higher = fused

        if self.use_missing:
            missing_token = self.missing_embed(snapshot.missing_mask.long())
        else:
            missing_token = torch.zeros_like(fused)

        gate = torch.sigmoid(self.context_gate(torch.cat([fused, higher, missing_token], dim=-1)))
        mixed = gate * higher + (1.0 - gate) * fused
        spatial = self.spatial_norm(F.relu(self.spatial_proj(torch.cat([fused, mixed, missing_token], dim=-1))) + fused)
        return spatial

    def _fuse_sequence(self, snapshots: list[Any]) -> torch.Tensor:
        hidden = None
        outputs: list[torch.Tensor] = []
        for snapshot in snapshots:
            step = self._snapshot_embedding(snapshot)
            if hidden is None:
                hidden = step.new_zeros(step.shape)
            hidden = self.temporal_gru(step, hidden)
            outputs.append(hidden + step)
        seq = torch.stack(outputs, dim=1)
        if self.use_temporal_attention:
            attn_out, _ = self.temporal_attn(seq, seq, seq, need_weights=False)
        else:
            attn_out = torch.zeros_like(seq)
        fused = self.temporal_norm(F.relu(self.temporal_fuse(torch.cat([seq, attn_out], dim=-1))) + seq)
        return fused

    def _decode(self, rep: torch.Tensor) -> torch.Tensor:
        if self.shared_head is not None:
            return self.shared_head(rep)
        morph = self.morph_head(rep)
        poi = self.poi_head(rep)
        return torch.cat([morph, poi], dim=-1)

    def forward_task1(self, snapshots: list[Any]) -> torch.Tensor:
        seq = self._fuse_sequence(snapshots)
        pooled = 0.5 * (seq.mean(dim=1) + seq[:, -1, :])
        return self._decode(pooled)

    def forward_task2(self, snapshots: list[Any]) -> torch.Tensor:
        seq = self._fuse_sequence(snapshots)
        flat = seq.reshape(-1, seq.size(-1))
        pred = self._decode(flat)
        return pred.reshape(seq.size(0), seq.size(1), -1)


def build_recent_model(
    model_name: str,
    output_dim: int,
    use_metro: bool = True,
    use_road: bool = True,
    hidden_dim: int = 128,
    morph_dim: int | None = None,
    poi_dim: int | None = None,
) -> nn.Module:
    if model_name == "GeoHG":
        return GeoHGAdaptedModel(hidden_dim=hidden_dim, output_dim=output_dim)
    if model_name == "HetGFD":
        return HetGFDAdaptedModel(hidden_dim=hidden_dim, output_dim=output_dim)
    if model_name == "SEHTGNN":
        num_relations = 1 + int(use_metro) + int(use_road)
        return SEHTGNNAdaptedModel(hidden_dim=hidden_dim, output_dim=output_dim, num_relations=num_relations)
    if model_name == "HHGT":
        return HHGTAdaptedModel(hidden_dim=hidden_dim, output_dim=output_dim)
    if model_name == "HTHGN":
        return HTHGNAdaptedModel(hidden_dim=hidden_dim, output_dim=output_dim)
    if model_name.startswith("MARTHGNN"):
        if morph_dim is None or poi_dim is None:
            raise ValueError("MARTHGNN requires morph_dim and poi_dim.")
        return MARTHGNNModel(
            hidden_dim=hidden_dim,
            morph_dim=morph_dim,
            poi_dim=poi_dim,
            use_missing=model_name != "MARTHGNN_NO_MISSING",
            use_hyper=model_name != "MARTHGNN_NO_HYPER",
            use_temporal_attention=model_name != "MARTHGNN_NO_TEMPATTN",
            dual_head=model_name != "MARTHGNN_SHARED_HEAD",
        )
    raise ValueError(f"Unsupported recent model: {model_name}")
