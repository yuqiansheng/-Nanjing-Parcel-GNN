from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.nn import APPNP, GATv2Conv, GINConv, SGConv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GNN_LAND_USE_DIR = PROJECT_ROOT / "GNN-land-use"
if str(GNN_LAND_USE_DIR) not in sys.path:
    sys.path.append(str(GNN_LAND_USE_DIR))

from models import GATModel, GCNModel, GraphSAGEModel, NNModel, RGCNModel  # type: ignore  # noqa: E402


MODEL_INFO: dict[str, dict[str, str]] = {
    "NN": {
        "name": "多层感知机",
        "family": "MLP",
        "note": "无图结构对照基线，只依赖节点自身特征。",
        "source": "GNN-land-use",
    },
    "GCN": {
        "name": "图卷积网络",
        "family": "Message Passing",
        "note": "经典邻域平均传播基线，适合观察局部平滑效果。",
        "source": "GNN-land-use",
    },
    "GraphSAGE": {
        "name": "GraphSAGE 图采样聚合网络",
        "family": "Neighborhood Aggregation",
        "note": "经典邻域聚合基线，兼顾自身特征与邻域摘要。",
        "source": "GNN-land-use",
    },
    "GAT": {
        "name": "图注意力网络",
        "family": "Attention",
        "note": "经典注意力图模型，能自动区分关键邻居。",
        "source": "GNN-land-use",
    },
    "RGCN": {
        "name": "关系图卷积网络",
        "family": "Relational GNN",
        "note": "显式区分地块、地铁、道路等不同关系类型。",
        "source": "GNN-land-use",
    },
    "GIN": {
        "name": "图同构网络",
        "family": "Expressive GNN",
        "note": "经典强表达能力基线，适合检验更强邻域判别能力。",
        "source": "Local PyG baseline",
    },
    "SGC": {
        "name": "简化图卷积网络",
        "family": "Lightweight Propagation",
        "note": "极简传播基线，用少量参数测试图传播本身是否有效。",
        "source": "Local PyG baseline",
    },
    "APPNP": {
        "name": "个性化 PageRank 传播网络",
        "family": "Propagation",
        "note": "先预测再传播，适合检验长程扩散对补全任务的帮助。",
        "source": "Local PyG baseline",
    },
    "GATv2": {
        "name": "GATv2 图注意力网络",
        "family": "Attention",
        "note": "相对更新的注意力基线，用于和原始 GAT 对照。",
        "source": "Local PyG baseline",
    },
}

# Keep a compact set of stronger classic baselines as anchors.
# We intentionally retire weaker / redundant baselines such as GCN, SGC,
# APPNP, and the older GAT from the default training suite.
MODEL_ORDER = [
    "NN",
]


class GINModel(torch.nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        mlp1 = torch.nn.Sequential(
            torch.nn.Linear(in_channels, hidden_channels),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_channels, hidden_channels),
        )
        mlp2 = torch.nn.Sequential(
            torch.nn.Linear(hidden_channels, hidden_channels),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_channels, hidden_channels),
        )
        self.conv1 = GINConv(mlp1, train_eps=True)
        self.conv2 = GINConv(mlp2, train_eps=True)
        self.lin = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.conv2(x, edge_index).relu()
        return self.lin(x)


class SGCModel(torch.nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        del hidden_channels
        self.conv = SGConv(in_channels, out_channels, K=2, cached=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.conv(x, edge_index)


class APPNPModel(torch.nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.lin1 = torch.nn.Linear(in_channels, hidden_channels)
        self.lin2 = torch.nn.Linear(hidden_channels, out_channels)
        self.prop = APPNP(K=10, alpha=0.1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.lin2(x)
        return self.prop(x, edge_index)


class GATv2Model(torch.nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = GATv2Conv(in_channels, hidden_channels, heads=2)
        self.conv2 = GATv2Conv(hidden_channels * 2, hidden_channels, heads=1)
        self.lin = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.conv2(x, edge_index).relu()
        return self.lin(x)


def build_model(model_name: str, input_dim: int, hidden_dim: int, output_dim: int, num_relations: int = 5) -> torch.nn.Module:
    if model_name == "NN":
        return NNModel(input_dim, hidden_dim, output_dim)
    if model_name == "GCN":
        return GCNModel(input_dim, hidden_dim, output_dim)
    if model_name == "GraphSAGE":
        return GraphSAGEModel(input_dim, hidden_dim, output_dim)
    if model_name == "GAT":
        return GATModel(input_dim, hidden_dim, output_dim)
    if model_name == "RGCN":
        return RGCNModel(input_dim, hidden_dim, output_dim, num_relations=num_relations)
    if model_name == "GIN":
        return GINModel(input_dim, hidden_dim, output_dim)
    if model_name == "SGC":
        return SGCModel(input_dim, hidden_dim, output_dim)
    if model_name == "APPNP":
        return APPNPModel(input_dim, hidden_dim, output_dim)
    if model_name == "GATv2":
        return GATv2Model(input_dim, hidden_dim, output_dim)
    raise ValueError(f"Unsupported model: {model_name}")
