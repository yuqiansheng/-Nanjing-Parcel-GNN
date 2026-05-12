from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .constants import (
    BLOCK_ADJ_TEMPLATE,
    BLOCK_CATEGORICAL_COLS,
    BLOCK_CODE_COL,
    BLOCK_ID_COL,
    BLOCK_METRO_EDGE_TEMPLATE,
    BLOCK_NUMERIC_COLS,
    BLOCK_POI_TEMPLATE,
    BLOCK_PROP_TEMPLATE,
    BLOCK_ROAD_EDGE_TEMPLATE,
    COMMON_POI_TYPES,
    HISTORY_YEARS,
    METRO_FEATURE_TEMPLATE,
    POI_BLOCK_COL,
    POI_GROUP_COL,
    ROAD_FEATURE_TEMPLATE,
    TARGET_YEAR,
    YEARS,
)


@dataclass
class DatasetBundle:
    block_ids: list[str]
    poi_types: list[str]
    block_features: torch.Tensor
    metro_features: torch.Tensor
    road_features: torch.Tensor
    target: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    label_mask: torch.Tensor
    relation_edges: dict[str, torch.Tensor]
    metro_ids: list[str]
    road_ids: list[str]


def _read_prop(year: int) -> pd.DataFrame:
    return pd.read_csv(str(BLOCK_PROP_TEMPLATE).format(year=year))


def _read_poi(year: int) -> pd.DataFrame:
    return pd.read_csv(str(BLOCK_POI_TEMPLATE).format(year=year))


def _read_adj(year: int) -> pd.DataFrame:
    return pd.read_csv(str(BLOCK_ADJ_TEMPLATE).format(year=year))


def _zscore(array: np.ndarray) -> np.ndarray:
    mean = np.nanmean(array, axis=0, keepdims=True)
    std = np.nanstd(array, axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return (array - mean) / std


def _one_hot_frame(values: pd.Series, vocab: list[str]) -> np.ndarray:
    vocab_index = {name: i for i, name in enumerate(vocab)}
    out = np.zeros((len(values), len(vocab)), dtype=np.float32)
    for row_index, value in enumerate(values.fillna("UNK").astype(str).tolist()):
        mapped = vocab_index.get(value, vocab_index["UNK"])
        out[row_index, mapped] = 1.0
    return out


def _build_category_vocab(prop_frames: dict[int, pd.DataFrame]) -> dict[str, list[str]]:
    vocab = {}
    for col in BLOCK_CATEGORICAL_COLS:
        values = {"UNK"}
        for frame in prop_frames.values():
            values.update(frame[col].fillna("UNK").astype(str).tolist())
        vocab[col] = sorted(values)
    return vocab


def _build_poi_ratio(df_poi: pd.DataFrame, block_ids: list[str]) -> np.ndarray:
    filtered = df_poi[df_poi[POI_GROUP_COL].isin(COMMON_POI_TYPES)].copy()
    count_table = (
        filtered.groupby([POI_BLOCK_COL, POI_GROUP_COL]).size().unstack(fill_value=0.0)
    )
    count_table = count_table.reindex(index=block_ids, columns=COMMON_POI_TYPES, fill_value=0.0)
    matrix = count_table.to_numpy(dtype=np.float32)
    row_sum = matrix.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0.0] = 1.0
    return matrix / row_sum


def _sanitize_numeric(series: pd.Series) -> pd.Series:
    if series.dtype == object:
        cleaned = (
            series.astype(str)
            .str.replace(",", "", regex=False)
            .str.replace("米", "", regex=False)
            .str.strip()
        )
        return pd.to_numeric(cleaned, errors="coerce")
    return pd.to_numeric(series, errors="coerce")


def _build_block_sequence_features(
    prop_frames: dict[int, pd.DataFrame],
    poi_frames: dict[int, pd.DataFrame],
    block_ids: list[str],
) -> np.ndarray:
    category_vocab = _build_category_vocab(prop_frames)
    features_per_year: list[np.ndarray] = []

    for year in YEARS:
        frame = prop_frames[year].copy()
        frame = frame.drop_duplicates(subset=[BLOCK_ID_COL]).set_index(BLOCK_ID_COL)
        frame = frame.reindex(block_ids)

        numeric = frame[BLOCK_NUMERIC_COLS].apply(_sanitize_numeric)
        numeric_array = numeric.fillna(0.0).to_numpy(dtype=np.float32)
        numeric_array = _zscore(numeric_array)

        cat_parts = []
        for col in BLOCK_CATEGORICAL_COLS:
            cat_parts.append(_one_hot_frame(frame[col], category_vocab[col]))
        cat_array = np.concatenate(cat_parts, axis=1).astype(np.float32)

        if year in HISTORY_YEARS:
            poi_ratio = _build_poi_ratio(poi_frames[year], block_ids)
        else:
            poi_ratio = np.zeros((len(block_ids), len(COMMON_POI_TYPES)), dtype=np.float32)

        year_feature = np.concatenate([numeric_array, cat_array, poi_ratio], axis=1)
        features_per_year.append(year_feature)

    return np.stack(features_per_year, axis=1).astype(np.float32)


def _build_static_node_features(
    frame: pd.DataFrame,
    id_col: str,
    length_col: str,
    point_col: str | None,
) -> tuple[list[str], np.ndarray]:
    numeric_cols = [length_col, "最小经度", "最大经度", "最小纬度", "最大纬度"]
    work = frame.copy()
    for col in numeric_cols:
        work[col] = _sanitize_numeric(work[col])
    work["中心经度"] = (work["最小经度"] + work["最大经度"]) / 2.0
    work["中心纬度"] = (work["最小纬度"] + work["最大纬度"]) / 2.0
    work["经度跨度"] = work["最大经度"] - work["最小经度"]
    work["纬度跨度"] = work["最大纬度"] - work["最小纬度"]
    if point_col is not None:
        work["坐标点数量"] = (
            work[point_col].fillna("").astype(str).str.count(r"\(").astype(np.float32)
        )
    else:
        work["坐标点数量"] = 0.0

    feature_cols = [
        length_col,
        "中心经度",
        "中心纬度",
        "经度跨度",
        "纬度跨度",
        "坐标点数量",
    ]
    feature_array = work[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
    feature_array = _zscore(feature_array)
    return work[id_col].astype(str).tolist(), feature_array


def _build_relation_edges(
    frame: pd.DataFrame,
    src_col: str,
    dst_col: str,
    src_index: dict[str, int],
    dst_index: dict[str, int],
) -> torch.Tensor:
    src_nodes = []
    dst_nodes = []
    for src_id, dst_id in frame[[src_col, dst_col]].astype(str).itertuples(index=False):
        if src_id in src_index and dst_id in dst_index:
            src_nodes.append(src_index[src_id])
            dst_nodes.append(dst_index[dst_id])
    if not src_nodes:
        return torch.zeros((2, 0), dtype=torch.long)
    return torch.tensor([src_nodes, dst_nodes], dtype=torch.long)


def _split_label_mask(
    label_mask: torch.Tensor,
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    labeled_index = torch.where(label_mask)[0].cpu().numpy()
    rng.shuffle(labeled_index)

    n_labeled = len(labeled_index)
    n_train = int(n_labeled * train_ratio)
    n_val = int(n_labeled * val_ratio)

    train_ids = labeled_index[:n_train]
    val_ids = labeled_index[n_train : n_train + n_val]
    test_ids = labeled_index[n_train + n_val :]

    train_mask = torch.zeros_like(label_mask, dtype=torch.bool)
    val_mask = torch.zeros_like(label_mask, dtype=torch.bool)
    test_mask = torch.zeros_like(label_mask, dtype=torch.bool)

    train_mask[train_ids] = True
    val_mask[val_ids] = True
    test_mask[test_ids] = True
    return train_mask, val_mask, test_mask


def build_dataset(
    seed: int = 42,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> DatasetBundle:
    prop_frames = {year: _read_prop(year) for year in YEARS}
    poi_frames = {year: _read_poi(year) for year in YEARS}

    ref_frame = prop_frames[TARGET_YEAR].drop_duplicates(subset=[BLOCK_ID_COL]).copy()
    block_ids = ref_frame[BLOCK_ID_COL].astype(str).tolist()
    block_index = {block_id: idx for idx, block_id in enumerate(block_ids)}

    block_features = _build_block_sequence_features(prop_frames, poi_frames, block_ids)
    target = _build_poi_ratio(poi_frames[TARGET_YEAR], block_ids)
    target_tensor = torch.tensor(target, dtype=torch.float32)
    label_mask = target_tensor.sum(dim=1) > 0
    train_mask, val_mask, test_mask = _split_label_mask(
        label_mask=label_mask,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )

    adj_frame = _read_adj(TARGET_YEAR)
    block_block_edges = _build_relation_edges(
        frame=adj_frame,
        src_col="From",
        dst_col="To",
        src_index=block_index,
        dst_index=block_index,
    )
    if block_block_edges.shape[1] > 0:
        reversed_block_edges = block_block_edges[[1, 0], :]
        block_block_edges = torch.cat([block_block_edges, reversed_block_edges], dim=1)

    metro_frame = pd.read_csv(str(METRO_FEATURE_TEMPLATE).format(year=TARGET_YEAR))
    road_frame = pd.read_csv(str(ROAD_FEATURE_TEMPLATE).format(year=TARGET_YEAR))
    metro_ids, metro_features = _build_static_node_features(
        frame=metro_frame,
        id_col="地铁ID",
        length_col="长度（米）",
        point_col="经纬度坐标列表",
    )
    road_ids, road_features = _build_static_node_features(
        frame=road_frame,
        id_col="道路ID",
        length_col="长度（米）",
        point_col="经纬度坐标点列表",
    )
    metro_index = {node_id: idx for idx, node_id in enumerate(metro_ids)}
    road_index = {node_id: idx for idx, node_id in enumerate(road_ids)}

    block_metro_frame = pd.read_excel(str(BLOCK_METRO_EDGE_TEMPLATE).format(year=TARGET_YEAR))
    block_road_frame = pd.read_excel(str(BLOCK_ROAD_EDGE_TEMPLATE).format(year=TARGET_YEAR))

    metro_to_block = _build_relation_edges(
        frame=block_metro_frame,
        src_col="DITIEZHANDIAN_ID",
        dst_col="DIKUAI_ID",
        src_index=metro_index,
        dst_index=block_index,
    )
    block_to_metro = metro_to_block[[1, 0], :] if metro_to_block.shape[1] > 0 else torch.zeros((2, 0), dtype=torch.long)

    road_to_block = _build_relation_edges(
        frame=block_road_frame,
        src_col="DAOLU",
        dst_col="DIKUAI",
        src_index=road_index,
        dst_index=block_index,
    )
    block_to_road = road_to_block[[1, 0], :] if road_to_block.shape[1] > 0 else torch.zeros((2, 0), dtype=torch.long)

    relation_edges = {
        "block_to_block": block_block_edges,
        "metro_to_block": metro_to_block,
        "block_to_metro": block_to_metro,
        "road_to_block": road_to_block,
        "block_to_road": block_to_road,
    }

    return DatasetBundle(
        block_ids=block_ids,
        poi_types=COMMON_POI_TYPES,
        block_features=torch.tensor(block_features, dtype=torch.float32),
        metro_features=torch.tensor(metro_features, dtype=torch.float32),
        road_features=torch.tensor(road_features, dtype=torch.float32),
        target=target_tensor,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        label_mask=label_mask,
        relation_edges=relation_edges,
        metro_ids=metro_ids,
        road_ids=road_ids,
    )
