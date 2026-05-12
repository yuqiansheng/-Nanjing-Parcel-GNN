from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

try:
    from .nanjing_hetero_stgnn.constants import (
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
        GEOMETRY_LENGTH_COL,
        HISTORY_YEARS,
        MAX_LAT_COL,
        MAX_LON_COL,
        METRO_FEATURE_TEMPLATE,
        METRO_ID_COL,
        METRO_POINTS_COL,
        MIN_LAT_COL,
        MIN_LON_COL,
        OUTPUT_ROOT,
        PROJECT_ROOT,
        ROAD_FEATURE_TEMPLATE,
        ROAD_ID_COL,
        ROAD_POINTS_COL,
        TARGET_YEAR,
        YEARS,
    )
    from .graph_baselines import MODEL_INFO, MODEL_ORDER, build_model
    from .recent_graph_baselines import (
        RECENT_MODEL_INFO,
        RECENT_MODEL_ORDER,
        build_recent_model,
    )
except ImportError:
    from nanjing_hetero_stgnn.constants import (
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
        GEOMETRY_LENGTH_COL,
        HISTORY_YEARS,
        MAX_LAT_COL,
        MAX_LON_COL,
        METRO_FEATURE_TEMPLATE,
        METRO_ID_COL,
        METRO_POINTS_COL,
        MIN_LAT_COL,
        MIN_LON_COL,
        OUTPUT_ROOT,
        PROJECT_ROOT,
        ROAD_FEATURE_TEMPLATE,
        ROAD_ID_COL,
        ROAD_POINTS_COL,
        TARGET_YEAR,
        YEARS,
    )
    from graph_baselines import MODEL_INFO, MODEL_ORDER, build_model
    from recent_graph_baselines import (
        RECENT_MODEL_INFO,
        RECENT_MODEL_ORDER,
        build_recent_model,
    )


PROFESSIONAL_OUTPUT_DIR = OUTPUT_ROOT / "professional_demo"
TASK1_PREDICTION_DIR = PROFESSIONAL_OUTPUT_DIR / "task1_predictions"
DEFAULT_OUTPUT_SUBDIR = "professional_demo"
DEFAULT_TASK1_EPOCHS = 100
DEFAULT_TASK2_EPOCHS = 80
DEFAULT_TASK1_PATIENCE = 20
DEFAULT_TASK2_PATIENCE = 15
DEFAULT_TASK2_MASK_RATIO = 0.3
EARLY_STOP_MIN_DELTA = 1e-6

ALL_MODEL_INFO = {**MODEL_INFO, **RECENT_MODEL_INFO}
CLASSIC_MODEL_SET = set(MODEL_INFO)
RECENT_MODEL_SET = set(RECENT_MODEL_INFO)
MODEL_ZH = {key: info["name"] for key, info in ALL_MODEL_INFO.items()}
RECENT_TEMPORAL_MODEL_SET = {"SEHTGNN", "HTHGN"} | {
    name for name in RECENT_MODEL_INFO if name.startswith("MARTHGNN")
}
RECENT_TASK2_HPARAM_OVERRIDES = {
    name: {"hidden_dim": 192, "lr": 8e-4}
    for name in RECENT_MODEL_INFO
    if name.startswith("MARTHGNN")
}


@dataclass
class GraphTask:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    block_count: int
    metro_count: int
    road_count: int
    block_ids: list[str]
    target_morph: torch.Tensor
    target_poi: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    metadata: dict[str, Any]


@dataclass
class RelationSnapshot:
    block_x: torch.Tensor
    metro_x: torch.Tensor | None
    road_x: torch.Tensor | None
    block_edge_index: torch.Tensor
    metro_edge_index: torch.Tensor
    road_edge_index: torch.Tensor
    missing_mask: torch.Tensor
    block_ids: list[str]
    target_morph: torch.Tensor
    target_poi: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    metadata: dict[str, Any]


@dataclass
class TemporalTask1:
    snapshots: list[RelationSnapshot]
    block_ids: list[str]
    target_morph: torch.Tensor
    target_poi: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    metadata: dict[str, Any]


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


def _zscore(
    array: np.ndarray,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if mean is None:
        mean = np.nanmean(array, axis=0, keepdims=True)
    if std is None:
        std = np.nanstd(array, axis=0, keepdims=True)
    std = std.copy()
    std[std < 1e-8] = 1.0
    return (array - mean) / std, mean, std


def _one_hot_frame(values: pd.Series, vocab: list[str]) -> np.ndarray:
    vocab_index = {name: i for i, name in enumerate(vocab)}
    out = np.zeros((len(values), len(vocab)), dtype=np.float32)
    for row_index, value in enumerate(values.fillna("UNK").astype(str).tolist()):
        out[row_index, vocab_index.get(value, vocab_index["UNK"])] = 1.0
    return out


def _read_prop(year: int) -> pd.DataFrame:
    return pd.read_csv(str(BLOCK_PROP_TEMPLATE).format(year=year))


def _read_poi(year: int) -> pd.DataFrame:
    return pd.read_csv(str(BLOCK_POI_TEMPLATE).format(year=year))


def _read_adj(year: int) -> pd.DataFrame:
    return pd.read_csv(str(BLOCK_ADJ_TEMPLATE).format(year=year))


def _build_category_vocab(prop_frames: dict[int, pd.DataFrame]) -> dict[str, list[str]]:
    vocab = {}
    for col in BLOCK_CATEGORICAL_COLS:
        values = {"UNK"}
        for frame in prop_frames.values():
            values.update(frame[col].fillna("UNK").astype(str).tolist())
        vocab[col] = sorted(values)
    return vocab


def _poi_ratio_by_code(prop_frame: pd.DataFrame, poi_frame: pd.DataFrame, block_codes: list[str]) -> np.ndarray:
    work_prop = prop_frame[[BLOCK_CODE_COL, BLOCK_ID_COL]].drop_duplicates(subset=[BLOCK_CODE_COL]).copy()
    filtered = poi_frame[poi_frame["type1"].isin(COMMON_POI_TYPES)].copy()
    count_table = filtered.groupby([BLOCK_ID_COL, "type1"]).size().unstack(fill_value=0.0)
    count_table = count_table.reindex(columns=COMMON_POI_TYPES, fill_value=0.0)
    merged = work_prop.merge(count_table, left_on=BLOCK_ID_COL, right_index=True, how="left").fillna(0.0)
    merged = merged.drop_duplicates(subset=[BLOCK_CODE_COL]).set_index(BLOCK_CODE_COL).reindex(block_codes).fillna(0.0)
    matrix = merged[COMMON_POI_TYPES].to_numpy(dtype=np.float32)
    row_sum = matrix.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0.0] = 1.0
    return matrix / row_sum


def _build_block_feature_frame(
    prop_frame: pd.DataFrame,
    poi_frame: pd.DataFrame,
    block_codes: list[str],
    category_vocab: dict[str, list[str]],
) -> tuple[np.ndarray, np.ndarray]:
    frame = prop_frame.drop_duplicates(subset=[BLOCK_CODE_COL]).set_index(BLOCK_CODE_COL).reindex(block_codes)
    numeric = frame[BLOCK_NUMERIC_COLS].apply(_sanitize_numeric).fillna(0.0).to_numpy(dtype=np.float32)
    numeric_norm, mean, std = _zscore(numeric)
    cat_parts = [_one_hot_frame(frame[col], category_vocab[col]) for col in BLOCK_CATEGORICAL_COLS]
    cat_array = np.concatenate(cat_parts, axis=1).astype(np.float32)
    poi_array = _poi_ratio_by_code(prop_frame, poi_frame, block_codes)
    features = np.concatenate([numeric_norm, cat_array, poi_array], axis=1).astype(np.float32)
    return features, np.concatenate([mean.squeeze(0), std.squeeze(0)]).astype(np.float32)


def _build_target_morph(prop_frame: pd.DataFrame, block_codes: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = prop_frame.drop_duplicates(subset=[BLOCK_CODE_COL]).set_index(BLOCK_CODE_COL).reindex(block_codes)
    numeric = frame[BLOCK_NUMERIC_COLS].apply(_sanitize_numeric).fillna(0.0).to_numpy(dtype=np.float32)
    numeric_norm, mean, std = _zscore(numeric)
    return numeric_norm.astype(np.float32), mean.squeeze(0).astype(np.float32), std.squeeze(0).astype(np.float32)


def _build_static_node_features(frame: pd.DataFrame, id_col: str, point_col: str) -> tuple[list[str], np.ndarray]:
    work = frame.copy()
    work[GEOMETRY_LENGTH_COL] = _sanitize_numeric(work[GEOMETRY_LENGTH_COL])
    for col in [MIN_LON_COL, MAX_LON_COL, MIN_LAT_COL, MAX_LAT_COL]:
        work[col] = _sanitize_numeric(work[col])
    work["中心经度"] = (work[MIN_LON_COL] + work[MAX_LON_COL]) / 2.0
    work["中心纬度"] = (work[MIN_LAT_COL] + work[MAX_LAT_COL]) / 2.0
    work["经度跨度"] = work[MAX_LON_COL] - work[MIN_LON_COL]
    work["纬度跨度"] = work[MAX_LAT_COL] - work[MIN_LAT_COL]
    work["坐标点数量"] = work[point_col].fillna("").astype(str).str.count(r"\(").astype(np.float32)
    feature_cols = [GEOMETRY_LENGTH_COL, "中心经度", "中心纬度", "经度跨度", "纬度跨度", "坐标点数量"]
    feature_array = work[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
    feature_array, _, _ = _zscore(feature_array)
    return work[id_col].astype(str).tolist(), feature_array.astype(np.float32)


def _build_graph_edges(
    block_ids: list[str],
    metro_ids: list[str],
    road_ids: list[str],
    adj_frame: pd.DataFrame,
    block_metro_frame: pd.DataFrame | None,
    block_road_frame: pd.DataFrame | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    block_index = {node_id: i for i, node_id in enumerate(block_ids)}
    metro_offset = len(block_ids)
    road_offset = len(block_ids) + len(metro_ids)
    metro_index = {node_id: metro_offset + i for i, node_id in enumerate(metro_ids)}
    road_index = {node_id: road_offset + i for i, node_id in enumerate(road_ids)}

    src_nodes: list[int] = []
    dst_nodes: list[int] = []
    edge_types: list[int] = []

    for src, dst in adj_frame[["From", "To"]].astype(str).itertuples(index=False):
        if src in block_index and dst in block_index:
            src_nodes.extend([block_index[src], block_index[dst]])
            dst_nodes.extend([block_index[dst], block_index[src]])
            edge_types.extend([0, 0])

    if block_metro_frame is not None and metro_ids:
        for metro_id, block_id in block_metro_frame[["DITIEZHANDIAN_ID", "DIKUAI_ID"]].astype(str).itertuples(index=False):
            if metro_id in metro_index and block_id in block_index:
                src_nodes.extend([metro_index[metro_id], block_index[block_id]])
                dst_nodes.extend([block_index[block_id], metro_index[metro_id]])
                edge_types.extend([1, 2])

    if block_road_frame is not None and road_ids:
        for road_id, block_id in block_road_frame[["DAOLU", "DIKUAI"]].astype(str).itertuples(index=False):
            if road_id in road_index and block_id in block_index:
                src_nodes.extend([road_index[road_id], block_index[block_id]])
                dst_nodes.extend([block_index[block_id], road_index[road_id]])
                edge_types.extend([3, 4])

    if not src_nodes:
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0,), dtype=torch.long)

    edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
    edge_type = torch.tensor(edge_types, dtype=torch.long)
    return edge_index, edge_type


def _mask_split(
    n_items: int,
    seed: int,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    indices = np.arange(n_items)
    rng.shuffle(indices)
    n_train = int(n_items * train_ratio)
    n_val = int(n_items * val_ratio)
    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]
    train_mask = torch.zeros(n_items, dtype=torch.bool)
    val_mask = torch.zeros(n_items, dtype=torch.bool)
    test_mask = torch.zeros(n_items, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True
    return train_mask, val_mask, test_mask


def _empty_node_features() -> np.ndarray:
    return np.zeros((0, 1), dtype=np.float32)


def _pad_feature_blocks(*arrays: np.ndarray) -> torch.Tensor:
    max_dim = max(array.shape[1] for array in arrays)

    def pad(array: np.ndarray) -> np.ndarray:
        if array.shape[1] == max_dim:
            return array
        pad_width = max_dim - array.shape[1]
        return np.pad(array, ((0, 0), (0, pad_width)), mode="constant")

    all_features = np.concatenate([pad(array) for array in arrays], axis=0)
    return torch.tensor(all_features, dtype=torch.float32)


def _build_variant_label(use_metro: bool, use_road: bool) -> str:
    if use_metro and use_road:
        return "完整异构图"
    if not use_metro and not use_road:
        return "仅地块邻接图"
    if use_metro and not use_road:
        return "地块+地铁图"
    return "地块+道路图"


def _set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _empty_edge_index() -> torch.Tensor:
    return torch.empty((2, 0), dtype=torch.long)


def _build_relation_edges(
    block_ids: list[str],
    metro_ids: list[str],
    road_ids: list[str],
    adj_frame: pd.DataFrame,
    block_metro_frame: pd.DataFrame | None,
    block_road_frame: pd.DataFrame | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    block_index = {node_id: i for i, node_id in enumerate(block_ids)}
    metro_index = {node_id: i for i, node_id in enumerate(metro_ids)}
    road_index = {node_id: i for i, node_id in enumerate(road_ids)}

    block_src: list[int] = []
    block_dst: list[int] = []
    metro_src: list[int] = []
    metro_dst: list[int] = []
    road_src: list[int] = []
    road_dst: list[int] = []

    for src, dst in adj_frame[["From", "To"]].astype(str).itertuples(index=False):
        if src in block_index and dst in block_index:
            block_src.extend([block_index[src], block_index[dst]])
            block_dst.extend([block_index[dst], block_index[src]])

    if block_metro_frame is not None and metro_ids:
        for metro_id, block_id in block_metro_frame[["DITIEZHANDIAN_ID", "DIKUAI_ID"]].astype(str).itertuples(index=False):
            if metro_id in metro_index and block_id in block_index:
                metro_src.append(metro_index[metro_id])
                metro_dst.append(block_index[block_id])

    if block_road_frame is not None and road_ids:
        for road_id, block_id in block_road_frame[["DAOLU", "DIKUAI"]].astype(str).itertuples(index=False):
            if road_id in road_index and block_id in block_index:
                road_src.append(road_index[road_id])
                road_dst.append(block_index[block_id])

    block_edge_index = torch.tensor([block_src, block_dst], dtype=torch.long) if block_src else _empty_edge_index()
    metro_edge_index = torch.tensor([metro_src, metro_dst], dtype=torch.long) if metro_src else _empty_edge_index()
    road_edge_index = torch.tensor([road_src, road_dst], dtype=torch.long) if road_src else _empty_edge_index()
    return block_edge_index, metro_edge_index, road_edge_index


def _build_relation_snapshot(
    year: int,
    block_codes: list[str],
    category_vocab: dict[str, list[str]],
    use_metro: bool,
    use_road: bool,
    block_feature_mode: str = "single_year",
    masked_indices: np.ndarray | None = None,
    block_masks: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> RelationSnapshot:
    prop_frames = {y: _read_prop(y) for y in YEARS}
    poi_frames = {y: _read_poi(y) for y in YEARS}
    current_prop = prop_frames[year]
    current_poi = poi_frames[year]
    current_frame = current_prop.drop_duplicates(subset=[BLOCK_CODE_COL]).set_index(BLOCK_CODE_COL).reindex(block_codes).reset_index()
    block_ids = current_frame[BLOCK_ID_COL].astype(str).tolist()

    if block_feature_mode == "history_concat":
        block_feature_parts = []
        for hist_year in HISTORY_YEARS:
            hist_features, _ = _build_block_feature_frame(
                prop_frame=prop_frames[hist_year],
                poi_frame=poi_frames[hist_year],
                block_codes=block_codes,
                category_vocab=category_vocab,
            )
            block_feature_parts.append(hist_features)
        block_features = np.concatenate(block_feature_parts, axis=1).astype(np.float32)
    else:
        block_features, _ = _build_block_feature_frame(
            current_prop,
            current_poi,
            block_codes,
            category_vocab,
        )

    target_morph, morph_mean, morph_std = _build_target_morph(current_prop, block_codes)
    target_poi = _poi_ratio_by_code(current_prop, current_poi, block_codes)

    if use_metro:
        metro_frame = pd.read_csv(str(METRO_FEATURE_TEMPLATE).format(year=year))
        metro_ids, metro_features = _build_static_node_features(metro_frame, METRO_ID_COL, METRO_POINTS_COL)
        block_metro_frame = pd.read_excel(str(BLOCK_METRO_EDGE_TEMPLATE).format(year=year))
    else:
        metro_ids, metro_features = [], _empty_node_features()
        block_metro_frame = None

    if use_road:
        road_frame = pd.read_csv(str(ROAD_FEATURE_TEMPLATE).format(year=year))
        road_ids, road_features = _build_static_node_features(road_frame, ROAD_ID_COL, ROAD_POINTS_COL)
        block_road_frame = pd.read_excel(str(BLOCK_ROAD_EDGE_TEMPLATE).format(year=year))
    else:
        road_ids, road_features = [], _empty_node_features()
        block_road_frame = None

    block_edge_index, metro_edge_index, road_edge_index = _build_relation_edges(
        block_ids=block_ids,
        metro_ids=metro_ids,
        road_ids=road_ids,
        adj_frame=_read_adj(year),
        block_metro_frame=block_metro_frame,
        block_road_frame=block_road_frame,
    )

    block_x = torch.tensor(block_features, dtype=torch.float32)
    missing_mask = torch.zeros(len(block_ids), dtype=torch.bool)
    if masked_indices is not None and len(masked_indices) > 0:
        masked_tensor = torch.tensor(masked_indices, dtype=torch.long)
        block_x[masked_tensor] = 0.0
        missing_mask[masked_tensor] = True

    if block_masks is None:
        train_mask, val_mask, test_mask = _mask_split(len(block_ids), seed=42 + year)
    else:
        train_mask, val_mask, test_mask = block_masks

    return RelationSnapshot(
        block_x=block_x,
        metro_x=torch.tensor(metro_features, dtype=torch.float32) if use_metro else None,
        road_x=torch.tensor(road_features, dtype=torch.float32) if use_road else None,
        block_edge_index=block_edge_index,
        metro_edge_index=metro_edge_index,
        road_edge_index=road_edge_index,
        missing_mask=missing_mask,
        block_ids=block_ids,
        target_morph=torch.tensor(target_morph, dtype=torch.float32),
        target_poi=torch.tensor(target_poi, dtype=torch.float32),
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        metadata={
            "year": year,
            "morph_mean": morph_mean.tolist(),
            "morph_std": morph_std.tolist(),
            "graph_variant": _build_variant_label(use_metro, use_road),
            "use_metro": use_metro,
            "use_road": use_road,
            "block_feature_mode": block_feature_mode,
        },
    )


def build_task1_relation_graph(seed: int = 42, use_metro: bool = True, use_road: bool = True) -> RelationSnapshot:
    prop_frames = {year: _read_prop(year) for year in YEARS}
    category_vocab = _build_category_vocab(prop_frames)
    ref_frame = prop_frames[TARGET_YEAR].drop_duplicates(subset=[BLOCK_CODE_COL]).copy()
    block_codes = ref_frame[BLOCK_CODE_COL].astype(str).tolist()
    train_mask, val_mask, test_mask = _mask_split(len(block_codes), seed=seed)
    return _build_relation_snapshot(
        year=TARGET_YEAR,
        block_codes=block_codes,
        category_vocab=category_vocab,
        use_metro=use_metro,
        use_road=use_road,
        block_feature_mode="history_concat",
        block_masks=(train_mask, val_mask, test_mask),
    )


def build_task1_temporal_relation_task(seed: int = 42, use_metro: bool = True, use_road: bool = True) -> TemporalTask1:
    prop_frames = {year: _read_prop(year) for year in YEARS}
    poi_frames = {year: _read_poi(year) for year in YEARS}
    category_vocab = _build_category_vocab(prop_frames)
    ref_frame = prop_frames[TARGET_YEAR].drop_duplicates(subset=[BLOCK_CODE_COL]).copy()
    block_codes = ref_frame[BLOCK_CODE_COL].astype(str).tolist()
    block_ids = ref_frame[BLOCK_ID_COL].astype(str).tolist()
    snapshots = [
        _build_relation_snapshot(
            year=year,
            block_codes=block_codes,
            category_vocab=category_vocab,
            use_metro=use_metro,
            use_road=use_road,
            block_feature_mode="single_year",
        )
        for year in HISTORY_YEARS
    ]
    target_morph, morph_mean, morph_std = _build_target_morph(prop_frames[TARGET_YEAR], block_codes)
    target_poi = _poi_ratio_by_code(prop_frames[TARGET_YEAR], poi_frames[TARGET_YEAR], block_codes)
    train_mask, val_mask, test_mask = _mask_split(len(block_codes), seed=seed)
    return TemporalTask1(
        snapshots=snapshots,
        block_ids=block_ids,
        target_morph=torch.tensor(target_morph, dtype=torch.float32),
        target_poi=torch.tensor(target_poi, dtype=torch.float32),
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        metadata={
            "morph_mean": morph_mean.tolist(),
            "morph_std": morph_std.tolist(),
            "graph_variant": _build_variant_label(use_metro, use_road),
            "use_metro": use_metro,
            "use_road": use_road,
            "history_years": HISTORY_YEARS,
        },
    )


def build_task2_relation_snapshots(
    seed: int = 42,
    use_metro: bool = True,
    use_road: bool = True,
    mask_ratio: float = DEFAULT_TASK2_MASK_RATIO,
) -> list[RelationSnapshot]:
    prop_frames = {year: _read_prop(year) for year in YEARS}
    category_vocab = _build_category_vocab(prop_frames)
    ref_frame = prop_frames[TARGET_YEAR].drop_duplicates(subset=[BLOCK_CODE_COL]).copy()
    block_codes = ref_frame[BLOCK_CODE_COL].astype(str).tolist()
    snapshots: list[RelationSnapshot] = []

    for year in YEARS:
        rng = np.random.default_rng(seed + year)
        masked_pool = np.arange(len(block_codes))
        rng.shuffle(masked_pool)
        masked_size = int(len(block_codes) * mask_ratio)
        masked_indices = masked_pool[:masked_size]
        masked_train, masked_val, masked_test = _mask_split(len(masked_indices), seed=seed + year + 100)
        train_mask = torch.zeros(len(block_codes), dtype=torch.bool)
        val_mask = torch.zeros(len(block_codes), dtype=torch.bool)
        test_mask = torch.zeros(len(block_codes), dtype=torch.bool)
        masked_tensor = torch.tensor(masked_indices, dtype=torch.long)
        train_mask[masked_tensor[masked_train]] = True
        val_mask[masked_tensor[masked_val]] = True
        test_mask[masked_tensor[masked_test]] = True
        snapshots.append(
            _build_relation_snapshot(
                year=year,
                block_codes=block_codes,
                category_vocab=category_vocab,
                use_metro=use_metro,
                use_road=use_road,
                block_feature_mode="single_year",
                masked_indices=masked_indices,
                block_masks=(train_mask, val_mask, test_mask),
            )
        )
    return snapshots


def build_task1_dataset(seed: int = 42, use_metro: bool = True, use_road: bool = True) -> GraphTask:
    prop_frames = {year: _read_prop(year) for year in YEARS}
    poi_frames = {year: _read_poi(year) for year in YEARS}
    category_vocab = _build_category_vocab(prop_frames)

    ref_frame = prop_frames[TARGET_YEAR].drop_duplicates(subset=[BLOCK_CODE_COL]).copy()
    block_codes = ref_frame[BLOCK_CODE_COL].astype(str).tolist()
    block_ids = ref_frame[BLOCK_ID_COL].astype(str).tolist()

    block_feature_parts = []
    for year in HISTORY_YEARS:
        year_features, _ = _build_block_feature_frame(
            prop_frame=prop_frames[year],
            poi_frame=poi_frames[year],
            block_codes=block_codes,
            category_vocab=category_vocab,
        )
        block_feature_parts.append(year_features)
    block_features = np.concatenate(block_feature_parts, axis=1).astype(np.float32)

    target_morph, morph_mean, morph_std = _build_target_morph(prop_frames[TARGET_YEAR], block_codes)
    target_poi = _poi_ratio_by_code(prop_frames[TARGET_YEAR], poi_frames[TARGET_YEAR], block_codes)

    if use_metro:
        metro_frame = pd.read_csv(str(METRO_FEATURE_TEMPLATE).format(year=TARGET_YEAR))
        metro_ids, metro_features = _build_static_node_features(metro_frame, METRO_ID_COL, METRO_POINTS_COL)
        block_metro_frame = pd.read_excel(str(BLOCK_METRO_EDGE_TEMPLATE).format(year=TARGET_YEAR))
    else:
        metro_ids, metro_features = [], _empty_node_features()
        block_metro_frame = None

    if use_road:
        road_frame = pd.read_csv(str(ROAD_FEATURE_TEMPLATE).format(year=TARGET_YEAR))
        road_ids, road_features = _build_static_node_features(road_frame, ROAD_ID_COL, ROAD_POINTS_COL)
        block_road_frame = pd.read_excel(str(BLOCK_ROAD_EDGE_TEMPLATE).format(year=TARGET_YEAR))
    else:
        road_ids, road_features = [], _empty_node_features()
        block_road_frame = None

    adj_frame = _read_adj(TARGET_YEAR)
    edge_index, edge_type = _build_graph_edges(block_ids, metro_ids, road_ids, adj_frame, block_metro_frame, block_road_frame)

    x = _pad_feature_blocks(block_features, metro_features, road_features)
    train_mask, val_mask, test_mask = _mask_split(len(block_ids), seed=seed)

    metadata = {
        "task_name": "任务一：2015-2023 历史信息预测 2024 地块形态与功能",
        "block_codes": block_codes,
        "morph_mean": morph_mean.tolist(),
        "morph_std": morph_std.tolist(),
        "poi_types": COMMON_POI_TYPES,
        "feature_dim": int(x.shape[1]),
        "history_years": HISTORY_YEARS,
        "use_metro": use_metro,
        "use_road": use_road,
        "graph_variant": _build_variant_label(use_metro, use_road),
    }
    return GraphTask(
        x=x,
        edge_index=edge_index,
        edge_type=edge_type,
        block_count=len(block_ids),
        metro_count=len(metro_ids),
        road_count=len(road_ids),
        block_ids=block_ids,
        target_morph=torch.tensor(target_morph, dtype=torch.float32),
        target_poi=torch.tensor(target_poi, dtype=torch.float32),
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        metadata=metadata,
    )


def build_task2_snapshots(
    seed: int = 42,
    use_metro: bool = True,
    use_road: bool = True,
    mask_ratio: float = DEFAULT_TASK2_MASK_RATIO,
) -> list[GraphTask]:
    prop_frames = {year: _read_prop(year) for year in YEARS}
    poi_frames = {year: _read_poi(year) for year in YEARS}
    category_vocab = _build_category_vocab(prop_frames)
    ref_frame = prop_frames[TARGET_YEAR].drop_duplicates(subset=[BLOCK_CODE_COL]).copy()
    block_codes = ref_frame[BLOCK_CODE_COL].astype(str).tolist()

    snapshots: list[GraphTask] = []
    for year in YEARS:
        year_prop = prop_frames[year]
        year_poi = poi_frames[year]
        block_features, _ = _build_block_feature_frame(year_prop, year_poi, block_codes, category_vocab)
        target_morph, morph_mean, morph_std = _build_target_morph(year_prop, block_codes)
        target_poi = _poi_ratio_by_code(year_prop, year_poi, block_codes)

        current_frame = year_prop.drop_duplicates(subset=[BLOCK_CODE_COL]).set_index(BLOCK_CODE_COL).reindex(block_codes).reset_index()
        block_ids = current_frame[BLOCK_ID_COL].astype(str).tolist()

        if use_metro:
            metro_frame = pd.read_csv(str(METRO_FEATURE_TEMPLATE).format(year=year))
            metro_ids, metro_features = _build_static_node_features(metro_frame, METRO_ID_COL, METRO_POINTS_COL)
            block_metro_frame = pd.read_excel(str(BLOCK_METRO_EDGE_TEMPLATE).format(year=year))
        else:
            metro_ids, metro_features = [], _empty_node_features()
            block_metro_frame = None

        if use_road:
            road_frame = pd.read_csv(str(ROAD_FEATURE_TEMPLATE).format(year=year))
            road_ids, road_features = _build_static_node_features(road_frame, ROAD_ID_COL, ROAD_POINTS_COL)
            block_road_frame = pd.read_excel(str(BLOCK_ROAD_EDGE_TEMPLATE).format(year=year))
        else:
            road_ids, road_features = [], _empty_node_features()
            block_road_frame = None

        adj_frame = _read_adj(year)
        edge_index, edge_type = _build_graph_edges(block_ids, metro_ids, road_ids, adj_frame, block_metro_frame, block_road_frame)

        x_full = _pad_feature_blocks(block_features, metro_features, road_features)
        target_pool = np.arange(len(block_ids))
        rng = np.random.default_rng(seed + year)
        rng.shuffle(target_pool)
        masked_size = int(len(block_ids) * mask_ratio)
        masked_pool = target_pool[:masked_size]
        train_mask, val_mask, test_mask = _mask_split(len(masked_pool), seed=seed + year + 100)

        final_train_mask = torch.zeros(len(block_ids), dtype=torch.bool)
        final_val_mask = torch.zeros(len(block_ids), dtype=torch.bool)
        final_test_mask = torch.zeros(len(block_ids), dtype=torch.bool)
        final_train_mask[masked_pool[train_mask.numpy()]] = True
        final_val_mask[masked_pool[val_mask.numpy()]] = True
        final_test_mask[masked_pool[test_mask.numpy()]] = True

        x_masked = x_full.clone()
        masked_index = torch.tensor(masked_pool, dtype=torch.long)
        x_masked[masked_index] = 0.0

        snapshots.append(
            GraphTask(
                x=x_masked,
                edge_index=edge_index,
                edge_type=edge_type,
                block_count=len(block_ids),
                metro_count=len(metro_ids),
                road_count=len(road_ids),
                block_ids=block_ids,
                target_morph=torch.tensor(target_morph, dtype=torch.float32),
                target_poi=torch.tensor(target_poi, dtype=torch.float32),
                train_mask=final_train_mask,
                val_mask=final_val_mask,
                test_mask=final_test_mask,
                metadata={
                    "task_name": "任务二：相邻地块属性与 POI 补全",
                    "year": year,
                    "morph_mean": morph_mean.tolist(),
                    "morph_std": morph_std.tolist(),
                    "poi_types": COMMON_POI_TYPES,
                    "feature_dim": int(x_full.shape[1]),
                    "use_metro": use_metro,
                    "use_road": use_road,
                    "graph_variant": _build_variant_label(use_metro, use_road),
                },
            )
        )
    return snapshots


def _build_model(model_name: str, input_dim: int, hidden_dim: int, output_dim: int) -> torch.nn.Module:
    return build_model(model_name, input_dim, hidden_dim, output_dim, num_relations=5)


def _forward_model(
    model_name: str,
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if model_name == "RGCN":
        raw = model(x, edge_index, edge_type)
    else:
        raw = model(x, edge_index)
    return _split_raw_output(raw)


def _split_raw_output(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    morph_dim = len(BLOCK_NUMERIC_COLS)
    pred_morph = raw[:, :morph_dim]
    pred_poi = torch.softmax(raw[:, morph_dim:], dim=-1)
    return pred_morph, pred_poi


def _relation_snapshot_to_device(snapshot: RelationSnapshot, device: torch.device) -> RelationSnapshot:
    return RelationSnapshot(
        block_x=snapshot.block_x.to(device),
        metro_x=snapshot.metro_x.to(device) if snapshot.metro_x is not None else None,
        road_x=snapshot.road_x.to(device) if snapshot.road_x is not None else None,
        block_edge_index=snapshot.block_edge_index.to(device),
        metro_edge_index=snapshot.metro_edge_index.to(device),
        road_edge_index=snapshot.road_edge_index.to(device),
        missing_mask=snapshot.missing_mask.to(device),
        block_ids=snapshot.block_ids,
        target_morph=snapshot.target_morph.to(device),
        target_poi=snapshot.target_poi.to(device),
        train_mask=snapshot.train_mask.to(device),
        val_mask=snapshot.val_mask.to(device),
        test_mask=snapshot.test_mask.to(device),
        metadata=snapshot.metadata,
    )


def _build_prediction_frame(
    block_ids: list[str],
    pred_morph: torch.Tensor,
    pred_poi: torch.Tensor,
    target_morph: torch.Tensor,
    target_poi: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    morph_mean: np.ndarray,
    morph_std: np.ndarray,
) -> pd.DataFrame:
    pred_morph_np = pred_morph.detach().cpu().numpy()
    pred_poi_np = pred_poi.detach().cpu().numpy()
    target_morph_np = target_morph.detach().cpu().numpy()
    target_poi_np = target_poi.detach().cpu().numpy()

    pred_morph_raw = pred_morph_np * morph_std + morph_mean
    true_morph_raw = target_morph_np * morph_std + morph_mean

    prediction_df = pd.DataFrame({BLOCK_ID_COL: block_ids})
    for idx, col in enumerate(BLOCK_NUMERIC_COLS):
        prediction_df[f"actual_{col}"] = true_morph_raw[:, idx]
        prediction_df[f"pred_{col}"] = pred_morph_raw[:, idx]
        prediction_df[f"error_{col}"] = np.abs(pred_morph_raw[:, idx] - true_morph_raw[:, idx])

    for i, poi_name in enumerate(COMMON_POI_TYPES):
        prediction_df[f"actual_{poi_name}"] = target_poi_np[:, i]
        prediction_df[f"pred_{poi_name}"] = pred_poi_np[:, i]
        prediction_df[f"error_{poi_name}"] = np.abs(pred_poi_np[:, i] - target_poi_np[:, i])

    prediction_df["is_train"] = train_mask.detach().cpu().numpy().astype(int)
    prediction_df["is_val"] = val_mask.detach().cpu().numpy().astype(int)
    prediction_df["is_test"] = test_mask.detach().cpu().numpy().astype(int)
    return prediction_df


def _forward_recent_task1(
    model_name: str,
    model: torch.nn.Module,
    relation_snapshot: RelationSnapshot,
    temporal_snapshots: list[RelationSnapshot],
) -> tuple[torch.Tensor, torch.Tensor]:
    if model_name in RECENT_TEMPORAL_MODEL_SET:
        raw = model.forward_task1(temporal_snapshots)
    else:
        raw = model(relation_snapshot)
    return _split_raw_output(raw)


def _forward_recent_task2(
    model_name: str,
    model: torch.nn.Module,
    snapshots: list[RelationSnapshot],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if model_name in RECENT_TEMPORAL_MODEL_SET:
        raw = model.forward_task2(snapshots)
        return [_split_raw_output(raw[:, idx, :]) for idx in range(raw.shape[1])]
    return [_split_raw_output(model(snapshot)) for snapshot in snapshots]


def _prime_recent_model(
    model: torch.nn.Module,
    block_x: torch.Tensor,
    metro_x: torch.Tensor | None,
    road_x: torch.Tensor | None,
    device: torch.device,
) -> None:
    if hasattr(model, "block_proj"):
        model.block_proj(block_x[:1])
    if hasattr(model, "metro_proj"):
        metro_sample = metro_x[:1] if metro_x is not None and metro_x.numel() > 0 else torch.zeros((1, 1), device=device)
        model.metro_proj(metro_sample)
    if hasattr(model, "road_proj"):
        road_sample = road_x[:1] if road_x is not None and road_x.numel() > 0 else torch.zeros((1, 1), device=device)
        model.road_proj(road_sample)


def _combined_loss(
    pred_morph: torch.Tensor,
    pred_poi: torch.Tensor,
    target_morph: torch.Tensor,
    target_poi: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    eps = 1e-8
    morph_loss = F.mse_loss(pred_morph[mask], target_morph[mask])
    poi_loss = -(target_poi[mask] * torch.log(pred_poi[mask] + eps)).sum(dim=-1).mean()
    return morph_loss + poi_loss


def _metric_bundle(
    pred_morph: torch.Tensor,
    pred_poi: torch.Tensor,
    target_morph: torch.Tensor,
    target_poi: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    if int(mask.sum().item()) == 0:
        return {
            "morph_mae": 0.0,
            "poi_mae": 0.0,
            "poi_kl": 0.0,
            "overall_score": 0.0,
        }
    eps = 1e-8
    morph_mae = (pred_morph[mask] - target_morph[mask]).abs().mean().item()
    poi_mae = (pred_poi[mask] - target_poi[mask]).abs().mean().item()
    poi_kl = (
        target_poi[mask]
        * (torch.log(target_poi[mask] + eps) - torch.log(pred_poi[mask] + eps))
    ).sum(dim=-1).mean().item()
    return {
        "morph_mae": morph_mae,
        "poi_mae": poi_mae,
        "poi_kl": poi_kl,
        "overall_score": morph_mae + poi_mae,
    }


def _print_epoch_log(
    task_label: str,
    model_name: str,
    epoch_idx: int,
    epochs: int,
    loss_value: float,
    val_overall: float,
    val_morph: float | None = None,
    val_poi: float | None = None,
    best_score: float | None = None,
    best_epoch: int | None = None,
    wait_count: int | None = None,
    patience: int | None = None,
    improved: bool = False,
) -> None:
    metric_parts = [f"loss={loss_value:.4f}", f"val_overall={val_overall:.4f}"]
    if val_morph is not None:
        metric_parts.append(f"val_morph={val_morph:.4f}")
    if val_poi is not None:
        metric_parts.append(f"val_poi={val_poi:.4f}")
    if best_score is not None:
        metric_parts.append(f"best={best_score:.4f}")
    if best_epoch is not None:
        metric_parts.append(f"best_epoch={best_epoch}")
    if wait_count is not None and patience is not None:
        metric_parts.append(f"wait={wait_count}/{patience}")
    suffix = " *" if improved else ""
    print(
        f"[{task_label}][{MODEL_ZH[model_name]}] "
        f"epoch {epoch_idx}/{epochs} | {' | '.join(metric_parts)}{suffix}"
    )


def train_task1_model(
    model_name: str,
    task: GraphTask,
    epochs: int = DEFAULT_TASK1_EPOCHS,
    patience: int = DEFAULT_TASK1_PATIENCE,
    hidden_dim: int = 128,
    lr: float = 1e-3,
) -> tuple[dict[str, Any], pd.DataFrame]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(model_name, task.x.shape[1], hidden_dim, len(BLOCK_NUMERIC_COLS) + len(COMMON_POI_TYPES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    x = task.x.to(device)
    edge_index = task.edge_index.to(device)
    edge_type = task.edge_type.to(device)
    target_morph = task.target_morph.to(device)
    target_poi = task.target_poi.to(device)
    train_mask = task.train_mask.to(device)
    val_mask = task.val_mask.to(device)
    test_mask = task.test_mask.to(device)

    best_state = None
    best_val_score = float("inf")
    best_epoch = 0
    wait_count = 0

    for epoch_idx in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred_morph, pred_poi = _forward_model(model_name, model, x, edge_index, edge_type)
        pred_morph = pred_morph[: task.block_count]
        pred_poi = pred_poi[: task.block_count]
        loss = _combined_loss(pred_morph, pred_poi, target_morph, target_poi, train_mask)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_morph, val_poi = _forward_model(model_name, model, x, edge_index, edge_type)
            val_metrics = _metric_bundle(val_morph[: task.block_count], val_poi[: task.block_count], target_morph, target_poi, val_mask)
        improved = val_metrics["overall_score"] < (best_val_score - EARLY_STOP_MIN_DELTA)
        if improved:
            best_val_score = val_metrics["overall_score"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch_idx
            wait_count = 0
        else:
            wait_count += 1
        _print_epoch_log(
            "Task1",
            model_name,
            epoch_idx,
            epochs,
            float(loss.item()),
            val_metrics["overall_score"],
            val_morph=val_metrics["morph_mae"],
            val_poi=val_metrics["poi_mae"],
            best_score=best_val_score,
            best_epoch=best_epoch,
            wait_count=wait_count,
            patience=patience,
            improved=improved,
        )
        if patience > 0 and wait_count >= patience:
            print(
                f"[Task1][{MODEL_ZH[model_name]}] early stop at epoch {epoch_idx}/{epochs} | "
                f"best_epoch={best_epoch} | best_val_overall={best_val_score:.4f}"
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_morph, pred_poi = _forward_model(model_name, model, x, edge_index, edge_type)
        pred_morph = pred_morph[: task.block_count].cpu()
        pred_poi = pred_poi[: task.block_count].cpu()

    metrics = {
        "model": model_name,
        "model_zh": MODEL_ZH[model_name],
        "task": "任务一：预测 2024 年地块形态与功能分布",
        "train": _metric_bundle(pred_morph, pred_poi, task.target_morph, task.target_poi, task.train_mask),
        "val": _metric_bundle(pred_morph, pred_poi, task.target_morph, task.target_poi, task.val_mask),
        "test": _metric_bundle(pred_morph, pred_poi, task.target_morph, task.target_poi, task.test_mask),
    }

    morph_mean = np.array(task.metadata["morph_mean"], dtype=np.float32)
    morph_std = np.array(task.metadata["morph_std"], dtype=np.float32)
    pred_morph_raw = pred_morph.numpy() * morph_std + morph_mean

    true_morph_raw = task.target_morph.numpy() * morph_std + morph_mean

    prediction_df = pd.DataFrame({BLOCK_ID_COL: task.block_ids})
    for idx, col in enumerate(BLOCK_NUMERIC_COLS):
        prediction_df[f"actual_{col}"] = true_morph_raw[:, idx]
        prediction_df[f"pred_{col}"] = pred_morph_raw[:, idx]
        prediction_df[f"error_{col}"] = np.abs(pred_morph_raw[:, idx] - true_morph_raw[:, idx])

    for i, poi_name in enumerate(COMMON_POI_TYPES):
        pred_values = pred_poi[:, i].numpy()
        true_values = task.target_poi[:, i].numpy()
        prediction_df[f"actual_{poi_name}"] = true_values
        prediction_df[f"pred_{poi_name}"] = pred_values
        prediction_df[f"error_{poi_name}"] = np.abs(pred_values - true_values)

    prediction_df["is_train"] = task.train_mask.numpy().astype(int)
    prediction_df["is_val"] = task.val_mask.numpy().astype(int)
    prediction_df["is_test"] = task.test_mask.numpy().astype(int)
    return metrics, prediction_df


def train_task2_model(
    model_name: str,
    snapshots: list[GraphTask],
    epochs: int = DEFAULT_TASK2_EPOCHS,
    patience: int = DEFAULT_TASK2_PATIENCE,
    hidden_dim: int = 96,
    lr: float = 1e-3,
) -> tuple[dict[str, Any], pd.DataFrame]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = snapshots[0].x.shape[1]
    output_dim = len(BLOCK_NUMERIC_COLS) + len(COMMON_POI_TYPES)
    model = _build_model(model_name, input_dim, hidden_dim, output_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_state = None
    best_val_score = float("inf")
    best_epoch = 0
    wait_count = 0

    for epoch_idx in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        total_loss = 0.0
        for snapshot in snapshots:
            x = snapshot.x.to(device)
            edge_index = snapshot.edge_index.to(device)
            edge_type = snapshot.edge_type.to(device)
            target_morph = snapshot.target_morph.to(device)
            target_poi = snapshot.target_poi.to(device)
            train_mask = snapshot.train_mask.to(device)
            pred_morph, pred_poi = _forward_model(model_name, model, x, edge_index, edge_type)
            pred_morph = pred_morph[: snapshot.block_count]
            pred_poi = pred_poi[: snapshot.block_count]
            total_loss = total_loss + _combined_loss(pred_morph, pred_poi, target_morph, target_poi, train_mask)
        total_loss.backward()
        optimizer.step()

        model.eval()
        val_scores = []
        with torch.no_grad():
            for snapshot in snapshots:
                x = snapshot.x.to(device)
                edge_index = snapshot.edge_index.to(device)
                edge_type = snapshot.edge_type.to(device)
                pred_morph, pred_poi = _forward_model(model_name, model, x, edge_index, edge_type)
                metrics = _metric_bundle(
                    pred_morph[: snapshot.block_count],
                    pred_poi[: snapshot.block_count],
                    snapshot.target_morph.to(device),
                    snapshot.target_poi.to(device),
                    snapshot.val_mask.to(device),
                )
                val_scores.append(metrics["overall_score"])
        mean_val_score = float(np.mean(val_scores))
        improved = mean_val_score < (best_val_score - EARLY_STOP_MIN_DELTA)
        if improved:
            best_val_score = mean_val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch_idx
            wait_count = 0
        else:
            wait_count += 1
        _print_epoch_log(
            "Task2",
            model_name,
            epoch_idx,
            epochs,
            float(total_loss.item()),
            mean_val_score,
            best_score=best_val_score,
            best_epoch=best_epoch,
            wait_count=wait_count,
            patience=patience,
            improved=improved,
        )
        if patience > 0 and wait_count >= patience:
            print(
                f"[Task2][{MODEL_ZH[model_name]}] early stop at epoch {epoch_idx}/{epochs} | "
                f"best_epoch={best_epoch} | best_val_overall={best_val_score:.4f}"
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    year_rows = []
    overall_metrics = {"train": [], "val": [], "test": []}
    model.eval()
    with torch.no_grad():
        for snapshot in snapshots:
            x = snapshot.x.to(device)
            edge_index = snapshot.edge_index.to(device)
            edge_type = snapshot.edge_type.to(device)
            pred_morph, pred_poi = _forward_model(model_name, model, x, edge_index, edge_type)
            pred_morph = pred_morph[: snapshot.block_count].cpu()
            pred_poi = pred_poi[: snapshot.block_count].cpu()

            train_metric = _metric_bundle(pred_morph, pred_poi, snapshot.target_morph, snapshot.target_poi, snapshot.train_mask)
            val_metric = _metric_bundle(pred_morph, pred_poi, snapshot.target_morph, snapshot.target_poi, snapshot.val_mask)
            test_metric = _metric_bundle(pred_morph, pred_poi, snapshot.target_morph, snapshot.target_poi, snapshot.test_mask)
            overall_metrics["train"].append(train_metric)
            overall_metrics["val"].append(val_metric)
            overall_metrics["test"].append(test_metric)

            year_rows.append(
                {
                    "model": model_name,
                    "model_zh": MODEL_ZH[model_name],
                    "year": snapshot.metadata["year"],
                    "train_morph_mae": train_metric["morph_mae"],
                    "train_poi_mae": train_metric["poi_mae"],
                    "val_morph_mae": val_metric["morph_mae"],
                    "val_poi_mae": val_metric["poi_mae"],
                    "test_morph_mae": test_metric["morph_mae"],
                    "test_poi_mae": test_metric["poi_mae"],
                    "test_poi_kl": test_metric["poi_kl"],
                    "test_overall": test_metric["overall_score"],
                }
            )

    def reduce_metrics(metric_list: list[dict[str, float]]) -> dict[str, float]:
        keys = metric_list[0].keys()
        return {key: float(np.mean([item[key] for item in metric_list])) for key in keys}

    metrics = {
        "model": model_name,
        "model_zh": MODEL_ZH[model_name],
        "task": "任务二：相邻地块属性与 POI 补全",
        "train": reduce_metrics(overall_metrics["train"]),
        "val": reduce_metrics(overall_metrics["val"]),
        "test": reduce_metrics(overall_metrics["test"]),
    }
    return metrics, pd.DataFrame(year_rows)


def _reduce_metric_list(metric_list: list[dict[str, float]]) -> dict[str, float]:
    keys = metric_list[0].keys()
    return {key: float(np.mean([item[key] for item in metric_list])) for key in keys}


def train_recent_task1_model(
    model_name: str,
    relation_task: RelationSnapshot,
    temporal_task: TemporalTask1,
    epochs: int = DEFAULT_TASK1_EPOCHS,
    patience: int = DEFAULT_TASK1_PATIENCE,
    hidden_dim: int = 128,
    lr: float = 1e-3,
) -> tuple[dict[str, Any], pd.DataFrame]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_recent_model(
        model_name,
        output_dim=len(BLOCK_NUMERIC_COLS) + len(COMMON_POI_TYPES),
        use_metro=bool(temporal_task.metadata["use_metro"]),
        use_road=bool(temporal_task.metadata["use_road"]),
        hidden_dim=hidden_dim,
        morph_dim=len(BLOCK_NUMERIC_COLS),
        poi_dim=len(COMMON_POI_TYPES),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    relation_snapshot = _relation_snapshot_to_device(relation_task, device)
    temporal_snapshots = [_relation_snapshot_to_device(snapshot, device) for snapshot in temporal_task.snapshots]
    prime_snapshot = temporal_snapshots[0] if model_name in RECENT_TEMPORAL_MODEL_SET else relation_snapshot
    _prime_recent_model(
        model,
        prime_snapshot.block_x,
        prime_snapshot.metro_x,
        prime_snapshot.road_x,
        device,
    )
    target_morph = temporal_task.target_morph.to(device)
    target_poi = temporal_task.target_poi.to(device)
    train_mask = temporal_task.train_mask.to(device)
    val_mask = temporal_task.val_mask.to(device)
    test_mask = temporal_task.test_mask.to(device)

    best_state = None
    best_val_score = float("inf")
    best_epoch = 0
    wait_count = 0

    for epoch_idx in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred_morph, pred_poi = _forward_recent_task1(model_name, model, relation_snapshot, temporal_snapshots)
        loss = _combined_loss(pred_morph, pred_poi, target_morph, target_poi, train_mask)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_morph, val_poi = _forward_recent_task1(model_name, model, relation_snapshot, temporal_snapshots)
            val_metrics = _metric_bundle(val_morph, val_poi, target_morph, target_poi, val_mask)
        improved = val_metrics["overall_score"] < (best_val_score - EARLY_STOP_MIN_DELTA)
        if improved:
            best_val_score = val_metrics["overall_score"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch_idx
            wait_count = 0
        else:
            wait_count += 1
        _print_epoch_log(
            "Task1",
            model_name,
            epoch_idx,
            epochs,
            float(loss.item()),
            val_metrics["overall_score"],
            val_morph=val_metrics["morph_mae"],
            val_poi=val_metrics["poi_mae"],
            best_score=best_val_score,
            best_epoch=best_epoch,
            wait_count=wait_count,
            patience=patience,
            improved=improved,
        )
        if patience > 0 and wait_count >= patience:
            print(
                f"[Task1][{MODEL_ZH[model_name]}] early stop at epoch {epoch_idx}/{epochs} | "
                f"best_epoch={best_epoch} | best_val_overall={best_val_score:.4f}"
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_morph, pred_poi = _forward_recent_task1(model_name, model, relation_snapshot, temporal_snapshots)
        pred_morph = pred_morph.cpu()
        pred_poi = pred_poi.cpu()

    metrics = {
        "model": model_name,
        "model_zh": MODEL_ZH[model_name],
        "task": "任务一：基于 2015-2023 历史信息预测 2024 形态与功能",
        "train": _metric_bundle(pred_morph, pred_poi, temporal_task.target_morph, temporal_task.target_poi, temporal_task.train_mask),
        "val": _metric_bundle(pred_morph, pred_poi, temporal_task.target_morph, temporal_task.target_poi, temporal_task.val_mask),
        "test": _metric_bundle(pred_morph, pred_poi, temporal_task.target_morph, temporal_task.target_poi, temporal_task.test_mask),
    }

    prediction_df = _build_prediction_frame(
        block_ids=temporal_task.block_ids,
        pred_morph=pred_morph,
        pred_poi=pred_poi,
        target_morph=temporal_task.target_morph,
        target_poi=temporal_task.target_poi,
        train_mask=temporal_task.train_mask,
        val_mask=temporal_task.val_mask,
        test_mask=temporal_task.test_mask,
        morph_mean=np.array(temporal_task.metadata["morph_mean"], dtype=np.float32),
        morph_std=np.array(temporal_task.metadata["morph_std"], dtype=np.float32),
    )
    return metrics, prediction_df


def train_recent_task2_model(
    model_name: str,
    snapshots: list[RelationSnapshot],
    epochs: int = DEFAULT_TASK2_EPOCHS,
    patience: int = DEFAULT_TASK2_PATIENCE,
    hidden_dim: int = 96,
    lr: float = 1e-3,
) -> tuple[dict[str, Any], pd.DataFrame]:
    override = RECENT_TASK2_HPARAM_OVERRIDES.get(model_name)
    if override is not None:
        if hidden_dim == 96:
            hidden_dim = int(override.get("hidden_dim", hidden_dim))
        if abs(lr - 1e-3) < 1e-12:
            lr = float(override.get("lr", lr))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_recent_model(
        model_name,
        output_dim=len(BLOCK_NUMERIC_COLS) + len(COMMON_POI_TYPES),
        use_metro=bool(snapshots[0].metadata["use_metro"]),
        use_road=bool(snapshots[0].metadata["use_road"]),
        hidden_dim=hidden_dim,
        morph_dim=len(BLOCK_NUMERIC_COLS),
        poi_dim=len(COMMON_POI_TYPES),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    device_snapshots = [_relation_snapshot_to_device(snapshot, device) for snapshot in snapshots]
    first_snapshot = device_snapshots[0]
    _prime_recent_model(
        model,
        first_snapshot.block_x,
        first_snapshot.metro_x,
        first_snapshot.road_x,
        device,
    )

    best_state = None
    best_val_score = float("inf")
    best_epoch = 0
    wait_count = 0

    for epoch_idx in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        total_loss = 0.0
        predictions = _forward_recent_task2(model_name, model, device_snapshots)
        for snapshot, (pred_morph, pred_poi) in zip(device_snapshots, predictions, strict=False):
            total_loss = total_loss + _combined_loss(pred_morph, pred_poi, snapshot.target_morph, snapshot.target_poi, snapshot.train_mask)
        total_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_predictions = _forward_recent_task2(model_name, model, device_snapshots)
            val_scores = [
                _metric_bundle(pred_morph, pred_poi, snapshot.target_morph, snapshot.target_poi, snapshot.val_mask)["overall_score"]
                for snapshot, (pred_morph, pred_poi) in zip(device_snapshots, val_predictions, strict=False)
            ]
        mean_val_score = float(np.mean(val_scores))
        improved = mean_val_score < (best_val_score - EARLY_STOP_MIN_DELTA)
        if improved:
            best_val_score = mean_val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch_idx
            wait_count = 0
        else:
            wait_count += 1
        _print_epoch_log(
            "Task2",
            model_name,
            epoch_idx,
            epochs,
            float(total_loss.item()),
            mean_val_score,
            best_score=best_val_score,
            best_epoch=best_epoch,
            wait_count=wait_count,
            patience=patience,
            improved=improved,
        )
        if patience > 0 and wait_count >= patience:
            print(
                f"[Task2][{MODEL_ZH[model_name]}] early stop at epoch {epoch_idx}/{epochs} | "
                f"best_epoch={best_epoch} | best_val_overall={best_val_score:.4f}"
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    year_rows = []
    overall_metrics = {"train": [], "val": [], "test": []}
    model.eval()
    with torch.no_grad():
        final_predictions = _forward_recent_task2(model_name, model, device_snapshots)
        for original_snapshot, (pred_morph, pred_poi) in zip(snapshots, final_predictions, strict=False):
            pred_morph_cpu = pred_morph.cpu()
            pred_poi_cpu = pred_poi.cpu()
            train_metric = _metric_bundle(pred_morph_cpu, pred_poi_cpu, original_snapshot.target_morph, original_snapshot.target_poi, original_snapshot.train_mask)
            val_metric = _metric_bundle(pred_morph_cpu, pred_poi_cpu, original_snapshot.target_morph, original_snapshot.target_poi, original_snapshot.val_mask)
            test_metric = _metric_bundle(pred_morph_cpu, pred_poi_cpu, original_snapshot.target_morph, original_snapshot.target_poi, original_snapshot.test_mask)
            overall_metrics["train"].append(train_metric)
            overall_metrics["val"].append(val_metric)
            overall_metrics["test"].append(test_metric)
            year_rows.append(
                {
                    "model": model_name,
                    "model_zh": MODEL_ZH[model_name],
                    "year": original_snapshot.metadata["year"],
                    "train_morph_mae": train_metric["morph_mae"],
                    "train_poi_mae": train_metric["poi_mae"],
                    "val_morph_mae": val_metric["morph_mae"],
                    "val_poi_mae": val_metric["poi_mae"],
                    "test_morph_mae": test_metric["morph_mae"],
                    "test_poi_mae": test_metric["poi_mae"],
                    "test_poi_kl": test_metric["poi_kl"],
                    "test_overall": test_metric["overall_score"],
                }
            )

    metrics = {
        "model": model_name,
        "model_zh": MODEL_ZH[model_name],
        "task": "任务二：基于相邻地块信息完成属性与 POI 补全",
        "train": _reduce_metric_list(overall_metrics["train"]),
        "val": _reduce_metric_list(overall_metrics["val"]),
        "test": _reduce_metric_list(overall_metrics["test"]),
    }
    return metrics, pd.DataFrame(year_rows)


def _run_professional_baselines_legacy(
    seed: int = 42,
    task1_epochs: int = DEFAULT_TASK1_EPOCHS,
    task2_epochs: int = DEFAULT_TASK2_EPOCHS,
    task1_patience: int = DEFAULT_TASK1_PATIENCE,
    task2_patience: int = DEFAULT_TASK2_PATIENCE,
    use_metro: bool = True,
    use_road: bool = True,
    output_subdir: str = DEFAULT_OUTPUT_SUBDIR,
) -> dict[str, Any]:
    output_dir = OUTPUT_ROOT / output_subdir
    task1_prediction_dir = output_dir / "task1_predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    task1_prediction_dir.mkdir(parents=True, exist_ok=True)

    task1 = build_task1_dataset(seed=seed, use_metro=use_metro, use_road=use_road)
    task2_snapshots = build_task2_snapshots(seed=seed, use_metro=use_metro, use_road=use_road)

    model_names = MODEL_ORDER
    task1_rows = []
    task2_rows = []
    task2_yearly_frames = []

    for model_name in model_names:
        print(
            f"[Train] 开始模型 {MODEL_ZH[model_name]} ({model_name}) | "
            f"task1_epochs={task1_epochs}, task2_epochs={task2_epochs}, "
            f"task1_patience={task1_patience}, task2_patience={task2_patience}, "
            f"use_metro={use_metro}, use_road={use_road}, output_subdir={output_subdir}"
        )
        task1_metrics, prediction_df = train_task1_model(
            model_name,
            task1,
            epochs=task1_epochs,
            patience=task1_patience,
        )
        task1_rows.append(
            {
                "model": model_name,
                "model_zh": MODEL_ZH[model_name],
                "test_morph_mae": task1_metrics["test"]["morph_mae"],
                "test_poi_mae": task1_metrics["test"]["poi_mae"],
                "test_poi_kl": task1_metrics["test"]["poi_kl"],
                "test_overall": task1_metrics["test"]["overall_score"],
            }
        )
        prediction_df.to_csv(task1_prediction_dir / f"{model_name}.csv", index=False, encoding="utf-8-sig")

        task2_metrics, task2_year_df = train_task2_model(
            model_name,
            task2_snapshots,
            epochs=task2_epochs,
            patience=task2_patience,
        )
        task2_rows.append(
            {
                "model": model_name,
                "model_zh": MODEL_ZH[model_name],
                "test_morph_mae": task2_metrics["test"]["morph_mae"],
                "test_poi_mae": task2_metrics["test"]["poi_mae"],
                "test_poi_kl": task2_metrics["test"]["poi_kl"],
                "test_overall": task2_metrics["test"]["overall_score"],
            }
        )
        task2_yearly_frames.append(task2_year_df)
        print(
            f"[Train] 完成模型 {MODEL_ZH[model_name]} | "
            f"task1_test={task1_metrics['test']['overall_score']:.4f}, "
            f"task2_test={task2_metrics['test']['overall_score']:.4f}"
        )

    task1_df = pd.DataFrame(task1_rows).sort_values("test_overall")
    task2_df = pd.DataFrame(task2_rows).sort_values("test_overall")
    task2_yearly_df = pd.concat(task2_yearly_frames, ignore_index=True)

    task1_df.to_csv(output_dir / "task1_leaderboard.csv", index=False, encoding="utf-8-sig")
    task2_df.to_csv(output_dir / "task2_leaderboard.csv", index=False, encoding="utf-8-sig")
    task2_yearly_df.to_csv(output_dir / "task2_yearly_metrics.csv", index=False, encoding="utf-8-sig")

    summary = {
        "title": "南京地块形态与功能预测展示系统",
        "task1": {
            "name": "任务一：基于 2015-2023 历史信息预测 2024 形态与功能",
            "best_model": task1_df.iloc[0]["model_zh"],
            "best_score": float(task1_df.iloc[0]["test_overall"]),
        },
        "task2": {
            "name": "任务二：基于相邻地块信息完成属性与 POI 补全",
            "best_model": task2_df.iloc[0]["model_zh"],
            "best_score": float(task2_df.iloc[0]["test_overall"]),
        },
        "data_stats": {
            "block_nodes": int(task1.block_count),
            "metro_nodes_2024": int(task1.metro_count),
            "road_nodes_2024": int(task1.road_count),
            "history_years": HISTORY_YEARS,
            "target_year": TARGET_YEAR,
            "poi_types": COMMON_POI_TYPES,
            "graph_variant": _build_variant_label(use_metro, use_road),
        },
        "experiment": {
            "output_subdir": output_subdir,
            "use_metro": use_metro,
            "use_road": use_road,
            "task1_epochs": task1_epochs,
            "task2_epochs": task2_epochs,
            "task1_patience": task1_patience,
            "task2_patience": task2_patience,
        },
        "models": [
            {
                "key": name,
                "name": MODEL_ZH[name],
                "family": MODEL_INFO[name]["family"],
                "note": MODEL_INFO[name]["note"],
                "source": MODEL_INFO[name]["source"],
            }
            for name in model_names
        ],
    }
    (output_dir / "dashboard_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def run_professional_baselines(
    seed: int = 42,
    task1_epochs: int = DEFAULT_TASK1_EPOCHS,
    task2_epochs: int = DEFAULT_TASK2_EPOCHS,
    task1_patience: int = DEFAULT_TASK1_PATIENCE,
    task2_patience: int = DEFAULT_TASK2_PATIENCE,
    task2_mask_ratio: float = DEFAULT_TASK2_MASK_RATIO,
    use_metro: bool = True,
    use_road: bool = True,
    output_subdir: str = DEFAULT_OUTPUT_SUBDIR,
    selected_models: list[str] | None = None,
) -> dict[str, Any]:
    _set_global_seed(seed)
    output_dir = OUTPUT_ROOT / output_subdir
    task1_prediction_dir = output_dir / "task1_predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    task1_prediction_dir.mkdir(parents=True, exist_ok=True)

    classic_task1 = build_task1_dataset(seed=seed, use_metro=use_metro, use_road=use_road)
    classic_task2 = build_task2_snapshots(seed=seed, use_metro=use_metro, use_road=use_road, mask_ratio=task2_mask_ratio)
    recent_task1_relation = build_task1_relation_graph(seed=seed, use_metro=use_metro, use_road=use_road)
    recent_task1_temporal = build_task1_temporal_relation_task(seed=seed, use_metro=use_metro, use_road=use_road)
    recent_task2 = build_task2_relation_snapshots(
        seed=seed,
        use_metro=use_metro,
        use_road=use_road,
        mask_ratio=task2_mask_ratio,
    )

    if selected_models is None:
        model_names = MODEL_ORDER + RECENT_MODEL_ORDER
    else:
        unknown_models = [name for name in selected_models if name not in ALL_MODEL_INFO]
        if unknown_models:
            raise ValueError(f"Unsupported selected models: {unknown_models}")
        model_names = selected_models
    task1_rows: list[dict[str, Any]] = []
    task2_rows: list[dict[str, Any]] = []
    task2_yearly_frames: list[pd.DataFrame] = []

    for model_name in model_names:
        print(
            f"[Train] 开始模型 {MODEL_ZH[model_name]} ({model_name}) | "
            f"task1_epochs={task1_epochs}, task2_epochs={task2_epochs}, "
            f"task1_patience={task1_patience}, task2_patience={task2_patience}, "
            f"use_metro={use_metro}, use_road={use_road}, output_subdir={output_subdir}"
        )

        if model_name in CLASSIC_MODEL_SET:
            task1_metrics, prediction_df = train_task1_model(
                model_name,
                classic_task1,
                epochs=task1_epochs,
                patience=task1_patience,
            )
            task2_metrics, task2_year_df = train_task2_model(
                model_name,
                classic_task2,
                epochs=task2_epochs,
                patience=task2_patience,
            )
        else:
            task1_metrics, prediction_df = train_recent_task1_model(
                model_name,
                recent_task1_relation,
                recent_task1_temporal,
                epochs=task1_epochs,
                patience=task1_patience,
            )
            task2_metrics, task2_year_df = train_recent_task2_model(
                model_name,
                recent_task2,
                epochs=task2_epochs,
                patience=task2_patience,
            )

        task1_rows.append(
            {
                "model": model_name,
                "model_zh": MODEL_ZH[model_name],
                "test_morph_mae": task1_metrics["test"]["morph_mae"],
                "test_poi_mae": task1_metrics["test"]["poi_mae"],
                "test_poi_kl": task1_metrics["test"]["poi_kl"],
                "test_overall": task1_metrics["test"]["overall_score"],
            }
        )
        prediction_df.to_csv(task1_prediction_dir / f"{model_name}.csv", index=False, encoding="utf-8-sig")

        task2_rows.append(
            {
                "model": model_name,
                "model_zh": MODEL_ZH[model_name],
                "test_morph_mae": task2_metrics["test"]["morph_mae"],
                "test_poi_mae": task2_metrics["test"]["poi_mae"],
                "test_poi_kl": task2_metrics["test"]["poi_kl"],
                "test_overall": task2_metrics["test"]["overall_score"],
            }
        )
        task2_yearly_frames.append(task2_year_df)
        print(
            f"[Train] 完成模型 {MODEL_ZH[model_name]} | "
            f"task1_test={task1_metrics['test']['overall_score']:.4f}, "
            f"task2_test={task2_metrics['test']['overall_score']:.4f}"
        )

    task1_df = pd.DataFrame(task1_rows).sort_values("test_overall")
    task2_df = pd.DataFrame(task2_rows).sort_values("test_overall")
    task2_yearly_df = pd.concat(task2_yearly_frames, ignore_index=True)

    task1_df.to_csv(output_dir / "task1_leaderboard.csv", index=False, encoding="utf-8-sig")
    task2_df.to_csv(output_dir / "task2_leaderboard.csv", index=False, encoding="utf-8-sig")
    task2_yearly_df.to_csv(output_dir / "task2_yearly_metrics.csv", index=False, encoding="utf-8-sig")

    summary = {
        "title": "南京地块形态与功能预测展示系统",
        "task1": {
            "name": "任务一：基于 2015-2023 历史信息预测 2024 形态与功能",
            "best_model": task1_df.iloc[0]["model_zh"],
            "best_score": float(task1_df.iloc[0]["test_overall"]),
        },
        "task2": {
            "name": "任务二：基于相邻地块信息完成属性与 POI 补全",
            "best_model": task2_df.iloc[0]["model_zh"],
            "best_score": float(task2_df.iloc[0]["test_overall"]),
        },
        "data_stats": {
            "block_nodes": int(classic_task1.block_count),
            "metro_nodes_2024": int(classic_task1.metro_count),
            "road_nodes_2024": int(classic_task1.road_count),
            "history_years": HISTORY_YEARS,
            "target_year": TARGET_YEAR,
            "poi_types": COMMON_POI_TYPES,
            "graph_variant": _build_variant_label(use_metro, use_road),
        },
        "experiment": {
            "output_subdir": output_subdir,
            "use_metro": use_metro,
            "use_road": use_road,
            "task1_epochs": task1_epochs,
            "task2_epochs": task2_epochs,
            "task1_patience": task1_patience,
            "task2_patience": task2_patience,
            "task2_mask_ratio": task2_mask_ratio,
            "selected_models": model_names,
        },
        "models": [
            {
                "key": name,
                "name": MODEL_ZH[name],
                "family": ALL_MODEL_INFO[name]["family"],
                "note": ALL_MODEL_INFO[name]["note"],
                "source": ALL_MODEL_INFO[name]["source"],
                "mode": ALL_MODEL_INFO[name].get("mode", "classic"),
                "paper_url": ALL_MODEL_INFO[name].get("paper_url", ""),
            }
            for name in model_names
        ],
    }
    (output_dir / "dashboard_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
