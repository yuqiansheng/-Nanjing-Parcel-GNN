from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

try:
    from .baseline_suite import (
        ALL_MODEL_INFO,
        BLOCK_NUMERIC_COLS,
        CLASSIC_MODEL_SET,
        COMMON_POI_TYPES,
        MODEL_ZH,
        OUTPUT_ROOT,
        RECENT_MODEL_SET,
        RECENT_TASK2_HPARAM_OVERRIDES,
        build_task2_relation_snapshots,
        build_task2_snapshots,
        train_recent_task2_model,
        train_task2_model,
        _build_model,
        _prime_recent_model,
        _set_global_seed,
    )
    from .recent_graph_baselines import build_recent_model
except ImportError:
    from baseline_suite import (
        ALL_MODEL_INFO,
        BLOCK_NUMERIC_COLS,
        CLASSIC_MODEL_SET,
        COMMON_POI_TYPES,
        MODEL_ZH,
        OUTPUT_ROOT,
        RECENT_MODEL_SET,
        RECENT_TASK2_HPARAM_OVERRIDES,
        build_task2_relation_snapshots,
        build_task2_snapshots,
        train_recent_task2_model,
        train_task2_model,
        _build_model,
        _prime_recent_model,
        _set_global_seed,
    )
    from recent_graph_baselines import build_recent_model


DEFAULT_STABILITY_MODELS = ["NN", "HTHGN", "MARTHGNN"]
DEFAULT_COMPLEXITY_MODELS = ["NN", "GeoHG", "HetGFD", "SEHTGNN", "HHGT", "HTHGN", "MARTHGNN"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run stability and complexity experiments for thesis reporting.")
    parser.add_argument("--output-subdir", default="thesis_stability_20260510")
    parser.add_argument("--seeds", default="42,123,2026")
    parser.add_argument("--models", default=",".join(DEFAULT_STABILITY_MODELS))
    parser.add_argument("--complexity-models", default=",".join(DEFAULT_COMPLEXITY_MODELS))
    parser.add_argument("--task2-epochs", type=int, default=50)
    parser.add_argument("--task2-patience", type=int, default=10)
    parser.add_argument("--task2-mask-ratio", type=float, default=0.3)
    parser.add_argument("--skip-stability", action="store_true")
    parser.add_argument("--skip-complexity", action="store_true")
    return parser.parse_args()


def _parse_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _flatten_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    test = metrics["test"]
    return {
        "test_morph_mae": float(test["morph_mae"]),
        "test_poi_mae": float(test["poi_mae"]),
        "test_poi_kl": float(test["poi_kl"]),
        "test_overall": float(test["overall_score"]),
    }


def _run_task2_once(
    model_name: str,
    seed: int,
    mask_ratio: float,
    epochs: int,
    patience: int,
) -> dict[str, Any]:
    _set_global_seed(seed)
    if model_name in CLASSIC_MODEL_SET:
        snapshots = build_task2_snapshots(seed=seed, use_metro=True, use_road=True, mask_ratio=mask_ratio)
        metrics, _ = train_task2_model(model_name, snapshots, epochs=epochs, patience=patience)
    else:
        snapshots = build_task2_relation_snapshots(seed=seed, use_metro=True, use_road=True, mask_ratio=mask_ratio)
        metrics, _ = train_recent_task2_model(model_name, snapshots, epochs=epochs, patience=patience)
    row = {
        "model": model_name,
        "model_zh": MODEL_ZH[model_name],
        "seed": seed,
        "mask_ratio": mask_ratio,
        "epochs": epochs,
        "patience": patience,
    }
    row.update(_flatten_metrics(metrics))
    return row


def run_stability(output_dir: Path, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    models = _parse_list(args.models)
    seeds = [int(seed) for seed in _parse_list(args.seeds)]
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for model_name in models:
            print(f"[Stability] seed={seed} model={model_name}")
            rows.append(
                _run_task2_once(
                    model_name=model_name,
                    seed=seed,
                    mask_ratio=args.task2_mask_ratio,
                    epochs=args.task2_epochs,
                    patience=args.task2_patience,
                )
            )
    raw_df = pd.DataFrame(rows).sort_values(["model", "seed"])
    raw_df.to_csv(output_dir / "task2_multiseed_raw.csv", index=False, encoding="utf-8-sig")

    summary_df = (
        raw_df.groupby(["model", "model_zh"], as_index=False)
        .agg(
            overall_mean=("test_overall", "mean"),
            overall_std=("test_overall", "std"),
            morph_mean=("test_morph_mae", "mean"),
            morph_std=("test_morph_mae", "std"),
            poi_mean=("test_poi_mae", "mean"),
            poi_std=("test_poi_mae", "std"),
        )
        .sort_values("overall_mean")
    )
    summary_df.to_csv(output_dir / "task2_multiseed_summary.csv", index=False, encoding="utf-8-sig")
    return raw_df, summary_df


def _count_params(model: torch.nn.Module) -> int:
    return int(sum(param.numel() for param in model.parameters() if param.requires_grad))


def run_complexity(output_dir: Path, args: argparse.Namespace) -> pd.DataFrame:
    models = _parse_list(args.complexity_models)
    _set_global_seed(42)
    classic_snapshot = build_task2_snapshots(seed=42, use_metro=True, use_road=True, mask_ratio=args.task2_mask_ratio)[0]
    recent_snapshot = build_task2_relation_snapshots(seed=42, use_metro=True, use_road=True, mask_ratio=args.task2_mask_ratio)[0]
    output_dim = len(BLOCK_NUMERIC_COLS) + len(COMMON_POI_TYPES)
    rows: list[dict[str, Any]] = []
    device = torch.device("cpu")

    for model_name in models:
        if model_name in CLASSIC_MODEL_SET:
            model = _build_model(model_name, classic_snapshot.x.shape[1], 96, output_dim).to(device)
            if model_name == "NN":
                model(classic_snapshot.x[:1], classic_snapshot.edge_index)
        elif model_name in RECENT_MODEL_SET:
            hidden_dim = int(RECENT_TASK2_HPARAM_OVERRIDES.get(model_name, {}).get("hidden_dim", 96))
            model = build_recent_model(
                model_name,
                output_dim=output_dim,
                use_metro=True,
                use_road=True,
                hidden_dim=hidden_dim,
                morph_dim=len(BLOCK_NUMERIC_COLS),
                poi_dim=len(COMMON_POI_TYPES),
            ).to(device)
            _prime_recent_model(
                model,
                recent_snapshot.block_x,
                recent_snapshot.metro_x,
                recent_snapshot.road_x,
                device,
            )
        else:
            raise ValueError(f"Unknown model: {model_name}")

        info = ALL_MODEL_INFO[model_name]
        rows.append(
            {
                "model": model_name,
                "model_zh": MODEL_ZH[model_name],
                "family": info["family"],
                "mode": info.get("mode", "classic"),
                "trainable_params": _count_params(model),
            }
        )

    df = pd.DataFrame(rows).sort_values("trainable_params")
    df["params_million"] = df["trainable_params"] / 1_000_000
    df.to_csv(output_dir / "model_complexity.csv", index=False, encoding="utf-8-sig")
    return df


def _write_note(output_dir: Path, args: argparse.Namespace, produced: dict[str, Any]) -> None:
    note = {
        "purpose": "Multi-seed stability and model complexity analysis for thesis reporting.",
        "config": {
            "seeds": _parse_list(args.seeds),
            "models": _parse_list(args.models),
            "complexity_models": _parse_list(args.complexity_models),
            "task2_epochs": args.task2_epochs,
            "task2_patience": args.task2_patience,
            "task2_mask_ratio": args.task2_mask_ratio,
        },
        "outputs": produced,
    }
    (output_dir / "stability_experiment_summary.json").write_text(
        json.dumps(note, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    output_dir = OUTPUT_ROOT / args.output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    produced: dict[str, Any] = {}

    if not args.skip_stability:
        _, summary_df = run_stability(output_dir, args)
        produced["task2_multiseed_summary"] = summary_df.to_dict(orient="records")

    if not args.skip_complexity:
        complexity_df = run_complexity(output_dir, args)
        produced["model_complexity"] = complexity_df.to_dict(orient="records")

    _write_note(output_dir, args, produced)
    print(f"[Stability] done: {output_dir}")


if __name__ == "__main__":
    main()
