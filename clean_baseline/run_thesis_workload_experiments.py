from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .baseline_suite import (
        CLASSIC_MODEL_SET,
        MODEL_ZH,
        OUTPUT_ROOT,
        build_task2_relation_snapshots,
        build_task2_snapshots,
        train_recent_task2_model,
        train_task2_model,
        _set_global_seed,
    )
except ImportError:
    from baseline_suite import (
        CLASSIC_MODEL_SET,
        MODEL_ZH,
        OUTPUT_ROOT,
        build_task2_relation_snapshots,
        build_task2_snapshots,
        train_recent_task2_model,
        train_task2_model,
        _set_global_seed,
    )


COMPONENT_MODELS = [
    "MARTHGNN",
    "MARTHGNN_NO_MISSING",
    "MARTHGNN_NO_HYPER",
    "MARTHGNN_NO_TEMPATTN",
    "MARTHGNN_SHARED_HEAD",
]

RELATION_VARIANTS = [
    ("full_graph", "完整异构图", True, True),
    ("no_road", "去掉道路关系", True, False),
    ("no_metro", "去掉地铁关系", False, True),
    ("block_only", "仅地块邻接图", False, False),
]

MASK_RATIO_MODELS = ["NN", "HTHGN", "MARTHGNN"]
MASK_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run thesis workload experiments for the Nanjing graph project.")
    parser.add_argument("--output-subdir", default="thesis_workload_20260510")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task2-epochs", type=int, default=30)
    parser.add_argument("--task2-patience", type=int, default=6)
    parser.add_argument("--skip-component", action="store_true")
    parser.add_argument("--skip-relation", action="store_true")
    parser.add_argument("--skip-mask-ratio", action="store_true")
    return parser.parse_args()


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
    use_metro: bool,
    use_road: bool,
    mask_ratio: float,
    epochs: int,
    patience: int,
) -> dict[str, Any]:
    _set_global_seed(seed)
    if model_name in CLASSIC_MODEL_SET:
        snapshots = build_task2_snapshots(
            seed=seed,
            use_metro=use_metro,
            use_road=use_road,
            mask_ratio=mask_ratio,
        )
        metrics, _ = train_task2_model(
            model_name,
            snapshots,
            epochs=epochs,
            patience=patience,
        )
    else:
        snapshots = build_task2_relation_snapshots(
            seed=seed,
            use_metro=use_metro,
            use_road=use_road,
            mask_ratio=mask_ratio,
        )
        metrics, _ = train_recent_task2_model(
            model_name,
            snapshots,
            epochs=epochs,
            patience=patience,
        )
    row = {
        "model": model_name,
        "model_zh": MODEL_ZH[model_name],
        "seed": seed,
        "use_metro": use_metro,
        "use_road": use_road,
        "mask_ratio": mask_ratio,
        "epochs": epochs,
        "patience": patience,
    }
    row.update(_flatten_metrics(metrics))
    return row


def _write_workload_note(output_dir: Path, args: argparse.Namespace) -> None:
    note = f"""# 毕业设计工作量增强实验

这组实验用于补强论文实验部分，不替代主前端结果。

## 已安排的工作量

1. 必须做：MART-HGNN 组件消融。
   目的：证明 `missing_mask`、高阶超图分支、时序注意力、双解码头不是随便堆出来的。

2. 必须做：关系消融。
   目的：分别观察完整图、去道路、去地铁、仅地块邻接图对任务二补全效果的影响。

3. 推荐做：遮蔽比例鲁棒性。
   目的：把任务二从固定 30% 遮蔽拓展到 10%-50%，观察模型在更难缺失场景下是否稳定。

4. 后续可做：多 seed 均值和标准差。
   目的：降低单次随机划分带来的偶然性，让结果更像正式论文实验。

## 本次运行配置

- seed: `{args.seed}`
- task2_epochs: `{args.task2_epochs}`
- task2_patience: `{args.task2_patience}`
- 输出目录：`{output_dir}`

说明：这是一版工作量增强实验，主要用于形成论文分析表。正式定稿前可以把关键实验用更多 epoch 和 3 个 seed 再复跑一次。
"""
    (output_dir / "WORKLOAD_EXPERIMENTS.md").write_text(note, encoding="utf-8")


def run_component_ablation(output_dir: Path, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for model_name in COMPONENT_MODELS:
        print(f"[Workload][Component] {model_name}")
        row = _run_task2_once(
            model_name=model_name,
            seed=args.seed,
            use_metro=True,
            use_road=True,
            mask_ratio=0.3,
            epochs=args.task2_epochs,
            patience=args.task2_patience,
        )
        row["experiment"] = "component_ablation"
        row["variant"] = model_name
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("test_overall")
    df.to_csv(output_dir / "mart_component_ablation.csv", index=False, encoding="utf-8-sig")
    return df


def run_relation_ablation(output_dir: Path, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for variant_key, variant_name, use_metro, use_road in RELATION_VARIANTS:
        print(f"[Workload][Relation] {variant_name}")
        row = _run_task2_once(
            model_name="MARTHGNN",
            seed=args.seed,
            use_metro=use_metro,
            use_road=use_road,
            mask_ratio=0.3,
            epochs=args.task2_epochs,
            patience=args.task2_patience,
        )
        row["experiment"] = "relation_ablation"
        row["variant"] = variant_key
        row["variant_zh"] = variant_name
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("test_overall")
    df.to_csv(output_dir / "relation_ablation_summary.csv", index=False, encoding="utf-8-sig")
    return df


def run_mask_ratio_robustness(output_dir: Path, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for ratio in MASK_RATIOS:
        for model_name in MASK_RATIO_MODELS:
            print(f"[Workload][MaskRatio] ratio={ratio:.1f} model={model_name}")
            row = _run_task2_once(
                model_name=model_name,
                seed=args.seed,
                use_metro=True,
                use_road=True,
                mask_ratio=ratio,
                epochs=args.task2_epochs,
                patience=args.task2_patience,
            )
            row["experiment"] = "mask_ratio_robustness"
            row["variant"] = f"mask_{ratio:.1f}"
            rows.append(row)
    df = pd.DataFrame(rows).sort_values(["mask_ratio", "test_overall"])
    df.to_csv(output_dir / "mask_ratio_robustness.csv", index=False, encoding="utf-8-sig")
    return df


def main() -> None:
    args = parse_args()
    output_dir = OUTPUT_ROOT / args.output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_workload_note(output_dir, args)

    produced: dict[str, list[dict[str, Any]]] = {}
    if not args.skip_component:
        produced["component_ablation"] = run_component_ablation(output_dir, args).to_dict(orient="records")
    if not args.skip_relation:
        produced["relation_ablation"] = run_relation_ablation(output_dir, args).to_dict(orient="records")
    if not args.skip_mask_ratio:
        produced["mask_ratio_robustness"] = run_mask_ratio_robustness(output_dir, args).to_dict(orient="records")

    (output_dir / "workload_summary.json").write_text(
        json.dumps(produced, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[Workload] done: {output_dir}")


if __name__ == "__main__":
    main()
