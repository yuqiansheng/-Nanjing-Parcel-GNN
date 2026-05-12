from __future__ import annotations

import argparse

try:
    from .baseline_suite import (
        DEFAULT_OUTPUT_SUBDIR,
        DEFAULT_TASK1_EPOCHS,
        DEFAULT_TASK2_EPOCHS,
        DEFAULT_TASK1_PATIENCE,
        DEFAULT_TASK2_PATIENCE,
        DEFAULT_TASK2_MASK_RATIO,
        run_professional_baselines,
    )
except ImportError:
    from baseline_suite import (
        DEFAULT_OUTPUT_SUBDIR,
        DEFAULT_TASK1_EPOCHS,
        DEFAULT_TASK2_EPOCHS,
        DEFAULT_TASK1_PATIENCE,
        DEFAULT_TASK2_PATIENCE,
        DEFAULT_TASK2_MASK_RATIO,
        run_professional_baselines,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Nanjing graph baseline training.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used for data split and masking.")
    parser.add_argument(
        "--output-subdir",
        type=str,
        default=DEFAULT_OUTPUT_SUBDIR,
        help="Output subdirectory under clean_baseline/outputs.",
    )
    parser.add_argument(
        "--task1-epochs",
        type=int,
        default=DEFAULT_TASK1_EPOCHS,
        help="Epoch count for task 1 historical prediction training.",
    )
    parser.add_argument(
        "--task2-epochs",
        type=int,
        default=DEFAULT_TASK2_EPOCHS,
        help="Epoch count for task 2 completion training.",
    )
    parser.add_argument(
        "--task1-patience",
        type=int,
        default=DEFAULT_TASK1_PATIENCE,
        help="Early stopping patience for task 1 validation score.",
    )
    parser.add_argument(
        "--task2-patience",
        type=int,
        default=DEFAULT_TASK2_PATIENCE,
        help="Early stopping patience for task 2 validation score.",
    )
    parser.add_argument(
        "--task2-mask-ratio",
        type=float,
        default=DEFAULT_TASK2_MASK_RATIO,
        help="Masked block ratio used by task 2 completion experiments.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Optional comma-separated model list, for example NN,MARTHGNN,HTHGN.",
    )
    parser.add_argument(
        "--no-metro",
        action="store_true",
        help="Disable metro nodes and metro-block relations.",
    )
    parser.add_argument(
        "--no-road",
        action="store_true",
        help="Disable road nodes and road-block relations.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        f"训练配置：seed={args.seed}, output_subdir={args.output_subdir}, "
        f"task1_epochs={args.task1_epochs}, task2_epochs={args.task2_epochs}, "
        f"task1_patience={args.task1_patience}, task2_patience={args.task2_patience}, "
        f"task2_mask_ratio={args.task2_mask_ratio}, "
        f"use_metro={not args.no_metro}, use_road={not args.no_road}"
    )
    selected_models = [item.strip() for item in args.models.split(",") if item.strip()] or None
    summary = run_professional_baselines(
        seed=args.seed,
        task1_epochs=args.task1_epochs,
        task2_epochs=args.task2_epochs,
        task1_patience=args.task1_patience,
        task2_patience=args.task2_patience,
        task2_mask_ratio=args.task2_mask_ratio,
        use_metro=not args.no_metro,
        use_road=not args.no_road,
        output_subdir=args.output_subdir,
        selected_models=selected_models,
    )
    print("已完成多基线训练。")
    print(summary["task1"]["name"], "最佳模型：", summary["task1"]["best_model"])
    print(summary["task2"]["name"], "最佳模型：", summary["task2"]["best_model"])


if __name__ == "__main__":
    main()
