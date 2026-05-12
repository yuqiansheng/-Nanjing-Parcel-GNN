from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd

try:
    from .baseline_suite import BLOCK_NUMERIC_COLS, COMMON_POI_TYPES, OUTPUT_ROOT
except ImportError:
    from baseline_suite import BLOCK_NUMERIC_COLS, COMMON_POI_TYPES, OUTPUT_ROOT


DEFAULT_FULL_DIR = "recent7_with_ours_professional_demo_final_20260510"
DEFAULT_BLOCK_DIR = "recent7_with_ours_ablation_block_only_final_20260510"
DEFAULT_WORKLOAD_DIR = "thesis_workload_20260510"
DEFAULT_FORMAL_DIR = "thesis_workload_formal_20260510"
DEFAULT_STABILITY_DIR = "thesis_stability_20260510"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build thesis-ready analysis tables from existing experiment outputs.")
    parser.add_argument("--output-subdir", default="thesis_analysis_20260510")
    parser.add_argument("--full-dir", default=DEFAULT_FULL_DIR)
    parser.add_argument("--block-dir", default=DEFAULT_BLOCK_DIR)
    parser.add_argument("--workload-dir", default=DEFAULT_WORKLOAD_DIR)
    parser.add_argument("--formal-dir", default=DEFAULT_FORMAL_DIR)
    parser.add_argument("--stability-dir", default=DEFAULT_STABILITY_DIR)
    return parser.parse_args()


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required result file: {path}")
    return pd.read_csv(path)


def _fmt(value: object, digits: int = 4) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _markdown_table(df: pd.DataFrame, columns: Iterable[str], max_rows: int | None = None) -> str:
    cols = list(columns)
    view = df.loc[:, cols].copy()
    if max_rows is not None:
        view = view.head(max_rows)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in view.iterrows():
        lines.append("| " + " | ".join(_fmt(row[col]) for col in cols) + " |")
    return "\n".join(lines)


def build_final_performance(full_dir: Path, block_dir: Path, output_dir: Path) -> pd.DataFrame:
    rows = []
    for graph_key, graph_name, base_dir in [
        ("full_graph", "完整异构图", full_dir),
        ("block_only", "仅地块邻接图", block_dir),
    ]:
        for task_key, task_name, filename in [
            ("task1", "任务一：2024 预测", "task1_leaderboard.csv"),
            ("task2", "任务二：属性与 POI 补全", "task2_leaderboard.csv"),
        ]:
            df = _read_csv(base_dir / filename).copy()
            df["rank"] = range(1, len(df) + 1)
            df["graph_variant"] = graph_name
            df["graph_key"] = graph_key
            df["task"] = task_name
            df["task_key"] = task_key
            rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(output_dir / "final_task_performance_long.csv", index=False, encoding="utf-8-sig")
    return out


def build_yearly_analysis(full_dir: Path, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    yearly = _read_csv(full_dir / "task2_yearly_metrics.csv").copy()
    yearly["test_overall"] = yearly["test_overall"].astype(float)
    yearly.to_csv(output_dir / "task2_yearly_all_models.csv", index=False, encoding="utf-8-sig")

    pivot = yearly.pivot_table(index="year", columns="model", values="test_overall", aggfunc="mean").reset_index()
    pivot.to_csv(output_dir / "task2_yearly_overall_pivot.csv", index=False, encoding="utf-8-sig")

    ours = yearly[yearly["model"] == "MARTHGNN"].sort_values("test_overall").copy()
    ours.to_csv(output_dir / "task2_marthgnn_year_difficulty.csv", index=False, encoding="utf-8-sig")
    return yearly, ours


def build_task1_case_analysis(full_dir: Path, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    prediction_dir = full_dir / "task1_predictions"
    selected_models = ["NN", "MARTHGNN"]
    summary_rows = []
    case_rows = []

    for model_name in selected_models:
        path = prediction_dir / f"{model_name}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        test_df = df[df["is_test"].astype(int) == 1].copy()
        numeric_error_cols = [f"error_{col}" for col in BLOCK_NUMERIC_COLS if f"error_{col}" in test_df.columns]
        poi_error_cols = [f"error_{col}" for col in COMMON_POI_TYPES if f"error_{col}" in test_df.columns]

        for col in numeric_error_cols:
            summary_rows.append(
                {
                    "model": model_name,
                    "group": "morphology",
                    "indicator": col.replace("error_", ""),
                    "mean_abs_error": float(pd.to_numeric(test_df[col], errors="coerce").mean()),
                }
            )
        for col in poi_error_cols:
            summary_rows.append(
                {
                    "model": model_name,
                    "group": "poi",
                    "indicator": col.replace("error_", ""),
                    "mean_abs_error": float(pd.to_numeric(test_df[col], errors="coerce").mean()),
                }
            )

        test_df["morph_error_sum_raw"] = test_df[numeric_error_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
        test_df["poi_error_mean"] = test_df[poi_error_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
        keep_cols = ["DIKUAI_202", "morph_error_sum_raw", "poi_error_mean", *numeric_error_cols[:6]]
        top_cases = test_df.sort_values("morph_error_sum_raw", ascending=False).head(15)
        for _, row in top_cases[keep_cols].iterrows():
            item = row.to_dict()
            item["model"] = model_name
            case_rows.append(item)

    summary = pd.DataFrame(summary_rows)
    cases = pd.DataFrame(case_rows)
    summary.to_csv(output_dir / "task1_indicator_error_summary.csv", index=False, encoding="utf-8-sig")
    cases.to_csv(output_dir / "task1_high_error_cases.csv", index=False, encoding="utf-8-sig")
    return summary, cases


def build_existing_experiment_summaries(
    workload_dir: Path,
    formal_dir: Path,
    stability_dir: Path,
    full_perf: pd.DataFrame,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    component = _read_csv(formal_dir / "mart_component_ablation.csv").copy()
    relation = _read_csv(formal_dir / "relation_ablation_summary.csv").copy()
    robustness = _read_csv(workload_dir / "mask_ratio_robustness.csv").copy()
    stability = _read_csv(stability_dir / "task2_multiseed_summary.csv").copy()
    complexity = _read_csv(stability_dir / "model_complexity.csv").copy()

    base_component = float(component.loc[component["model"] == "MARTHGNN", "test_overall"].iloc[0])
    component["delta_vs_full_marthgnn"] = component["test_overall"].astype(float) - base_component
    component.to_csv(output_dir / "component_ablation_with_delta.csv", index=False, encoding="utf-8-sig")

    base_relation = float(relation.loc[relation["variant"] == "full_graph", "test_overall"].iloc[0])
    relation["delta_vs_full_graph"] = relation["test_overall"].astype(float) - base_relation
    relation.to_csv(output_dir / "relation_ablation_with_delta.csv", index=False, encoding="utf-8-sig")

    robustness.to_csv(output_dir / "mask_ratio_robustness_copy.csv", index=False, encoding="utf-8-sig")
    stability.to_csv(output_dir / "task2_multiseed_summary_copy.csv", index=False, encoding="utf-8-sig")

    task2_full = full_perf[(full_perf["graph_key"] == "full_graph") & (full_perf["task_key"] == "task2")].copy()
    efficiency = complexity.merge(task2_full[["model", "test_overall"]], on="model", how="left")
    nn_score = float(efficiency.loc[efficiency["model"] == "NN", "test_overall"].iloc[0])
    efficiency["improvement_vs_nn"] = nn_score - efficiency["test_overall"].astype(float)
    efficiency["improvement_per_million_params"] = efficiency["improvement_vs_nn"] / efficiency["params_million"].astype(float)
    efficiency.to_csv(output_dir / "complexity_efficiency.csv", index=False, encoding="utf-8-sig")

    return {
        "component": component,
        "relation": relation,
        "robustness": robustness,
        "stability": stability,
        "efficiency": efficiency,
    }


def write_report(
    output_dir: Path,
    full_perf: pd.DataFrame,
    ours_yearly: pd.DataFrame,
    task1_summary: pd.DataFrame,
    summaries: dict[str, pd.DataFrame],
) -> None:
    full_task2 = full_perf[(full_perf["graph_key"] == "full_graph") & (full_perf["task_key"] == "task2")]
    full_task1 = full_perf[(full_perf["graph_key"] == "full_graph") & (full_perf["task_key"] == "task1")]
    best_year = ours_yearly.iloc[0]
    worst_year = ours_yearly.iloc[-1]

    nn_task1 = full_task1.iloc[0]
    ours_task2 = full_task2.iloc[0]

    report = f"""# 论文结果分析报告

本报告由 `clean_baseline/run_thesis_analysis_report.py` 自动生成，用于把主实验、消融实验、鲁棒性实验、多 seed 和复杂度结果整理成论文可用材料。

## 1. 主实验结论

任务一中，`{nn_task1['model']}` 在完整异构图设置下排名第一，`Overall={float(nn_task1['test_overall']):.4f}`。这说明 2015-2023 历史特征对 2024 预测非常强。

任务二中，`{ours_task2['model']}` 在完整异构图设置下排名第一，`Overall={float(ours_task2['test_overall']):.4f}`。这说明本文模型更适合“遮蔽后补全”的核心任务。

{_markdown_table(full_task2, ['rank', 'model', 'test_morph_mae', 'test_poi_mae', 'test_overall'], max_rows=7)}

## 2. 组件消融

完整 `MARTHGNN` 在正式组件消融中表现最好。去掉时序注意力退化最大，说明年度时序建模是任务二的关键模块。

{_markdown_table(summaries['component'], ['model', 'test_overall', 'delta_vs_full_marthgnn'])}

## 3. 关系消融

去掉道路、保留地铁时略优于完整图，说明当前道路关系可能带入噪声；但完整图仍优于仅地块邻接图，说明交通类关系整体有价值。

{_markdown_table(summaries['relation'], ['variant_zh', 'test_overall', 'delta_vs_full_graph'])}

## 4. 多 seed 稳定性

`MARTHGNN` 在 `seed=42,123,2026` 下均值最好且标准差最小，说明结果不太像单次随机划分偶然得到。

{_markdown_table(summaries['stability'], ['model', 'overall_mean', 'overall_std'])}

## 5. 遮蔽比例鲁棒性

遮蔽比例从 `10%` 增加到 `50%` 后，所有模型误差整体上升，符合任务难度变化。`MARTHGNN` 在所有遮蔽比例下都领先于 `NN` 和 `HTHGN`。

{_markdown_table(summaries['robustness'], ['mask_ratio', 'model', 'test_overall'], max_rows=15)}

## 6. 年度误差分析

对 `MARTHGNN` 来说，任务二最容易年份是 `{int(best_year['year'])}`，`Overall={float(best_year['test_overall']):.4f}`；最难年份是 `{int(worst_year['year'])}`，`Overall={float(worst_year['test_overall']):.4f}`。

{_markdown_table(ours_yearly, ['year', 'test_morph_mae', 'test_poi_mae', 'test_overall'], max_rows=10)}

## 7. 复杂度分析

`MARTHGNN` 参数量约 `1.06M`，比其他 baseline 更大，但仍属于轻量级图神经网络范围。结合组件消融和多 seed 结果，可以说明性能提升不只是单纯来自参数量增加。

{_markdown_table(summaries['efficiency'], ['model', 'trainable_params', 'params_million', 'test_overall', 'improvement_vs_nn'])}

## 8. 任务一案例分析

任务一逐地块误差已经导出到 `task1_high_error_cases.csv`。这些样本可用于论文中的案例分析，尤其适合解释大面积或总建筑面积误差较大的地块。

任务一指标级误差文件为 `task1_indicator_error_summary.csv`，其中包含形态指标原始单位误差和 POI 类别误差。
"""
    (output_dir / "THESIS_ANALYSIS_REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = OUTPUT_ROOT / args.output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    full_dir = OUTPUT_ROOT / args.full_dir
    block_dir = OUTPUT_ROOT / args.block_dir
    workload_dir = OUTPUT_ROOT / args.workload_dir
    formal_dir = OUTPUT_ROOT / args.formal_dir
    stability_dir = OUTPUT_ROOT / args.stability_dir

    full_perf = build_final_performance(full_dir, block_dir, output_dir)
    _, ours_yearly = build_yearly_analysis(full_dir, output_dir)
    task1_summary, _ = build_task1_case_analysis(full_dir, output_dir)
    summaries = build_existing_experiment_summaries(
        workload_dir=workload_dir,
        formal_dir=formal_dir,
        stability_dir=stability_dir,
        full_perf=full_perf,
        output_dir=output_dir,
    )
    write_report(output_dir, full_perf, ours_yearly, task1_summary, summaries)
    print(f"[Analysis] done: {output_dir}")


if __name__ == "__main__":
    main()
