"""Generate all Chapter 4 thesis charts using matplotlib."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ── Chinese font ──────────────────────────────────────────────
for fp in [
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simsun.ttc",
]:
    if Path(fp).exists():
        matplotlib.font_manager.fontManager.addfont(fp)
        prop = matplotlib.font_manager.FontProperties(fname=fp)
        font_family = prop.get_name()
        plt.rcParams["font.family"] = font_family
        plt.rcParams["axes.unicode_minus"] = False
        print(f"Using font: {font_family}")
        break
else:
    print("WARNING: No Chinese font found, text may not render correctly")

ROOT = Path(__file__).resolve().parent
CHART_DIR = ROOT / "charts"
CHART_DIR.mkdir(exist_ok=True)

OUTPUTS = Path(
    "C:/Users/刘子涵/PycharmProjects/PythonProject/clean_baseline/outputs"
)
FULL_DIR = OUTPUTS / "recent7_with_ours_professional_demo_final_20260510"
BLOCK_DIR = OUTPUTS / "recent7_with_ours_ablation_block_only_final_20260510"
ABLATION_DIR = OUTPUTS / "thesis_workload_formal_20260510"
STABILITY_DIR = OUTPUTS / "thesis_stability_20260510"
ANALYSIS_DIR = OUTPUTS / "thesis_analysis_20260510"
WORKLOAD_DIR = OUTPUTS / "thesis_workload_20260510"

# ── Consistent colour palettes ────────────────────────────────
MODEL_COLORS = {
    "NN": "#95A5A6",
    "GeoHG": "#3498DB",
    "HetGFD": "#E74C3C",
    "SE-HTGNN": "#F39C12",
    "HHGT": "#9B59B6",
    "HTHGN": "#1ABC9C",
    "MART-HGNN": "#E67E22",
}
MODEL_ORDER = ["NN", "GeoHG", "HetGFD", "SE-HTGNN", "HHGT", "HTHGN", "MART-HGNN"]
MODEL_ZH = {
    "NN": "NN", "GeoHG": "GeoHG", "HetGFD": "HetGFD",
    "SE-HTGNN": "SE-HTGNN", "HHGT": "HHGT", "HTHGN": "HTHGN",
    "MART-HGNN": "MART-HGNN",
}

# ── Helpers ──────────────────────────────────────────────────
def save(fig, name: str) -> Path:
    path = CHART_DIR / name
    fig.savefig(str(path), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


def model_color(model: str) -> str:
    return MODEL_COLORS.get(model, "#333333")


# ═══════════════════════════════════════════════════════════════
# Figure 4-1: Task 1 Overall bar chart (full graph)
# ═══════════════════════════════════════════════════════════════
def fig4_1_task1_overall():
    df = pd.read_csv(FULL_DIR / "task1_leaderboard.csv")
    df = df.set_index("model").reindex(MODEL_ORDER).reset_index()
    df["model"] = df["model"].replace({"MARTHGNN": "MART-HGNN", "SEHTGNN": "SE-HTGNN"})

    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = [model_color(m) for m in df["model"]]
    bars = ax.bar(range(len(df)), df["test_overall"], color=colors, edgecolor="white", width=0.65)

    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(i, row["test_overall"] + 0.005, f'{row["test_overall"]:.4f}',
                ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Highlight best
    best_idx = df["test_overall"].idxmin()
    bars[best_idx].set_edgecolor("#2C3E50")
    bars[best_idx].set_linewidth(2.5)

    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["model"], fontsize=10)
    ax.set_ylabel("Overall (Morph MAE + POI MAE)", fontsize=12)
    ax.set_title("Task 1: 2024 Prediction — Overall Comparison (Full Graph)", fontsize=14, fontweight="bold")
    ax.set_ylim(0, df["test_overall"].max() * 1.18)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.axhline(y=df["test_overall"].min(), color="#2C3E50", linestyle="--", linewidth=0.8, alpha=0.4)

    save(fig, "图4-1_任务一Overall对比柱状图.png")
    save(fig, "图4-1_任务一Overall对比柱状图.pdf")


# ═══════════════════════════════════════════════════════════════
# Figure 4-2: Task 2 Overall bar chart (full graph)
# ═══════════════════════════════════════════════════════════════
def fig4_2_task2_overall():
    df = pd.read_csv(FULL_DIR / "task2_leaderboard.csv")
    df = df.set_index("model").reindex(MODEL_ORDER).reset_index()
    df["model"] = df["model"].replace({"MARTHGNN": "MART-HGNN", "SEHTGNN": "SE-HTGNN"})

    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = [model_color(m) for m in df["model"]]
    bars = ax.bar(range(len(df)), df["test_overall"], color=colors, edgecolor="white", width=0.65)

    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(i, row["test_overall"] + 0.012, f'{row["test_overall"]:.4f}',
                ha="center", va="bottom", fontsize=9, fontweight="bold")

    best_idx = df["test_overall"].idxmin()
    bars[best_idx].set_edgecolor("#2C3E50")
    bars[best_idx].set_linewidth(2.5)

    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["model"], fontsize=10)
    ax.set_ylabel("Overall (Morph MAE + POI MAE)", fontsize=12)
    ax.set_title("Task 2: Attribute Completion — Overall Comparison (Full Graph)", fontsize=14, fontweight="bold")
    ax.set_ylim(0, df["test_overall"].max() * 1.18)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    save(fig, "图4-2_任务二Overall对比柱状图.png")
    save(fig, "图4-2_任务二Overall对比柱状图.pdf")


# ═══════════════════════════════════════════════════════════════
# Figure 4-3: Full vs Block-only graph comparison
# ═══════════════════════════════════════════════════════════════
def fig4_3_graph_comparison():
    t1_full = pd.read_csv(FULL_DIR / "task1_leaderboard.csv")
    t1_block = pd.read_csv(BLOCK_DIR / "task1_leaderboard.csv")
    t2_full = pd.read_csv(FULL_DIR / "task2_leaderboard.csv")
    t2_block = pd.read_csv(BLOCK_DIR / "task2_leaderboard.csv")

    def prep(df):
        df = df.copy()
        df["model"] = df["model"].replace({"MARTHGNN": "MART-HGNN", "SEHTGNN": "SE-HTGNN"})
        return df.set_index("model").reindex(MODEL_ORDER).reset_index()

    t1f = prep(t1_full)
    t1b = prep(t1_block)
    t2f = prep(t2_full)
    t2b = prep(t2_block)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    x = np.arange(len(MODEL_ORDER))
    w = 0.35

    # Task 1
    ax = axes[0]
    b1 = ax.bar(x - w/2, t1f["test_overall"], w, color="#3498DB", label="Full Graph", edgecolor="white")
    b2 = ax.bar(x + w/2, t1b["test_overall"], w, color="#95A5A6", label="Block-only Graph", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(t1f["model"], fontsize=9)
    ax.set_ylabel("Overall", fontsize=11)
    ax.set_title("Task 1: Prediction", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Task 2
    ax = axes[1]
    b1 = ax.bar(x - w/2, t2f["test_overall"], w, color="#E67E22", label="Full Graph", edgecolor="white")
    b2 = ax.bar(x + w/2, t2b["test_overall"], w, color="#95A5A6", label="Block-only Graph", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(t2f["model"], fontsize=9)
    ax.set_ylabel("Overall", fontsize=11)
    ax.set_title("Task 2: Attribute Completion", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle("Full Heterogeneous Graph vs. Block-only Graph", fontsize=14, fontweight="bold")
    save(fig, "图4-3_完整图与仅地块邻接图对比.png")
    save(fig, "图4-3_完整图与仅地块邻接图对比.pdf")


# ═══════════════════════════════════════════════════════════════
# Figure 4-4: Component ablation
# ═══════════════════════════════════════════════════════════════
def fig4_4_component_ablation():
    df = pd.read_csv(ABLATION_DIR / "mart_component_ablation.csv")
    # Map keys to readable labels
    label_map = {
        "MARTHGNN": "MART-HGNN\n(Full)",
        "MARTHGNN_NO_MISSING": "w/o Missing\nAwareness",
        "MARTHGNN_NO_HYPER": "w/o Hypergraph\nBranch",
        "MARTHGNN_SHARED_HEAD": "w/o Dual\nDecoder",
        "MARTHGNN_NO_TEMPATTN": "w/o Temporal\nAttention",
    }
    df["label"] = df["variant"].map(label_map)
    # Order
    order = ["MARTHGNN", "MARTHGNN_NO_MISSING", "MARTHGNN_NO_HYPER",
             "MARTHGNN_SHARED_HEAD", "MARTHGNN_NO_TEMPATTN"]
    df = df.set_index("variant").reindex(order).reset_index()

    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = ["#E67E22", "#3498DB", "#1ABC9C", "#9B59B6", "#E74C3C"]
    bars = ax.bar(range(len(df)), df["test_overall"], color=colors, edgecolor="white", width=0.6)

    baseline = df.loc[df["variant"] == "MARTHGNN", "test_overall"].values[0]
    for i, (_, row) in enumerate(df.iterrows()):
        val = row["test_overall"]
        delta = val - baseline
        sign = "+" if delta > 0 else ""
        ax.text(i, val + 0.006, f'{val:.4f} ({sign}{delta:.4f})',
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["label"], fontsize=10)
    ax.set_ylabel("Overall", fontsize=12)
    ax.set_title("MART-HGNN Component Ablation (Task 2, 80 epochs)", fontsize=14, fontweight="bold")
    ax.set_ylim(0, df["test_overall"].max() * 1.2)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Arrow annotation
    ax.annotate("Each component\ncontributes", xy=(0, baseline), xytext=(1.5, baseline - 0.04),
                arrowprops=dict(arrowstyle="->", color="#E67E22", lw=1.5),
                fontsize=10, color="#E67E22", fontweight="bold")

    save(fig, "图4-4_组件消融柱状图.png")
    save(fig, "图4-4_组件消融柱状图.pdf")


# ═══════════════════════════════════════════════════════════════
# Figure 4-5: Mask ratio robustness
# ═══════════════════════════════════════════════════════════════
def fig4_5_mask_robustness():
    df = pd.read_csv(WORKLOAD_DIR / "mask_ratio_robustness.csv")
    df = df[df["mask_ratio"].notna()]  # skip empty rows
    df["model"] = df["model"].replace({"MARTHGNN": "MART-HGNN"})

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for model in ["MART-HGNN", "HTHGN", "NN"]:
        sub = df[df["model"] == model]
        ax.plot(sub["mask_ratio"], sub["test_overall"], marker="o", linewidth=2.2,
                color=model_color(model), label=model, markersize=8)

    ax.set_xlabel("Mask Ratio", fontsize=12)
    ax.set_ylabel("Overall", fontsize=12)
    ax.set_title("Mask Ratio Robustness (Task 2)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, frameon=True)
    ax.grid(alpha=0.3, linestyle="--")
    ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

    # Annotate MART-HGNN values
    mart = df[df["model"] == "MART-HGNN"]
    for _, row in mart.iterrows():
        ax.annotate(f'{row["test_overall"]:.4f}',
                    (row["mask_ratio"], row["test_overall"]),
                    textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=8.5, color="#E67E22", fontweight="bold")

    save(fig, "图4-5_遮蔽比例鲁棒性折线图.png")
    save(fig, "图4-5_遮蔽比例鲁棒性折线图.pdf")


# ═══════════════════════════════════════════════════════════════
# Figure 4-6: Params vs Performance
# ═══════════════════════════════════════════════════════════════
def fig4_6_complexity():
    df = pd.read_csv(STABILITY_DIR / "model_complexity.csv")
    # Merge with task2 performance
    t2 = pd.read_csv(FULL_DIR / "task2_leaderboard.csv")
    t2["model"] = t2["model"].replace({"MARTHGNN": "MART-HGNN", "SEHTGNN": "SE-HTGNN"})
    perf = t2.set_index("model")["test_overall"].to_dict()

    df["model"] = df["model"].replace({"MARTHGNN": "MART-HGNN", "SEHTGNN": "SE-HTGNN"})
    df["overall"] = df["model"].map(perf)

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for _, row in df.iterrows():
        color = model_color(row["model"])
        ax.scatter(row["params_million"], row["overall"], s=180, color=color,
                   edgecolors="white", linewidth=1.5, zorder=5)
        offset = (8, 8) if row["model"] != "MART-HGNN" else (-10, -18)
        ax.annotate(row["model"], (row["params_million"], row["overall"]),
                    textcoords="offset points", xytext=offset,
                    fontsize=9, fontweight="bold", color=color, ha="center")

    ax.set_xlabel("Trainable Parameters (Millions)", fontsize=12)
    ax.set_ylabel("Task 2 Overall", fontsize=12)
    ax.set_title("Model Complexity vs. Performance", fontsize=14, fontweight="bold")
    ax.grid(alpha=0.3, linestyle="--")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))

    save(fig, "图4-6_参数量与性能关系图.png")
    save(fig, "图4-6_参数量与性能关系图.pdf")


# ═══════════════════════════════════════════════════════════════
# Figure 4-7: Relation ablation
# ═══════════════════════════════════════════════════════════════
def fig4_7_relation_ablation():
    df = pd.read_csv(ABLATION_DIR / "relation_ablation_summary.csv")
    label_map = {
        "full_graph": "Full Graph\n(地块+地铁+道路)",
        "no_road": "w/o Road\n(地块+地铁)",
        "no_metro": "w/o Metro\n(地块+道路)",
        "block_only": "Block Only\n(仅地块邻接)",
    }
    df["label"] = df["variant"].map(label_map)
    order = ["full_graph", "no_road", "block_only", "no_metro"]
    df = df.set_index("variant").reindex(order).reset_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#E67E22", "#3498DB", "#95A5A6", "#E74C3C"]
    bars = ax.bar(range(len(df)), df["test_overall"], color=colors, edgecolor="white", width=0.55)

    baseline = df.loc[df["variant"] == "full_graph", "test_overall"].values[0]
    for i, (_, row) in enumerate(df.iterrows()):
        val = row["test_overall"]
        delta = val - baseline
        sign = "+" if delta > 0 else ""
        ax.text(i, val + 0.004, f'{val:.5f} ({sign}{delta:.5f})',
                ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["label"], fontsize=10)
    ax.set_ylabel("Overall", fontsize=12)
    ax.set_title("Relation Ablation (Task 2, 80 epochs)", fontsize=14, fontweight="bold")
    ax.set_ylim(0, df["test_overall"].max() * 1.15)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    save(fig, "图4-7_关系消融柱状图.png")
    save(fig, "图4-7_关系消融柱状图.pdf")


# ═══════════════════════════════════════════════════════════════
# Figure 4-8: Multi-seed stability
# ═══════════════════════════════════════════════════════════════
def fig4_8_stability():
    df = pd.read_csv(STABILITY_DIR / "task2_multiseed_summary.csv")
    raw = pd.read_csv(STABILITY_DIR / "task2_multiseed_raw.csv")
    raw["model"] = raw["model"].replace({"MARTHGNN": "MART-HGNN"})
    df["model"] = df["model"].replace({"MARTHGNN": "MART-HGNN"})

    fig, ax = plt.subplots(figsize=(8, 5))
    models = ["MART-HGNN", "HTHGN", "NN"]
    x = np.arange(len(models))

    for i, model in enumerate(models):
        vals = raw[raw["model"] == model]["test_overall"].values
        mean = df[df["model"] == model]["overall_mean"].values[0]
        std = df[df["model"] == model]["overall_std"].values[0]
        color = model_color(model)

        # Individual seed points
        ax.scatter([i] * len(vals), vals, s=50, color=color, alpha=0.5, zorder=3,
                   edgecolors="white", linewidth=0.8)
        # Mean bar
        ax.bar(i, mean, 0.5, color=color, alpha=0.85, edgecolor="white", linewidth=1.5, zorder=2)
        # Error bar
        ax.errorbar(i, mean, yerr=std, fmt="none", ecolor="#2C3E50", capsize=8,
                    capthick=1.5, linewidth=1.5, zorder=4)

        ax.text(i, mean + std + 0.015, f'{mean:.4f} ± {std:.4f}',
                ha="center", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("Overall", fontsize=12)
    ax.set_title("Multi-seed Stability (Task 2, 3 seeds: 42/123/2026)", fontsize=14, fontweight="bold")
    ax.set_ylim(0, df["overall_mean"].max() * 1.2)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    save(fig, "图4-8_多seed稳定性图.png")
    save(fig, "图4-8_多seed稳定性图.pdf")


# ═══════════════════════════════════════════════════════════════
# Figure 4-9: Yearly error analysis (MART-HGNN)
# ═══════════════════════════════════════════════════════════════
def fig4_9_yearly():
    df = pd.read_csv(ANALYSIS_DIR / "task2_yearly_overall_pivot.csv")
    models_to_show = ["MARTHGNN", "HTHGN", "SEHTGNN", "NN"]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    markers = {"MARTHGNN": "o", "HTHGN": "s", "SEHTGNN": "^", "NN": "D"}

    for model in models_to_show:
        color = model_color(model.replace("SEHTGNN", "SE-HTGNN").replace("MARTHGNN", "MART-HGNN"))
        ax.plot(df["year"], df[model], marker=markers.get(model, "o"), linewidth=2,
                color=color, label=model.replace("MARTHGNN", "MART-HGNN").replace("SEHTGNN", "SE-HTGNN"),
                markersize=7)

    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Task 2 Overall", fontsize=12)
    ax.set_title("Yearly Performance Comparison (Task 2, Full Graph)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, linestyle="--")
    ax.set_xticks(df["year"].unique())
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

    # Highlight 2020 as outlier
    ax.annotate("2020 outlier\n(COVID-19?)", xy=(2020, df[df["year"] == 2020]["MARTHGNN"].values[0]),
                xytext=(2018.5, 0.42), arrowprops=dict(arrowstyle="->", color="#E74C3C", lw=1.5),
                fontsize=9, color="#E74C3C")

    save(fig, "图4-9_年度误差分析折线图.png")
    save(fig, "图4-9_年度误差分析折线图.pdf")


# ═══════════════════════════════════════════════════════════════
# Combined chart: Task 1 + Task 2 side-by-side (for overview)
# ═══════════════════════════════════════════════════════════════
def fig_combined_tasks():
    """A combined figure showing both tasks in one image."""
    t1 = pd.read_csv(FULL_DIR / "task1_leaderboard.csv")
    t2 = pd.read_csv(FULL_DIR / "task2_leaderboard.csv")

    def prep(df):
        df = df.copy()
        df["model"] = df["model"].replace({"MARTHGNN": "MART-HGNN", "SEHTGNN": "SE-HTGNN"})
        return df.set_index("model").reindex(MODEL_ORDER).reset_index()

    t1 = prep(t1)
    t2 = prep(t2)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    for ax, df, title, best_label in [
        (axes[0], t1, "Task 1: 2024 Prediction", "Best: NN"),
        (axes[1], t2, "Task 2: Attribute Completion", "Best: MART-HGNN"),
    ]:
        colors = [model_color(m) for m in df["model"]]
        ax.bar(range(len(df)), df["test_overall"], color=colors, edgecolor="white", width=0.6)
        for i, (_, row) in enumerate(df.iterrows()):
            ax.text(i, row["test_overall"] + 0.01, f'{row["test_overall"]:.4f}',
                    ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_xticks(range(len(df)))
        ax.set_xticklabels(df["model"], fontsize=9)
        ax.set_ylabel("Overall (lower is better)", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle("Main Results: Task 1 & Task 2 (Full Heterogeneous Graph)",
                 fontsize=14, fontweight="bold", y=1.02)
    save(fig, "图4-0_主结果双任务对比图.png")
    save(fig, "图4-0_主结果双任务对比图.pdf")


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating thesis charts...\n")
    fig_combined_tasks()
    fig4_1_task1_overall()
    fig4_2_task2_overall()
    fig4_3_graph_comparison()
    fig4_4_component_ablation()
    fig4_5_mask_robustness()
    fig4_6_complexity()
    fig4_7_relation_ablation()
    fig4_8_stability()
    fig4_9_yearly()
    print(f"\nDone! All charts saved to: {CHART_DIR}")
