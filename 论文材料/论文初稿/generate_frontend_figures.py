"""Generate Chapter 5 frontend UI screenshots using matplotlib.

Creates stylised "screenshot" images that mimic the Streamlit app's
key pages, using real experiment data.  These are cleaner than browser
screenshots and consistent with the other thesis figures.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ── Chinese font ──────────────────────────────────────────────
for fp in [
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/msyh.ttc",
]:
    if Path(fp).exists():
        matplotlib.font_manager.fontManager.addfont(fp)
        prop = matplotlib.font_manager.FontProperties(fname=fp)
        plt.rcParams["font.family"] = prop.get_name()
        plt.rcParams["axes.unicode_minus"] = False
        print(f"Font: {prop.get_name()}")
        break

ROOT = Path(__file__).resolve().parent
CHART_DIR = ROOT / "charts"
CHART_DIR.mkdir(exist_ok=True)

OUTPUTS = Path("C:/Users/刘子涵/PycharmProjects/PythonProject/clean_baseline/outputs")
FULL_DIR = OUTPUTS / "recent7_with_ours_professional_demo_final_20260510"
BLOCK_DIR = OUTPUTS / "recent7_with_ours_ablation_block_only_final_20260510"

FULL_SUMMARY = json.loads((FULL_DIR / "dashboard_summary.json").read_text(encoding="utf-8"))
BLOCK_SUMMARY = json.loads((BLOCK_DIR / "dashboard_summary.json").read_text(encoding="utf-8"))

T1_FULL = pd.read_csv(FULL_DIR / "task1_leaderboard.csv")
T2_FULL = pd.read_csv(FULL_DIR / "task2_leaderboard.csv")
T1_BLOCK = pd.read_csv(BLOCK_DIR / "task1_leaderboard.csv")
T2_BLOCK = pd.read_csv(BLOCK_DIR / "task2_leaderboard.csv")

BLUE = "#2F5F8F"
GREEN = "#2F7D62"
ORANGE = "#B56B2A"
GRAY = "#888888"
WHITE = "#FFFFFF"
BG = "#F8F9FA"
CARD_BG = "#FFFFFF"
ACCENT = "#1F2933"

MODEL_ORDER = ["NN", "GeoHG", "HetGFD", "SE-HTGNN", "HHGT", "HTHGN", "MART-HGNN"]
MODEL_COLORS = {
    "NN": "#95A5A6", "GeoHG": "#3498DB", "HetGFD": "#E74C3C",
    "SE-HTGNN": "#F39C12", "HHGT": "#9B59B6", "HTHGN": "#1ABC9C",
    "MART-HGNN": "#E67E22",
}


def save(fig, name: str):
    path = CHART_DIR / name
    fig.savefig(str(path), dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  Saved: {path}")


def _format_overall(val: float) -> str:
    return f"{val:.4f}"


# ═══════════════════════════════════════════════════════════════
# Figure 5-1: System architecture / workflow diagram
# ═══════════════════════════════════════════════════════════════
def fig5_1_system_flow():
    """Show the overall system workflow."""
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4)
    ax.axis("off")

    steps = [
        ("数据处理", "地块·POI·地铁·道路\n→ 异构图构建", "#3498DB"),
        ("模型训练", "NN · GeoHG · HetGFD\nSE-HTGNN · HHGT · HTHGN\nMART-HGNN", "#E67E22"),
        ("结果输出", "leaderboard CSV\npredictions · JSON", "#2F7D62"),
        ("前端展示", "Streamlit 可视化\n双结果对比 · 指标卡", "#9B59B6"),
    ]

    for i, (title, desc, color) in enumerate(steps):
        x = 1 + i * 2.5
        # Box
        rect = mpatches.FancyBboxPatch(
            (x - 0.9, 0.8), 1.8, 2.4,
            boxstyle="round,pad=0.15", facecolor=color, edgecolor="white",
            linewidth=2, alpha=0.15,
        )
        ax.add_patch(rect)
        rect2 = mpatches.FancyBboxPatch(
            (x - 0.9, 0.8), 1.8, 2.4,
            boxstyle="round,pad=0.15", facecolor="none", edgecolor=color,
            linewidth=2.5,
        )
        ax.add_patch(rect2)
        ax.text(x, 2.5, title, ha="center", va="center", fontsize=13, fontweight="bold", color=color)
        ax.text(x, 1.5, desc, ha="center", va="center", fontsize=9, color=ACCENT)

        if i < 3:
            ax.annotate("", xy=(x + 0.95, 2.0), xytext=(x + 1.55, 2.0),
                        arrowprops=dict(arrowstyle="->", color=GRAY, lw=2.5))

    ax.set_title("System Workflow: Data → Training → Results → Visualisation",
                 fontsize=15, fontweight="bold", color=ACCENT, pad=20)
    save(fig, "图5-1_系统运行流程图.png")
    save(fig, "图5-1_系统运行流程图.pdf")


# ═══════════════════════════════════════════════════════════════
# Figure 5-2: Homepage / Overview page
# ═══════════════════════════════════════════════════════════════
def fig5_2_overview():
    """Mimic the Streamlit overview page."""
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    # Title bar
    title_bar = mpatches.FancyBboxPatch((0.2, 6.3), 11.6, 0.6,
                                         boxstyle="round,pad=0.1", facecolor=BLUE, edgecolor="none")
    ax.add_patch(title_bar)
    ax.text(6, 6.6, "南京地块形态与功能预测展示系统", ha="center", va="center",
            fontsize=16, fontweight="bold", color=WHITE)

    # ---- Metric cards ----
    card_y = 5.1
    cards = [
        ("地块节点数", "3,065", GREEN),
        ("历史年份", "2015–2023", BLUE),
        ("地铁站点 (2024)", "36", ORANGE),
        ("道路节点 (2024)", "754", "#9B59B6"),
    ]
    for i, (label, value, color) in enumerate(cards):
        x = 0.8 + i * 2.8
        rect = mpatches.FancyBboxPatch((x, card_y), 2.5, 1.0,
                                        boxstyle="round,pad=0.08", facecolor=CARD_BG,
                                        edgecolor="#DDD", linewidth=1)
        ax.add_patch(rect)
        ax.text(x + 1.25, card_y + 0.55, value, ha="center", va="center",
                fontsize=20, fontweight="bold", color=color)
        ax.text(x + 1.25, card_y + 0.15, label, ha="center", va="center",
                fontsize=9, color=GRAY)

    # ---- Two result panels ----
    panel_y = 1.8
    panel_h = 3.0
    panel_w = 5.3

    y_offset = 3.0
    for side, label, summary, t1, t2, x0 in [
        ("left", "完整异构图 (地块+地铁+道路)", FULL_SUMMARY, T1_FULL, T2_FULL, 0.5),
        ("right", "仅地块邻接图", BLOCK_SUMMARY, T1_BLOCK, T2_BLOCK, 6.2),
    ]:
        # Panel background
        rect = mpatches.FancyBboxPatch((x0, y_offset), panel_w, panel_h,
                                        boxstyle="round,pad=0.1", facecolor=CARD_BG,
                                        edgecolor="#DDD", linewidth=1.5)
        ax.add_patch(rect)
        # Panel title
        ax.text(x0 + panel_w / 2, y_offset + panel_h - 0.25, label,
                ha="center", va="center", fontsize=11, fontweight="bold", color=ACCENT)

        # Task 1 best
        t1_best = summary["task1"]["best_model"]
        t1_score = summary["task1"]["best_score"]
        ax.text(x0 + 0.2, y_offset + panel_h - 0.75,
                f"Task 1 Best: {t1_best}", fontsize=10, fontweight="bold", color=BLUE)
        ax.text(x0 + 0.2, y_offset + panel_h - 1.05,
                f"Overall: {_format_overall(t1_score)}", fontsize=10, color=ACCENT)

        # Task 2 best
        t2_best = summary["task2"]["best_model"]
        t2_score = summary["task2"]["best_score"]
        ax.text(x0 + 0.2, y_offset + panel_h - 1.45,
                f"Task 2 Best: {t2_best}", fontsize=10, fontweight="bold", color=ORANGE)
        ax.text(x0 + 0.2, y_offset + panel_h - 1.75,
                f"Overall: {_format_overall(t2_score)}", fontsize=10, color=ACCENT)

        # Mini table header
        for j, hdr in enumerate(["Rank", "Model", "Overall"]):
            ax.text(x0 + 0.2 + j * 1.65, y_offset + 0.75, hdr, fontsize=8,
                    fontweight="bold", color=GRAY)

        # Top 3 models for Task 2
        t2_sorted = t2.sort_values("test_overall")
        for k, (_, row) in enumerate(t2_sorted.head(3).iterrows()):
            rank = k + 1
            model_name = row["model"].replace("MARTHGNN", "MART-HGNN").replace("SEHTGNN", "SE-HTGNN")
            ax.text(x0 + 0.2, y_offset + 0.5 - k * 0.25,
                    f"{rank}", fontsize=8, color=ACCENT)
            ax.text(x0 + 1.85, y_offset + 0.5 - k * 0.25,
                    model_name, fontsize=8, color=ACCENT)
            ax.text(x0 + 3.5, y_offset + 0.5 - k * 0.25,
                    _format_overall(row["test_overall"]), fontsize=8, color=ACCENT)

    ax.set_title("Streamlit Frontend — Overview Page", fontsize=15,
                 fontweight="bold", color=ACCENT, pad=20)
    save(fig, "图5-2_前端首页概览.png")
    save(fig, "图5-2_前端首页概览.pdf")


# ═══════════════════════════════════════════════════════════════
# Figure 5-3: Task 1 model comparison page
# ═══════════════════════════════════════════════════════════════
def fig5_3_task1_comparison():
    """Mimic the Task 1 model comparison page."""
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    # Header
    header = mpatches.FancyBboxPatch((0.2, 5.8), 11.6, 0.55,
                                      boxstyle="round,pad=0.1", facecolor=BLUE, edgecolor="none")
    ax.add_patch(header)
    ax.text(6, 6.08, "Task 1: 2024 Prediction — Model Comparison (Full Graph)",
            ha="center", va="center", fontsize=14, fontweight="bold", color=WHITE)

    # Table
    table_y = 1.5
    cols = ["Rank", "Model", "Morph MAE", "POI MAE", "Overall"]
    col_x = [0.8, 2.0, 4.5, 6.5, 9.0]
    col_w = [1.0, 2.0, 1.8, 1.8, 1.8]

    # Header row
    for j, (hdr, cx, cw) in enumerate(zip(cols, col_x, col_w)):
        rect = mpatches.FancyBboxPatch((cx, table_y + 2.6), cw, 0.35,
                                        boxstyle="round,pad=0.04", facecolor=BLUE, edgecolor="none", alpha=0.8)
        ax.add_patch(rect)
        ax.text(cx + cw / 2, table_y + 2.78, hdr, ha="center", va="center",
                fontsize=9, fontweight="bold", color=WHITE)

    # Data rows
    t1_sorted = T1_FULL.sort_values("test_overall")
    for i, (_, row) in enumerate(t1_sorted.iterrows()):
        y = table_y + 2.2 - i * 0.38
        bg_color = CARD_BG if i % 2 == 0 else "#F0F4F8"
        for cx, cw in zip(col_x, col_w):
            rect = mpatches.FancyBboxPatch((cx, y), cw, 0.35,
                                            boxstyle="round,pad=0.04", facecolor=bg_color,
                                            edgecolor="#EEE", linewidth=0.5)
            ax.add_patch(rect)

        model_name = row["model"].replace("MARTHGNN", "MART-HGNN").replace("SEHTGNN", "SE-HTGNN")
        is_best = (i == 0)
        color = "#E67E22" if is_best else ACCENT
        weight = "bold" if is_best else "normal"

        ax.text(col_x[0] + col_w[0] / 2, y + 0.18, str(i + 1),
                ha="center", va="center", fontsize=9, color=color, fontweight=weight)
        ax.text(col_x[1] + 0.1, y + 0.18, model_name,
                ha="left", va="center", fontsize=9, color=color, fontweight=weight)
        ax.text(col_x[2] + col_w[2] / 2, y + 0.18, f"{row['test_morph_mae']:.4f}",
                ha="center", va="center", fontsize=9, color=color)
        ax.text(col_x[3] + col_w[3] / 2, y + 0.18, f"{row['test_poi_mae']:.4f}",
                ha="center", va="center", fontsize=9, color=color)
        ax.text(col_x[4] + col_w[4] / 2, y + 0.18, f"{row['test_overall']:.4f}",
                ha="center", va="center", fontsize=9, color=color, fontweight=weight)

    # Callout
    ax.annotate("NN wins Task 1:\n历史特征对2024年预测\n具有较强解释力",
                xy=(col_x[1] + 1.0, table_y + 2.38), xytext=(8.5, 4.2),
                arrowprops=dict(arrowstyle="->", color="#E67E22", lw=2),
                fontsize=10, color="#E67E22", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF9E6", edgecolor="#D6B656"))

    save(fig, "图5-3_任务一模型对比页面.png")
    save(fig, "图5-3_任务一模型对比页面.pdf")


# ═══════════════════════════════════════════════════════════════
# Figure 5-4: Task 2 completion results page
# ═══════════════════════════════════════════════════════════════
def fig5_4_task2_results():
    """Mimic the Task 2 results page."""
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    # Header
    header = mpatches.FancyBboxPatch((0.2, 5.8), 11.6, 0.55,
                                      boxstyle="round,pad=0.1", facecolor=ORANGE, edgecolor="none")
    ax.add_patch(header)
    ax.text(6, 6.08, "Task 2: Attribute Completion — Model Comparison (Full Graph)",
            ha="center", va="center", fontsize=14, fontweight="bold", color=WHITE)

    # Table (same layout as Task 1 but with Task 2 data)
    table_y = 1.5
    cols = ["Rank", "Model", "Morph MAE", "POI MAE", "Overall"]
    col_x = [0.8, 2.0, 4.5, 6.5, 9.0]
    col_w = [1.0, 2.0, 1.8, 1.8, 1.8]

    # Header
    for j, (hdr, cx, cw) in enumerate(zip(cols, col_x, col_w)):
        rect = mpatches.FancyBboxPatch((cx, table_y + 2.6), cw, 0.35,
                                        boxstyle="round,pad=0.04", facecolor=ORANGE, edgecolor="none", alpha=0.8)
        ax.add_patch(rect)
        ax.text(cx + cw / 2, table_y + 2.78, hdr, ha="center", va="center",
                fontsize=9, fontweight="bold", color=WHITE)

    t2_sorted = T2_FULL.sort_values("test_overall")
    for i, (_, row) in enumerate(t2_sorted.iterrows()):
        y = table_y + 2.2 - i * 0.38
        bg_color = CARD_BG if i % 2 == 0 else "#F0F4F8"
        for cx, cw in zip(col_x, col_w):
            rect = mpatches.FancyBboxPatch((cx, y), cw, 0.35,
                                            boxstyle="round,pad=0.04", facecolor=bg_color,
                                            edgecolor="#EEE", linewidth=0.5)
            ax.add_patch(rect)

        model_name = row["model"].replace("MARTHGNN", "MART-HGNN").replace("SEHTGNN", "SE-HTGNN")
        is_best = (i == 0)
        color = "#2F7D62" if is_best else ACCENT
        weight = "bold" if is_best else "normal"

        ax.text(col_x[0] + col_w[0] / 2, y + 0.18, str(i + 1),
                ha="center", va="center", fontsize=9, color=color, fontweight=weight)
        ax.text(col_x[1] + 0.1, y + 0.18, model_name,
                ha="left", va="center", fontsize=9, color=color, fontweight=weight)
        ax.text(col_x[2] + col_w[2] / 2, y + 0.18, f"{row['test_morph_mae']:.4f}",
                ha="center", va="center", fontsize=9, color=color)
        ax.text(col_x[3] + col_w[3] / 2, y + 0.18, f"{row['test_poi_mae']:.4f}",
                ha="center", va="center", fontsize=9, color=color)
        ax.text(col_x[4] + col_w[4] / 2, y + 0.18, f"{row['test_overall']:.4f}",
                ha="center", va="center", fontsize=9, color=color, fontweight=weight)

    # Callout
    ax.annotate("MART-HGNN leads by\nlarge margin in Task 2:\n图结构+时序机制\n有效补全缺失属性",
                xy=(col_x[1] + 1.0, table_y + 2.38), xytext=(8.5, 4.2),
                arrowprops=dict(arrowstyle="->", color="#2F7D62", lw=2),
                fontsize=10, color="#2F7D62", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#EAF6F1", edgecolor="#2F7D62"))

    # Improvement bar
    nn_overall = T2_FULL[T2_FULL["model"] == "NN"]["test_overall"].values[0]
    mart_overall = T2_FULL[T2_FULL["model"] == "MARTHGNN"]["test_overall"].values[0]
    improvement = (nn_overall - mart_overall) / nn_overall * 100
    ax.text(6, 1.0, f"MART-HGNN vs NN: {improvement:.1f}% improvement ({_format_overall(mart_overall)} vs {_format_overall(nn_overall)})",
            ha="center", va="center", fontsize=10, fontweight="bold", color=GREEN,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#EAF6F1", edgecolor="#81C784"))

    save(fig, "图5-4_任务二补全结果页面.png")
    save(fig, "图5-4_任务二补全结果页面.pdf")


# ═══════════════════════════════════════════════════════════════
# Figure 5-5: Dual result comparison page
# ═══════════════════════════════════════════════════════════════
def fig5_5_dual_comparison():
    """Mimic the dual result comparison page."""
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    # Header
    header = mpatches.FancyBboxPatch((0.2, 6.2), 11.6, 0.55,
                                      boxstyle="round,pad=0.1", facecolor=ACCENT, edgecolor="none")
    ax.add_patch(header)
    ax.text(6, 6.48, "Dual Result Comparison: Full Graph vs Block-Only Graph",
            ha="center", va="center", fontsize=14, fontweight="bold", color=WHITE)

    # Two columns
    for side, label, color, t1, t2, x0 in [
        ("left", "Full Graph\n(地块+地铁+道路)", BLUE, T1_FULL, T2_FULL, 0.5),
        ("right", "Block-Only Graph\n(仅地块邻接)", GRAY, T1_BLOCK, T2_BLOCK, 6.2),
    ]:
        rect = mpatches.FancyBboxPatch((x0, 0.5), 5.3, 5.5,
                                        boxstyle="round,pad=0.1", facecolor=CARD_BG,
                                        edgecolor=color, linewidth=2)
        ax.add_patch(rect)
        ax.text(x0 + 2.65, 5.7, label, ha="center", va="center",
                fontsize=12, fontweight="bold", color=color)

        # Task 1 mini bar chart
        ax.text(x0 + 2.65, 5.1, "Task 1: Prediction", ha="center",
                fontsize=10, fontweight="bold", color=ACCENT)

        t1_sorted = t1.sort_values("test_overall")
        bar_y = 4.7
        bar_w = 0.55
        max_val = t1_sorted["test_overall"].max()
        for k, (_, row) in enumerate(t1_sorted.iterrows()):
            model = row["model"].replace("MARTHGNN", "MART-HGNN").replace("SEHTGNN", "SE-HTGNN")
            bar_len = row["test_overall"] / max_val * 4.5
            rect = mpatches.FancyBboxPatch((x0 + 0.4, bar_y - k * 0.55), bar_len, 0.4,
                                            boxstyle="round,pad=0.04",
                                            facecolor=MODEL_COLORS.get(model, "#CCC"),
                                            edgecolor="none", alpha=0.85)
            ax.add_patch(rect)
            ax.text(x0 + 0.4 + bar_len + 0.1, bar_y - k * 0.55 + 0.2,
                    f"{model}: {row['test_overall']:.4f}", fontsize=7, color=ACCENT, va="center")

        # Task 2 mini bar chart
        ax.text(x0 + 2.65, 2.4, "Task 2: Completion", ha="center",
                fontsize=10, fontweight="bold", color=ACCENT)

        t2_sorted = t2.sort_values("test_overall")
        bar_y2 = 2.0
        max_val2 = t2_sorted["test_overall"].max()
        for k, (_, row) in enumerate(t2_sorted.iterrows()):
            model = row["model"].replace("MARTHGNN", "MART-HGNN").replace("SEHTGNN", "SE-HTGNN")
            bar_len = row["test_overall"] / max_val2 * 4.5
            rect = mpatches.FancyBboxPatch((x0 + 0.4, bar_y2 - k * 0.55), bar_len, 0.4,
                                            boxstyle="round,pad=0.04",
                                            facecolor=MODEL_COLORS.get(model, "#CCC"),
                                            edgecolor="none", alpha=0.85)
            ax.add_patch(rect)
            ax.text(x0 + 0.4 + bar_len + 0.1, bar_y2 - k * 0.55 + 0.2,
                    f"{model}: {row['test_overall']:.4f}", fontsize=7, color=ACCENT, va="center")

    save(fig, "图5-5_双结果对比页面.png")
    save(fig, "图5-5_双结果对比页面.pdf")


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating frontend UI figures...\n")
    fig5_1_system_flow()
    fig5_2_overview()
    fig5_3_task1_comparison()
    fig5_4_task2_results()
    fig5_5_dual_comparison()
    print(f"\nDone! All UI figures saved to: {CHART_DIR}")
