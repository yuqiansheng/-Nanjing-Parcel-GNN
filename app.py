from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT / "clean_baseline" / "outputs"
RESULT_VARIANTS = {
    "full": {
        "label": "完整异构图",
        "caption": "地块 + 地铁 + 道路",
        "output_dir": OUTPUTS_DIR / "recent7_with_ours_professional_demo_final_20260510",
    },
    "block_only": {
        "label": "仅地块邻接图",
        "caption": "不含地铁与道路关系",
        "output_dir": OUTPUTS_DIR / "recent7_with_ours_ablation_block_only_final_20260510",
    },
}

MORPH_FEATURES = [
    "地块面积",
    "容积率",
    "总建筑面积",
    "建筑密度",
    "建筑最大高度",
    "建筑平均高度",
]

st.set_page_config(
    page_title="南京地块形态与功能预测展示系统",
    page_icon="📳",
    layout="wide",
)


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _load_result_bundle(variant_key: str) -> dict:
    config = RESULT_VARIANTS[variant_key]
    output_dir = config["output_dir"]
    return {
        **config,
        "key": variant_key,
        "summary": _read_json(output_dir / "dashboard_summary.json"),
        "task1": _read_csv(output_dir / "task1_leaderboard.csv"),
        "task2": _read_csv(output_dir / "task2_leaderboard.csv"),
        "task2_yearly": _read_csv(output_dir / "task2_yearly_metrics.csv"),
        "task1_dir": output_dir / "task1_predictions",
    }


def _load_all_result_bundles() -> dict[str, dict]:
    return {key: _load_result_bundle(key) for key in RESULT_VARIANTS}


def _format_metric(value: float | int | str | None) -> str:
    if value is None or value == "":
        return "-"
    return f"{float(value):.4f}"


def _top_row(df: pd.DataFrame) -> pd.Series | None:
    if df.empty:
        return None
    return df.iloc[0]


def _delta_text(candidate: float, baseline: float) -> str:
    return f"{candidate - baseline:+.4f}"


def _delta_judgement(candidate: float, baseline: float) -> str:
    delta = candidate - baseline
    if delta < -1e-12:
        return "仅邻接图略优"
    if delta > 1e-12:
        return "完整图更稳"
    return "两者基本一致"


def _highlight_min_column(series: pd.Series) -> list[str]:
    if series.empty:
        return []
    min_value = series.min()
    styles: list[str] = []
    for value in series:
        if pd.notna(value) and abs(float(value) - float(min_value)) < 1e-12:
            styles.append(
                "background-color: #0f766e; color: #ffffff; font-weight: 800; "
                "border: 2px solid #115e59;"
            )
        else:
            styles.append("")
    return styles


def _prepare_leaderboard(df: pd.DataFrame) -> pd.DataFrame:
    renamed = df.copy().rename(
        columns={
            "model_zh": "模型",
            "test_morph_mae": "形态 MAE",
            "test_poi_mae": "POI MAE",
            "test_poi_kl": "POI KL",
            "test_overall": "综合分数",
        }
    )
    renamed.insert(0, "排名", range(1, len(renamed) + 1))
    return renamed[["排名", "模型", "形态 MAE", "POI MAE", "POI KL", "综合分数"]]


def _style_leaderboard(df: pd.DataFrame) -> pd.io.formats.style.Styler:
    metric_cols = ["形态 MAE", "POI MAE", "POI KL", "综合分数"]
    return (
        df.style.format({col: "{:.4f}" for col in metric_cols})
        .apply(_highlight_min_column, subset=metric_cols)
        .set_properties(
            subset=["排名"],
            **{"font-weight": "700", "color": "#16324f", "text-align": "center"},
        )
        .set_properties(subset=["模型"], **{"font-weight": "600"})
    )


def _render_section_title(title: str, caption: str | None = None) -> None:
    caption_html = f"<p>{caption}</p>" if caption else ""
    st.markdown(
        f"""
        <div class="section-title">
            <h3>{title}</h3>
            {caption_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_best_metric_strip(df: pd.DataFrame) -> None:
    if df.empty:
        st.info("当前结果文件为空。")
        return
    best_morph = df.loc[df["test_morph_mae"].idxmin()]
    best_poi = df.loc[df["test_poi_mae"].idxmin()]
    best_kl = df.loc[df["test_poi_kl"].idxmin()]
    best_overall = df.loc[df["test_overall"].idxmin()]
    cards = [
        ("形态 MAE 最优", best_morph["model_zh"], best_morph["test_morph_mae"]),
        ("POI MAE 最优", best_poi["model_zh"], best_poi["test_poi_mae"]),
        ("POI KL 最优", best_kl["model_zh"], best_kl["test_poi_kl"]),
        ("综合分数最优", best_overall["model_zh"], best_overall["test_overall"]),
    ]
    cols = st.columns(4)
    for col, (label, model_name, value) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="best-metric-card">
                    <span>{label}</span>
                    <strong>{model_name}</strong>
                    <b>{_format_metric(value)}</b>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_metric_focus(df: pd.DataFrame, task_label: str) -> None:
    compact = _prepare_leaderboard(df)
    st.markdown(f"#### {task_label}模型对比矩阵")
    st.dataframe(
        _style_leaderboard(compact),
        use_container_width=True,
        hide_index=True,
        height=min(56 + len(compact) * 35, 340),
    )


def _render_dual_metric_chart(df: pd.DataFrame) -> None:
    if df.empty:
        return
    chart_df = (
        df.rename(
            columns={
                "model_zh": "模型",
                "test_morph_mae": "形态 MAE",
                "test_poi_mae": "POI MAE",
                "test_overall": "综合分数",
            }
        )[["模型", "形态 MAE", "POI MAE", "综合分数"]]
        .set_index("模型")
    )
    st.bar_chart(chart_df)


def _render_cross_task_overview(task1_df: pd.DataFrame, task2_df: pd.DataFrame, key_suffix: str) -> None:
    if task1_df.empty or task2_df.empty:
        st.info("当前版本缺少可展示的任务结果。")
        return

    task1_scores = task1_df.set_index("model_zh")["test_overall"]
    task2_scores = task2_df.set_index("model_zh")["test_overall"]
    compare_df = pd.DataFrame(
        {
            "模型": task1_scores.index,
            "任务一综合分数": task1_scores.values,
            "任务二综合分数": task1_scores.index.map(task2_scores),
        }
    )
    compare_df["双任务平均分"] = compare_df[["任务一综合分数", "任务二综合分数"]].mean(axis=1)
    compare_df = compare_df.sort_values("双任务平均分").reset_index(drop=True)
    compare_df.insert(0, "综合排名", range(1, len(compare_df) + 1))

    metric_cols = ["任务一综合分数", "任务二综合分数", "双任务平均分"]
    styler = (
        compare_df.style.format({col: "{:.4f}" for col in metric_cols})
        .apply(_highlight_min_column, subset=metric_cols)
        .set_properties(
            subset=["综合排名"],
            **{"font-weight": "700", "color": "#16324f", "text-align": "center"},
        )
        .set_properties(subset=["模型"], **{"font-weight": "600"})
    )
    st.dataframe(styler, use_container_width=True, hide_index=True, height=280)

    selected = st.selectbox(
        "查看同一模型在两个任务中的表现",
        compare_df["模型"].tolist(),
        key=f"cross_task_model_{key_suffix}",
    )
    task1_row = task1_df.loc[task1_df["model_zh"] == selected].iloc[0]
    task2_row = task2_df.loc[task2_df["model_zh"] == selected].iloc[0]

    left, right = st.columns(2)
    with left:
        st.markdown(
            f"""
            <div class="comparison-card">
                <h4>任务一</h4>
                <div class="comparison-card__model">{selected}</div>
                <div class="comparison-grid">
                    <div><span>形态 MAE</span><strong>{_format_metric(task1_row["test_morph_mae"])}</strong></div>
                    <div><span>POI MAE</span><strong>{_format_metric(task1_row["test_poi_mae"])}</strong></div>
                    <div><span>POI KL</span><strong>{_format_metric(task1_row["test_poi_kl"])}</strong></div>
                    <div><span>综合分数</span><strong>{_format_metric(task1_row["test_overall"])}</strong></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"""
            <div class="comparison-card comparison-card--accent">
                <h4>任务二</h4>
                <div class="comparison-card__model">{selected}</div>
                <div class="comparison-grid">
                    <div><span>形态 MAE</span><strong>{_format_metric(task2_row["test_morph_mae"])}</strong></div>
                    <div><span>POI MAE</span><strong>{_format_metric(task2_row["test_poi_mae"])}</strong></div>
                    <div><span>POI KL</span><strong>{_format_metric(task2_row["test_poi_kl"])}</strong></div>
                    <div><span>综合分数</span><strong>{_format_metric(task2_row["test_overall"])}</strong></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_variant_panel(bundle: dict, df: pd.DataFrame, task_label: str) -> None:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    _render_section_title(bundle["label"], bundle["caption"])
    _render_best_metric_strip(df)
    _render_metric_focus(df, task_label)
    st.markdown("#### 关键指标横向对比")
    _render_dual_metric_chart(df)
    st.markdown("</div>", unsafe_allow_html=True)


def _variant_summary_df(result_bundles: dict[str, dict]) -> pd.DataFrame:
    rows: list[dict] = []
    for key in ("full", "block_only"):
        bundle = result_bundles[key]
        summary = bundle.get("summary", {})
        stats = summary.get("data_stats", {})
        rows.append(
            {
                "版本": bundle["label"],
                "任务一最佳模型": summary.get("task1", {}).get("best_model", "-"),
                "任务一Overall": summary.get("task1", {}).get("best_score", float("nan")),
                "任务二最佳模型": summary.get("task2", {}).get("best_model", "-"),
                "任务二Overall": summary.get("task2", {}).get("best_score", float("nan")),
                "地铁节点": stats.get("metro_nodes_2024", "-"),
                "道路节点": stats.get("road_nodes_2024", "-"),
            }
        )
    return pd.DataFrame(rows)


def inject_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(180, 217, 255, 0.55), transparent 30%),
                radial-gradient(circle at top right, rgba(255, 227, 196, 0.6), transparent 28%),
                linear-gradient(180deg, #f6f8fb 0%, #eef3f8 100%);
            color: #173552;
        }
        .stApp p,
        .stApp label,
        .stApp li,
        .stApp span,
        .stApp div,
        .stApp small,
        .stApp button {
            color: #173552;
        }
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] span,
        [data-testid="stMarkdownContainer"] strong,
        [data-testid="stMarkdownContainer"] div {
            color: #173552;
        }
        header[data-testid="stHeader"] {
            background: transparent;
            height: 0;
        }
        .stAppToolbar,
        div[data-testid="stToolbar"],
        div[data-testid="stDecoration"] {
            display: none;
        }
        .block-container {
            padding-top: 0.45rem;
            padding-bottom: 0.8rem;
            max-width: 1320px;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f4f8fb 0%, #eaf1f7 100%);
            border-right: 1px solid rgba(17, 54, 84, 0.08);
        }
        section[data-testid="stSidebar"] > div {
            padding-top: 0.65rem;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 0.4rem;
            padding-bottom: 0.7rem;
            padding-left: 0.8rem;
            padding-right: 0.8rem;
        }
        .hero {
            background: linear-gradient(135deg, #123b5d 0%, #246a73 52%, #8fae7d 100%);
            padding: 0.95rem 1.15rem;
            border-radius: 16px;
            color: white;
            box-shadow: 0 18px 36px rgba(20, 45, 70, 0.18);
            margin-bottom: 0.45rem;
        }
        .hero h1 {
            margin: 0;
            font-size: 1.55rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            color: #ffffff;
        }
        .hero p {
            margin: 0.3rem 0 0 0;
            font-size: 0.9rem;
            line-height: 1.45;
            color: rgba(255,255,255,0.92);
        }
        .section-card {
            background: rgba(255, 255, 255, 0.88);
            border: 1px solid rgba(15, 58, 92, 0.08);
            border-radius: 15px;
            padding: 0.75rem 0.9rem;
            box-shadow: 0 8px 18px rgba(21, 41, 63, 0.07);
            margin-bottom: 0.55rem;
        }
        div[data-testid="metric-container"] {
            background: rgba(255,255,255,0.9);
            border: 1px solid rgba(15, 58, 92, 0.08);
            padding: 0.5rem 0.65rem;
            border-radius: 12px;
            box-shadow: 0 6px 12px rgba(21, 41, 63, 0.06);
        }
        div[data-testid="metric-container"] label,
        div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
            line-height: 1.1;
            color: #16324f !important;
        }
        div[data-testid="metric-container"] label {
            font-size: 0.82rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.25rem;
            color: #10263d !important;
        }
        h1, h2, h3, h4, h5, h6 {
            color: #173552;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
        }
        .stTabs [data-baseweb="tab"] {
            padding-top: 0.25rem;
            padding-bottom: 0.25rem;
            border-radius: 10px 10px 0 0;
            background: rgba(255,255,255,0.68);
            color: #173552 !important;
        }
        .stTabs [aria-selected="true"] {
            background: rgba(255,255,255,0.96) !important;
            color: #10263d !important;
            font-weight: 700;
        }
        .small-note {
            color: #4b6177;
            font-size: 0.84rem;
            line-height: 1.45;
        }
        .section-title {
            display: flex;
            align-items: end;
            justify-content: space-between;
            gap: 0.8rem;
            margin-bottom: 0.45rem;
        }
        .section-title h3 {
            margin: 0 !important;
            color: #173552;
        }
        .section-title p {
            margin: 0;
            color: #60788e;
            font-size: 0.8rem;
        }
        .sidebar-panel {
            background: rgba(255,255,255,0.82);
            border: 1px solid rgba(17, 54, 84, 0.08);
            border-radius: 14px;
            padding: 0.8rem 0.85rem;
            margin-bottom: 0.7rem;
            box-shadow: 0 8px 18px rgba(27, 46, 67, 0.06);
        }
        .sidebar-panel--muted {
            background: rgba(248, 251, 253, 0.92);
        }
        .sidebar-panel--accent {
            background: linear-gradient(180deg, rgba(240,248,245,0.95), rgba(235,244,249,0.96));
        }
        .sidebar-eyebrow {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #688095;
            margin-bottom: 0.18rem;
        }
        .sidebar-title {
            font-size: 1.02rem;
            font-weight: 800;
            color: #173552;
            margin-bottom: 0.22rem;
        }
        .sidebar-text,
        .sidebar-note {
            font-size: 0.8rem;
            line-height: 1.45;
            color: #587086;
        }
        .sidebar-section {
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: #6b8296;
            margin-bottom: 0.45rem;
            text-transform: uppercase;
        }
        .sidebar-kpi {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            padding: 0.42rem 0;
            border-bottom: 1px solid rgba(17, 54, 84, 0.06);
        }
        .sidebar-kpi:last-child {
            border-bottom: none;
            padding-bottom: 0;
        }
        .sidebar-kpi span {
            font-size: 0.78rem;
            color: #60788e;
        }
        .sidebar-kpi strong {
            font-size: 0.82rem;
            color: #173552;
            text-align: right;
        }
        .sidebar-chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            margin-bottom: 0.5rem;
        }
        .sidebar-chip {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 0.22rem 0.55rem;
            background: rgba(22, 50, 79, 0.08);
            color: #173552;
            font-size: 0.74rem;
            font-weight: 600;
        }
        section[data-testid="stSidebar"] .stRadio > div {
            gap: 0.35rem;
        }
        section[data-testid="stSidebar"] .stRadio [role="radiogroup"] {
            background: rgba(255,255,255,0.84);
            border: 1px solid rgba(17, 54, 84, 0.08);
            border-radius: 14px;
            padding: 0.35rem;
            box-shadow: 0 8px 18px rgba(27, 46, 67, 0.05);
        }
        section[data-testid="stSidebar"] .stRadio [data-baseweb="radio"] {
            margin: 0;
            padding: 0.45rem 0.55rem;
            border-radius: 10px;
            background: transparent;
        }
        section[data-testid="stSidebar"] .stRadio [data-baseweb="radio"]:has(input:checked) {
            background: linear-gradient(135deg, rgba(20,59,93,0.94), rgba(36,106,115,0.92));
        }
        section[data-testid="stSidebar"] .stRadio [data-baseweb="radio"]:has(input:checked) label p {
            color: #ffffff !important;
            font-weight: 700;
        }
        section[data-testid="stSidebar"] .stRadio [data-baseweb="radio"] label p {
            color: #1b3956;
            font-size: 0.86rem;
        }
        div[data-baseweb="select"] > div,
        div[data-baseweb="base-input"] > div,
        div[data-baseweb="tag"] {
            background: rgba(255,255,255,0.92);
            color: #173552 !important;
            border-color: rgba(17, 54, 84, 0.12);
        }
        div[data-baseweb="select"] input,
        div[data-baseweb="select"] span,
        div[data-baseweb="tag"] span {
            color: #173552 !important;
        }
        div[role="listbox"] *,
        ul[role="listbox"] * {
            color: #173552 !important;
        }
        .best-metric-card {
            background: linear-gradient(180deg, rgba(246,250,253,0.98), rgba(235,243,250,0.96));
            border: 1px solid rgba(15, 58, 92, 0.08);
            border-radius: 12px;
            padding: 0.65rem 0.75rem;
            min-height: 92px;
        }
        .best-metric-card span {
            display: block;
            font-size: 0.75rem;
            color: #5a7186;
            margin-bottom: 0.22rem;
        }
        .best-metric-card strong {
            display: block;
            color: #143250;
            font-size: 0.95rem;
            line-height: 1.3;
        }
        .best-metric-card b {
            display: block;
            margin-top: 0.25rem;
            font-size: 1.05rem;
            color: #0d2236;
        }
        div[data-testid="stDataFrame"] {
            border-radius: 12px;
            overflow: hidden;
        }
        div[data-testid="stDataFrame"] *,
        div[data-testid="stTable"] * {
            color: #173552 !important;
        }
        .comparison-card {
            background: linear-gradient(180deg, rgba(249,251,253,0.98), rgba(240,245,250,0.96));
            border: 1px solid rgba(15, 58, 92, 0.08);
            border-radius: 14px;
            padding: 0.8rem 0.9rem;
            min-height: 180px;
        }
        .comparison-card--accent {
            background: linear-gradient(180deg, rgba(241,248,245,0.98), rgba(235,244,249,0.96));
        }
        .comparison-card h4 {
            margin: 0 0 0.25rem 0;
            color: #173552;
        }
        .comparison-card__model {
            font-size: 0.9rem;
            font-weight: 700;
            color: #43627d;
            margin-bottom: 0.6rem;
        }
        .comparison-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.5rem 0.7rem;
        }
        .comparison-grid div {
            background: rgba(255,255,255,0.74);
            border-radius: 10px;
            padding: 0.45rem 0.5rem;
        }
        .comparison-grid span {
            display: block;
            font-size: 0.74rem;
            color: #5e788f;
            margin-bottom: 0.15rem;
        }
        .comparison-grid strong {
            color: #10263d;
            font-size: 0.98rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(result_bundles: dict[str, dict]) -> None:
    full_summary = result_bundles["full"].get("summary", {})
    block_summary = result_bundles["block_only"].get("summary", {})
    st.markdown(
        """
        <div class="hero">
            <h1>南京地块形态与功能预测展示系统</h1>
            <p>
                当前页面同时展示两套结果：一套使用地块、地铁、道路的完整异构图，
                另一套仅保留地块邻接关系，便于直接比较“加入/不加入地铁与道路关系”后的效果差异。
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("完整图任务一最佳", full_summary.get("task1", {}).get("best_model", "-"))
    with col2:
        st.metric("完整图任务二最佳", full_summary.get("task2", {}).get("best_model", "-"))
    with col3:
        st.metric("仅邻接图任务一最佳", block_summary.get("task1", {}).get("best_model", "-"))
    with col4:
        st.metric("仅邻接图任务二最佳", block_summary.get("task2", {}).get("best_model", "-"))


def render_sidebar(summary: dict) -> str:
    stats = summary.get("data_stats", {})
    task1 = summary.get("task1", {})
    task2 = summary.get("task2", {})

    st.sidebar.markdown(
        """
        <div class="sidebar-panel">
            <div class="sidebar-eyebrow">Dashboard</div>
            <div class="sidebar-title">模型展示导航</div>
            <div class="sidebar-text">当前侧边栏以完整异构图的基础数据为主，同时页面主体会并排展示完整图与仅邻接图两套结果。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    menu = st.sidebar.radio(
        "选择展示模块",
        ["项目概览", "任务一：2024 时序预测", "任务二：相邻地块补全", "模型资产"],
        label_visibility="collapsed",
    )

    st.sidebar.markdown(
        f"""
        <div class="sidebar-panel sidebar-panel--muted">
            <div class="sidebar-section">关键摘要</div>
            <div class="sidebar-kpi"><span>任务一最佳</span><strong>{task1.get("best_model", "-")}</strong></div>
            <div class="sidebar-kpi"><span>任务二最佳</span><strong>{task2.get("best_model", "-")}</strong></div>
            <div class="sidebar-kpi"><span>目标年份</span><strong>{stats.get("target_year", "-")}</strong></div>
            <div class="sidebar-kpi"><span>结果版本</span><strong>2 套</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    years = stats.get("history_years", [])
    year_text = f"{min(years)} - {max(years)}" if years else "-"
    st.sidebar.markdown(
        f"""
        <div class="sidebar-panel sidebar-panel--accent">
            <div class="sidebar-section">数据范围</div>
            <div class="sidebar-chip-row">
                <span class="sidebar-chip">历史 {year_text}</span>
                <span class="sidebar-chip">预测 {stats.get("target_year", "-")}</span>
            </div>
            <div class="sidebar-note">
                地块 {stats.get("block_nodes", "-")} 个，地铁 {stats.get("metro_nodes_2024", "-")} 个，道路 {stats.get("road_nodes_2024", "-")} 个。
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    return menu


def render_overview(result_bundles: dict[str, dict]) -> None:
    full_bundle = result_bundles["full"]
    block_bundle = result_bundles["block_only"]
    summary = full_bundle.get("summary", {})
    stats = summary.get("data_stats", {})

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("项目概览")
    cols = st.columns(5)
    cols[0].metric("地块节点", stats.get("block_nodes", "-"))
    cols[1].metric("完整图地铁节点", stats.get("metro_nodes_2024", "-"))
    cols[2].metric("完整图道路节点", stats.get("road_nodes_2024", "-"))
    cols[3].metric("目标年份", stats.get("target_year", "-"))
    cols[4].metric("历史跨度", f"{len(stats.get('history_years', []))} 年")

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("### 任务说明")
        st.write(summary.get("task1", {}).get("name", ""))
        st.write(summary.get("task2", {}).get("name", ""))
    with right:
        poi_types = stats.get("poi_types", [])
        if poi_types:
            st.markdown("### POI 功能类别")
            st.write("、".join(poi_types))
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    _render_section_title("两套图结构结果总览", "把加入与不加入地铁/道路关系后的主结果放在同一处直接比较")
    variant_df = _variant_summary_df(result_bundles)
    metric_cols = ["任务一Overall", "任务二Overall"]
    variant_styler = (
        variant_df.style.format({col: "{:.4f}" for col in metric_cols})
        .apply(_highlight_min_column, subset=metric_cols)
        .set_properties(subset=["版本"], **{"font-weight": "700"})
        .set_properties(subset=["任务一最佳模型", "任务二最佳模型"], **{"font-weight": "600"})
    )
    st.dataframe(variant_styler, use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        full_task1 = full_bundle["summary"].get("task1", {})
        full_task2 = full_bundle["summary"].get("task2", {})
        st.markdown(
            f"""
            <div class="comparison-card">
                <h4>{full_bundle['label']}</h4>
                <div class="comparison-card__model">{full_bundle['caption']}</div>
                <div class="comparison-grid">
                    <div><span>任务一最佳模型</span><strong>{full_task1.get('best_model', '-')}</strong></div>
                    <div><span>任务一 Overall</span><strong>{_format_metric(full_task1.get('best_score'))}</strong></div>
                    <div><span>任务二最佳模型</span><strong>{full_task2.get('best_model', '-')}</strong></div>
                    <div><span>任务二 Overall</span><strong>{_format_metric(full_task2.get('best_score'))}</strong></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        block_task1 = block_bundle["summary"].get("task1", {})
        block_task2 = block_bundle["summary"].get("task2", {})
        st.markdown(
            f"""
            <div class="comparison-card comparison-card--accent">
                <h4>{block_bundle['label']}</h4>
                <div class="comparison-card__model">{block_bundle['caption']}</div>
                <div class="comparison-grid">
                    <div><span>任务一最佳模型</span><strong>{block_task1.get('best_model', '-')}</strong></div>
                    <div><span>任务一 Overall</span><strong>{_format_metric(block_task1.get('best_score'))}</strong></div>
                    <div><span>任务二最佳模型</span><strong>{block_task2.get('best_model', '-')}</strong></div>
                    <div><span>任务二 Overall</span><strong>{_format_metric(block_task2.get('best_score'))}</strong></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    tabs = st.tabs(["完整异构图双任务总览", "仅地块邻接图双任务总览"])
    with tabs[0]:
        _render_cross_task_overview(full_bundle["task1"], full_bundle["task2"], "full")
    with tabs[1]:
        _render_cross_task_overview(block_bundle["task1"], block_bundle["task2"], "block_only")
    st.markdown("</div>", unsafe_allow_html=True)


def render_task1(result_bundles: dict[str, dict]) -> None:
    full_bundle = result_bundles["full"]
    block_bundle = result_bundles["block_only"]
    full_df = full_bundle["task1"]
    block_df = block_bundle["task1"]
    if full_df.empty or block_df.empty:
        st.warning("尚未检测到任务一的完整结果，请先运行训练。")
        return

    full_top = _top_row(full_df)
    block_top = _top_row(block_df)
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("任务一：2024 年时序预测")
    st.markdown(
        '<div class="small-note">这里把两种图结构同时展示：完整异构图使用地块、地铁、道路关系，'
        '仅地块邻接图只保留地块之间的邻接边，用于观察地铁/道路关系是否真的带来提升。</div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(3)
    cols[0].metric("完整图最佳", full_top["model_zh"], f"Overall {_format_metric(full_top['test_overall'])}")
    cols[1].metric("仅邻接图最佳", block_top["model_zh"], f"Overall {_format_metric(block_top['test_overall'])}")
    cols[2].metric(
        "差值（仅邻接图 - 完整图）",
        _delta_text(float(block_top["test_overall"]), float(full_top["test_overall"])),
        _delta_judgement(float(block_top["test_overall"]), float(full_top["test_overall"])),
    )
    st.markdown("</div>", unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        _render_variant_panel(full_bundle, full_df, "任务一")
    with right:
        _render_variant_panel(block_bundle, block_df, "任务一")

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    _render_section_title("地块级预测明细", "可切换查看完整异构图和仅地块邻接图下的预测结果文件")
    selected_variant = st.radio(
        "查看哪一套任务一预测文件",
        options=list(RESULT_VARIANTS.keys()),
        format_func=lambda key: RESULT_VARIANTS[key]["label"],
        horizontal=True,
        key="task1_variant_radio",
    )
    active_bundle = result_bundles[selected_variant]
    active_df = active_bundle["task1"]
    st.markdown(
        f'<div class="small-note">当前查看：{active_bundle["label"]}（{active_bundle["caption"]}）</div>',
        unsafe_allow_html=True,
    )

    selected_model = st.selectbox(
        "选择任务一模型",
        active_df["model_zh"].tolist(),
        key=f"task1_model_{selected_variant}",
    )
    selected_key = active_df.loc[active_df["model_zh"] == selected_model, "model"].iloc[0]
    pred_df = _read_csv(active_bundle["task1_dir"] / f"{selected_key}.csv")
    if pred_df.empty:
        st.info("该版本下暂未找到对应模型的地块级预测文件。")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    test_only = st.toggle("仅查看测试集样本", value=True, key=f"task1_test_only_{selected_variant}")
    view_df = pred_df[pred_df["is_test"] == 1].copy() if test_only and "is_test" in pred_df.columns else pred_df.copy()

    morph_actual_cols = [
        col for col in pred_df.columns if col.startswith("actual_") and any(name in col for name in MORPH_FEATURES)
    ]
    morph_pred_cols = [
        col for col in pred_df.columns if col.startswith("pred_") and any(name in col for name in MORPH_FEATURES)
    ]
    morph_err_cols = [
        col for col in pred_df.columns if col.startswith("error_") and any(name in col for name in MORPH_FEATURES)
    ]

    poi_base_names: list[str] = []
    for col in pred_df.columns:
        if col.startswith("actual_"):
            base = col.replace("actual_", "")
            if base not in MORPH_FEATURES:
                poi_base_names.append(base)

    tabs = st.tabs(["形态指标对比", "POI 分布对比"])
    with tabs[0]:
        display_cols = [pred_df.columns[0], *morph_actual_cols, *morph_pred_cols, *morph_err_cols]
        morph_df = view_df[display_cols].head(120).rename(
            columns=lambda c: c.replace("actual_", "实际_").replace("pred_", "预测_").replace("error_", "误差_")
        )
        st.dataframe(morph_df, use_container_width=True, height=390)
    with tabs[1]:
        default_poi = poi_base_names[:4] if poi_base_names else []
        chosen_poi = st.multiselect(
            "选择需要对比的 POI 类别",
            poi_base_names,
            default=default_poi,
            key=f"poi_compare_{selected_variant}",
        )
        poi_cols = [pred_df.columns[0]]
        for poi_name in chosen_poi:
            poi_cols.extend([f"actual_{poi_name}", f"pred_{poi_name}", f"error_{poi_name}"])
        poi_df = view_df[poi_cols].head(120).rename(
            columns=lambda c: c.replace("actual_", "实际_").replace("pred_", "预测_").replace("error_", "误差_")
        )
        st.dataframe(poi_df, use_container_width=True, height=390)
    st.markdown("</div>", unsafe_allow_html=True)


def render_task2(result_bundles: dict[str, dict]) -> None:
    full_bundle = result_bundles["full"]
    block_bundle = result_bundles["block_only"]
    full_df = full_bundle["task2"]
    block_df = block_bundle["task2"]
    full_year_df = full_bundle["task2_yearly"]
    block_year_df = block_bundle["task2_yearly"]
    if full_df.empty or block_df.empty or full_year_df.empty or block_year_df.empty:
        st.warning("尚未检测到任务二的完整结果，请先运行训练。")
        return

    full_top = _top_row(full_df)
    block_top = _top_row(block_df)
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("任务二：相邻地块属性与 POI 补全")
    st.markdown(
        '<div class="small-note">任务二重点看遮蔽后补全效果。这里同样把完整异构图与仅地块邻接图并排展示，'
        '方便判断地铁/道路关系在补全任务中是增益还是噪声。</div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(3)
    cols[0].metric("完整图最佳", full_top["model_zh"], f"Overall {_format_metric(full_top['test_overall'])}")
    cols[1].metric("仅邻接图最佳", block_top["model_zh"], f"Overall {_format_metric(block_top['test_overall'])}")
    cols[2].metric(
        "差值（仅邻接图 - 完整图）",
        _delta_text(float(block_top["test_overall"]), float(full_top["test_overall"])),
        _delta_judgement(float(block_top["test_overall"]), float(full_top["test_overall"])),
    )
    st.markdown("</div>", unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        _render_variant_panel(full_bundle, full_df, "任务二")
    with right:
        _render_variant_panel(block_bundle, block_df, "任务二")

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    _render_section_title("年度补全效果", "同时查看两套图结构在不同年份的补全表现")
    left, right = st.columns(2)
    with left:
        st.markdown(f"#### {full_bundle['label']}")
        selected_model_full = st.selectbox(
            "选择完整异构图模型",
            full_df["model_zh"].tolist(),
            key="task2_model_full",
        )
        yearly_full = full_year_df[full_year_df["model_zh"] == selected_model_full].copy()
        st.dataframe(yearly_full, use_container_width=True, height=290)
        if not yearly_full.empty:
            st.line_chart(yearly_full[["year", "test_overall", "test_morph_mae", "test_poi_mae"]].set_index("year"))
    with right:
        st.markdown(f"#### {block_bundle['label']}")
        selected_model_block = st.selectbox(
            "选择仅邻接图模型",
            block_df["model_zh"].tolist(),
            key="task2_model_block",
        )
        yearly_block = block_year_df[block_year_df["model_zh"] == selected_model_block].copy()
        st.dataframe(yearly_block, use_container_width=True, height=290)
        if not yearly_block.empty:
            st.line_chart(yearly_block[["year", "test_overall", "test_morph_mae", "test_poi_mae"]].set_index("year"))
    st.markdown("</div>", unsafe_allow_html=True)


def render_model_assets(summary: dict) -> None:
    model_df = pd.DataFrame(summary.get("models", []))
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("模型资产")
    if model_df.empty:
        st.info("暂无模型资产信息。")
    else:
        st.markdown(
            f"本次展示统一接入了 {len(model_df)} 个 baseline 模型，并在相同数据口径下比较完整异构图与仅地块邻接图两套结果："
        )
        for row in model_df.itertuples(index=False):
            note = getattr(row, "note", "")
            st.markdown(f"- {row.name}：{note}")
        rename_map = {
            "key": "模型键",
            "name": "模型名称",
            "family": "模型家族",
            "note": "基线说明",
            "source": "来源",
        }
        st.dataframe(model_df.rename(columns=rename_map), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    inject_theme()
    result_bundles = _load_all_result_bundles()
    full_summary = result_bundles["full"].get("summary", {})
    render_header(result_bundles)
    menu = render_sidebar(full_summary)

    if menu == "项目概览":
        render_overview(result_bundles)
    elif menu == "任务一：2024 时序预测":
        render_task1(result_bundles)
    elif menu == "任务二：相邻地块补全":
        render_task2(result_bundles)
    else:
        render_model_assets(full_summary)


if __name__ == "__main__":
    main()
