from __future__ import annotations

import html
import math
import shutil
from pathlib import Path
from xml.sax.saxutils import escape

from pdf2image import convert_from_path
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "images"
DRAWIO_DIR = IMAGE_DIR / "drawio"
SEU_IMG_DIR = ROOT / "SEU-Overleaf-南京地块论文" / "imgs"

W, H = 180 * mm, 105 * mm
BLUE = colors.HexColor("#2F5F8F")
LIGHT_BLUE = colors.HexColor("#EAF2FA")
GREEN = colors.HexColor("#2F7D62")
LIGHT_GREEN = colors.HexColor("#EAF6F1")
ORANGE = colors.HexColor("#B56B2A")
LIGHT_ORANGE = colors.HexColor("#FFF1E5")
RED = colors.HexColor("#A6423A")
LIGHT_RED = colors.HexColor("#FBEAEA")
GRAY = colors.HexColor("#555555")
LIGHT_GRAY = colors.HexColor("#F4F6F8")
DARK = colors.HexColor("#1F2933")


def setup_fonts() -> tuple[str, str]:
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    bold = "STSong-Light"
    regular = "STSong-Light"
    simhei = Path("C:/Windows/Fonts/simhei.ttf")
    if simhei.exists():
        pdfmetrics.registerFont(TTFont("SimHei", str(simhei)))
        bold = "SimHei"
    return regular, bold


FONT, FONT_BOLD = setup_fonts()


def ensure_dirs() -> None:
    IMAGE_DIR.mkdir(exist_ok=True)
    DRAWIO_DIR.mkdir(exist_ok=True)
    if SEU_IMG_DIR.exists():
        SEU_IMG_DIR.mkdir(parents=True, exist_ok=True)


def wrap_text(text: str, max_width: float, font: str, size: float) -> list[str]:
    lines: list[str] = []
    for part in text.split("\n"):
        buf = ""
        for ch in part:
            if pdfmetrics.stringWidth(buf + ch, font, size) <= max_width:
                buf += ch
            else:
                if buf:
                    lines.append(buf)
                buf = ch
        if buf:
            lines.append(buf)
    return lines or [""]


def nxy(x: float, y: float) -> tuple[float, float]:
    return x / 100 * W, H - y / 100 * H


def rect_from_top(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
    px, py_top = nxy(x, y)
    return px, py_top - h / 100 * H, w / 100 * W, h / 100 * H


def draw_text_center(c: canvas.Canvas, text: str, x: float, y: float, w: float, h: float, size=8.5, font=None, color=DARK):
    font = font or FONT
    c.setFillColor(color)
    c.setFont(font, size)
    lines = wrap_text(text, w - 4 * mm, font, size)
    total_h = len(lines) * size * 1.25
    yy = y + h / 2 + total_h / 2 - size
    for line in lines:
        c.drawCentredString(x + w / 2, yy, line)
        yy -= size * 1.25


def draw_box(c: canvas.Canvas, x: float, y: float, w: float, h: float, text: str, fill, stroke=BLUE, size=8.5, bold=False):
    px, py, pw, ph = rect_from_top(x, y, w, h)
    c.setStrokeColor(stroke)
    c.setFillColor(fill)
    c.setLineWidth(1.1)
    c.roundRect(px, py, pw, ph, 5, stroke=1, fill=1)
    draw_text_center(c, text, px, py, pw, ph, size=size, font=FONT_BOLD if bold else FONT)
    return px, py, pw, ph


def draw_circle_node(c: canvas.Canvas, x: float, y: float, r: float, text: str, fill, stroke=BLUE, size=8):
    cx, cy = nxy(x, y)
    rr = r / 100 * W
    c.setFillColor(fill)
    c.setStrokeColor(stroke)
    c.setLineWidth(1.1)
    c.circle(cx, cy, rr, stroke=1, fill=1)
    draw_text_center(c, text, cx - rr, cy - rr, rr * 2, rr * 2, size=size, font=FONT_BOLD)
    return cx, cy, rr


def arrow(c: canvas.Canvas, x1: float, y1: float, x2: float, y2: float, color=GRAY, width=1.15, label: str | None = None):
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(width)
    c.line(x1, y1, x2, y2)
    ang = math.atan2(y2 - y1, x2 - x1)
    ah = 5.5
    p1 = (x2 - ah * math.cos(ang - 0.45), y2 - ah * math.sin(ang - 0.45))
    p2 = (x2 - ah * math.cos(ang + 0.45), y2 - ah * math.sin(ang + 0.45))
    c.line(x2, y2, *p1)
    c.line(x2, y2, *p2)
    if label:
        c.setFillColor(color)
        c.setFont(FONT, 7)
        c.drawCentredString((x1 + x2) / 2, (y1 + y2) / 2 + 4, label)


def edge_points(boxes: dict[str, tuple[float, float, float, float]], a: str, b: str):
    ax, ay, aw, ah = boxes[a]
    bx, by, bw, bh = boxes[b]
    ac = (ax + aw / 2, ay + ah / 2)
    bc = (bx + bw / 2, by + bh / 2)
    dx, dy = bc[0] - ac[0], bc[1] - ac[1]
    if abs(dx) > abs(dy):
        start = (ax + (aw if dx > 0 else 0), ac[1])
        end = (bx + (0 if dx > 0 else bw), bc[1])
    else:
        start = (ac[0], ay + (ah if dy > 0 else 0))
        end = (bc[0], by + (0 if dy > 0 else bh))
    return start, end


def draw_title(c: canvas.Canvas, title: str, subtitle: str | None = None):
    c.setFont(FONT_BOLD, 12)
    c.setFillColor(DARK)
    c.drawString(10 * mm, H - 9 * mm, title)
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.line(10 * mm, H - 12 * mm, W - 10 * mm, H - 12 * mm)
    if subtitle:
        c.setFont(FONT, 7.5)
        c.setFillColor(GRAY)
        c.drawRightString(W - 10 * mm, H - 8.8 * mm, subtitle)


def save_pdf(name: str, draw_func):
    ensure_dirs()
    path = IMAGE_DIR / f"{name}.pdf"
    c = canvas.Canvas(str(path), pagesize=(W, H))
    draw_func(c)
    c.showPage()
    c.save()
    try:
        png = IMAGE_DIR / f"{name}.png"
        page = convert_from_path(str(path), dpi=220, first_page=1, last_page=1)[0]
        page.save(png)
    except Exception:
        pass
    return path


def make_drawio(name: str, boxes: list[dict], edges: list[tuple[str, str, str | None]]):
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    for b in boxes:
        label = html.escape(b["label"]).replace("\n", "<br>")
        fill = b.get("fill", "#EAF2FA")
        stroke = b.get("stroke", "#2F5F8F")
        style = f"rounded=1;whiteSpace=wrap;html=1;arcSize=12;fillColor={fill};strokeColor={stroke};fontFamily=Microsoft YaHei;fontSize=13;"
        if b.get("ellipse"):
            style = f"ellipse;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};fontFamily=Microsoft YaHei;fontSize=13;"
        cells.append(
            f'<mxCell id="{b["id"]}" value="{label}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{b["x"]}" y="{b["y"]}" width="{b["w"]}" height="{b["h"]}" as="geometry"/>'
            "</mxCell>"
        )
    for idx, (src, dst, label) in enumerate(edges, start=100):
        value = html.escape(label or "")
        cells.append(
            f'<mxCell id="e{idx}" value="{value}" style="endArrow=block;html=1;rounded=0;strokeColor=#4B5563;fontFamily=Microsoft YaHei;fontSize=11;" edge="1" parent="1" source="{src}" target="{dst}">'
            '<mxGeometry relative="1" as="geometry"/></mxCell>'
        )
    graph = (
        '<mxfile host="app.diagrams.net" type="device" version="24.7.17">'
        f'<diagram id="{name}" name="{escape(name)}">'
        '<mxGraphModel dx="1200" dy="800" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1100" pageHeight="680" math="0" shadow="0">'
        "<root>" + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>"
    )
    (DRAWIO_DIR / f"{name}.drawio").write_text(graph, encoding="utf-8")


def diagram(name: str, title: str, boxes: list[dict], edges: list[tuple[str, str, str | None]], subtitle: str | None = None):
    def draw(c):
        draw_title(c, title, subtitle)
        drawn = {}
        for b in boxes:
            drawn[b["id"]] = draw_box(
                c, b["x"], b["y"], b["w"], b["h"], b["label"],
                b.get("fill", LIGHT_BLUE), b.get("stroke", BLUE),
                size=b.get("size", 8.2), bold=b.get("bold", False)
            )
        for src, dst, label in edges:
            s, e = edge_points(drawn, src, dst)
            arrow(c, *s, *e, label=label)
    save_pdf(name, draw)
    make_drawio(name, boxes, edges)


def chart_drawio(name: str, title: str, labels: list[str], values: list[float]):
    boxes = [{"id": "title", "label": title, "x": 60, "y": 30, "w": 980, "h": 45, "fill": "#F4F6F8", "stroke": "#64748B"}]
    max_v = max(values)
    for i, (lab, val) in enumerate(zip(labels, values)):
        h = max(20, val / max_v * 420)
        boxes.append({"id": f"bar{i}", "label": f"{lab}\n{val:.4f}", "x": 90 + i * 135, "y": 560 - h, "w": 80, "h": h, "fill": "#EAF2FA", "stroke": "#2F5F8F"})
    make_drawio(name, boxes, [])


def bar_chart(name: str, title: str, labels: list[str], values: list[float], highlight: int = 0, lower_better=True):
    def draw(c):
        draw_title(c, title, "指标越小越好" if lower_better else None)
        x0, y0 = 22 * mm, 18 * mm
        cw, ch = W - 34 * mm, H - 38 * mm
        max_v = max(values) * 1.18
        c.setStrokeColor(colors.HexColor("#CBD5E1"))
        c.line(x0, y0, x0, y0 + ch)
        c.line(x0, y0, x0 + cw, y0)
        for tick in range(5):
            v = max_v * tick / 4
            yy = y0 + ch * tick / 4
            c.setStrokeColor(colors.HexColor("#E5E7EB"))
            c.line(x0, yy, x0 + cw, yy)
            c.setFillColor(GRAY)
            c.setFont(FONT, 7)
            c.drawRightString(x0 - 2 * mm, yy - 2, f"{v:.2f}")
        gap = cw / len(values)
        bw = gap * 0.55
        for i, (lab, val) in enumerate(zip(labels, values)):
            x = x0 + gap * i + (gap - bw) / 2
            h = ch * val / max_v
            fill = RED if i == highlight else BLUE
            c.setFillColor(fill)
            c.setStrokeColor(fill)
            c.rect(x, y0, bw, h, stroke=0, fill=1)
            c.setFillColor(DARK)
            c.setFont(FONT, 7)
            c.drawCentredString(x + bw / 2, y0 + h + 4, f"{val:.4f}")
            c.saveState()
            c.translate(x + bw / 2, y0 - 4)
            c.rotate(28)
            c.drawRightString(0, 0, lab)
            c.restoreState()
    save_pdf(name, draw)
    chart_drawio(name, title, labels, values)


def grouped_bar(name: str):
    labels = ["任务一", "任务二"]
    full = [0.1572, 0.2031]
    parcel = [0.1572, 0.2034]
    def draw(c):
        draw_title(c, "完整图与仅地块邻接图对比", "展示最佳 Overall，数值越小越好")
        x0, y0 = 28 * mm, 20 * mm
        cw, ch = W - 58 * mm, H - 42 * mm
        max_v = 0.24
        c.setStrokeColor(colors.HexColor("#CBD5E1"))
        c.line(x0, y0, x0, y0 + ch)
        c.line(x0, y0, x0 + cw, y0)
        for i, lab in enumerate(labels):
            center = x0 + cw * (i + 0.5) / 2
            for j, val in enumerate([full[i], parcel[i]]):
                bw = 14 * mm
                x = center + (j - 0.5) * 18 * mm - bw / 2
                h = ch * val / max_v
                col = BLUE if j == 0 else ORANGE
                c.setFillColor(col)
                c.rect(x, y0, bw, h, stroke=0, fill=1)
                c.setFillColor(DARK)
                c.setFont(FONT, 8)
                c.drawCentredString(x + bw / 2, y0 + h + 4, f"{val:.4f}")
            c.setFont(FONT_BOLD, 9)
            c.drawCentredString(center, y0 - 12, lab)
        c.setFont(FONT, 8)
        c.setFillColor(BLUE); c.rect(W - 55 * mm, H - 23 * mm, 5 * mm, 3 * mm, fill=1, stroke=0)
        c.setFillColor(DARK); c.drawString(W - 48 * mm, H - 23 * mm, "完整异构图")
        c.setFillColor(ORANGE); c.rect(W - 55 * mm, H - 30 * mm, 5 * mm, 3 * mm, fill=1, stroke=0)
        c.setFillColor(DARK); c.drawString(W - 48 * mm, H - 30 * mm, "仅地块邻接图")
    save_pdf(name, draw)
    chart_drawio(name, "完整图与仅地块邻接图对比", labels * 2, full + parcel)


def line_chart_mask():
    ratios = [10, 20, 30, 40, 50]
    series = {
        "NN": [0.5320, 0.5330, 0.5501, 0.5736, 0.5788],
        "HTHGN": [0.3648, 0.3771, 0.3878, 0.4224, 0.4351],
        "MART-HGNN": [0.2744, 0.2763, 0.2872, 0.3162, 0.3273],
    }
    cols = {"NN": GRAY, "HTHGN": ORANGE, "MART-HGNN": BLUE}
    def draw(c):
        draw_title(c, "遮蔽比例鲁棒性实验", "横轴为遮蔽比例，纵轴为 Overall")
        x0, y0 = 25 * mm, 20 * mm
        cw, ch = W - 50 * mm, H - 42 * mm
        min_v, max_v = 0.24, 0.62
        c.setStrokeColor(colors.HexColor("#CBD5E1"))
        c.line(x0, y0, x0, y0 + ch); c.line(x0, y0, x0 + cw, y0)
        for tick in range(5):
            v = min_v + (max_v - min_v) * tick / 4
            yy = y0 + ch * tick / 4
            c.setStrokeColor(colors.HexColor("#E5E7EB"))
            c.line(x0, yy, x0 + cw, yy)
            c.setFillColor(GRAY); c.setFont(FONT, 7)
            c.drawRightString(x0 - 2 * mm, yy - 2, f"{v:.2f}")
        def px(r): return x0 + cw * (r - 10) / 40
        def py(v): return y0 + ch * (v - min_v) / (max_v - min_v)
        for name, vals in series.items():
            c.setStrokeColor(cols[name]); c.setFillColor(cols[name]); c.setLineWidth(1.8)
            points = [(px(r), py(v)) for r, v in zip(ratios, vals)]
            for a, b in zip(points[:-1], points[1:]):
                c.line(*a, *b)
            for x, y in points:
                c.circle(x, y, 2.4, fill=1, stroke=0)
            c.setFont(FONT, 8); c.drawString(points[-1][0] + 4, points[-1][1] - 2, name)
        c.setFillColor(DARK); c.setFont(FONT, 8)
        for r in ratios:
            c.drawCentredString(px(r), y0 - 10, f"{r}%")
    save_pdf("fig-4-7-mask-ratio", draw)
    make_drawio("fig-4-7-mask-ratio", [{"id": "t", "label": "遮蔽比例鲁棒性折线图\nNN / HTHGN / MART-HGNN", "x": 100, "y": 80, "w": 850, "h": 420, "fill": "#F4F6F8", "stroke": "#64748B"}], [])


def scatter_complexity():
    points = [
        ("NN", 0.0188, 0.5473),
        ("HetGFD", 0.0390, 0.5109),
        ("GeoHG", 0.1505, 0.4896),
        ("HTHGN", 0.1693, 0.3090),
        ("SE-HTGNN", 0.2153, 0.3165),
        ("HHGT", 0.3105, 0.5054),
        ("MART-HGNN", 1.0597, 0.2031),
    ]
    def draw(c):
        draw_title(c, "参数量与任务二 Overall 对比", "越靠右参数量越大，越靠下误差越小")
        x0, y0 = 25 * mm, 20 * mm
        cw, ch = W - 50 * mm, H - 42 * mm
        max_x, min_y, max_y = 1.15, 0.18, 0.58
        c.setStrokeColor(colors.HexColor("#CBD5E1"))
        c.line(x0, y0, x0, y0 + ch); c.line(x0, y0, x0 + cw, y0)
        c.setFillColor(GRAY); c.setFont(FONT, 8)
        c.drawCentredString(x0 + cw / 2, y0 - 15, "参数量（百万）")
        c.saveState(); c.translate(x0 - 16, y0 + ch / 2); c.rotate(90); c.drawCentredString(0, 0, "Overall"); c.restoreState()
        for name, x, y in points:
            px = x0 + cw * x / max_x
            py = y0 + ch * (y - min_y) / (max_y - min_y)
            col = RED if name == "MART-HGNN" else BLUE
            c.setFillColor(col); c.circle(px, py, 3.2 if name == "MART-HGNN" else 2.6, fill=1, stroke=0)
            c.setFillColor(DARK); c.setFont(FONT, 7.5); c.drawString(px + 4, py + 2, name)
    save_pdf("fig-4-8-complexity", draw)
    chart_drawio("fig-4-8-complexity", "参数量与任务二 Overall 散点图", [p[0] for p in points], [p[2] for p in points])


def copy_to_seu():
    if not SEU_IMG_DIR.exists():
        return
    for p in IMAGE_DIR.glob("fig-*.*"):
        if p.suffix.lower() in {".pdf", ".png"}:
            shutil.copy2(p, SEU_IMG_DIR / p.name)
    drawio_target = SEU_IMG_DIR / "drawio"
    drawio_target.mkdir(exist_ok=True)
    for p in DRAWIO_DIR.glob("*.drawio"):
        shutil.copy2(p, drawio_target / p.name)


def main():
    ensure_dirs()
    diagram(
        "fig-1-1-framework",
        "研究总体框架",
        [
            {"id": "d", "label": "多源城市数据\n地块 / POI / 地铁 / 道路", "x": 4, "y": 30, "w": 15, "h": 18, "fill": LIGHT_BLUE, "bold": True},
            {"id": "p", "label": "统一数据处理\n清洗、编码、归一化", "x": 22, "y": 30, "w": 15, "h": 18, "fill": LIGHT_GRAY},
            {"id": "g", "label": "异构图构建\n节点 + 多类型关系", "x": 40, "y": 30, "w": 15, "h": 18, "fill": LIGHT_GREEN},
            {"id": "t", "label": "双任务定义\n2024预测 / 属性补全", "x": 58, "y": 30, "w": 15, "h": 18, "fill": LIGHT_ORANGE},
            {"id": "m", "label": "模型比较\nBaseline + MART-HGNN", "x": 76, "y": 30, "w": 18, "h": 18, "fill": LIGHT_RED, "bold": True},
            {"id": "e", "label": "评估与展示\nMAE / KL / Overall / 前端", "x": 36, "y": 67, "w": 28, "h": 14, "fill": colors.white},
        ],
        [("d", "p", None), ("p", "g", None), ("g", "t", None), ("t", "m", None), ("m", "e", "输出结果"), ("e", "d", "反馈修正")],
    )
    diagram(
        "fig-1-2-tasks",
        "任务一与任务二对比",
        [
            {"id": "h", "label": "任务一：历史预测\n2015-2023 已知", "x": 7, "y": 26, "w": 25, "h": 18, "fill": LIGHT_BLUE, "bold": True},
            {"id": "pred", "label": "预测 2024\n形态指标 + POI分布", "x": 39, "y": 26, "w": 23, "h": 18, "fill": colors.white},
            {"id": "mask", "label": "任务二：属性补全\n随机遮蔽 30% 地块", "x": 7, "y": 62, "w": 25, "h": 18, "fill": LIGHT_ORANGE, "bold": True},
            {"id": "rel", "label": "利用邻接地块\n地铁关系 / 道路关系 / 时序信息", "x": 39, "y": 62, "w": 26, "h": 18, "fill": colors.white},
            {"id": "rec", "label": "恢复缺失属性\nMorph + POI", "x": 74, "y": 44, "w": 18, "h": 18, "fill": LIGHT_GREEN, "bold": True},
        ],
        [("h", "pred", "外推"), ("mask", "rel", "补全依据"), ("pred", "rec", "输出形式一致"), ("rel", "rec", "结构推断")],
    )
    diagram(
        "fig-2-1-data-sources",
        "原始数据组织图",
        [
            {"id": "parcel", "label": "地块属性表\n3065条（2024）\n用地性、面积、容积率等", "x": 4, "y": 20, "w": 21, "h": 18, "fill": LIGHT_BLUE},
            {"id": "poi", "label": "POI关联表\n57227条（2024）\n类别、坐标、地块ID", "x": 4, "y": 45, "w": 21, "h": 18, "fill": LIGHT_BLUE},
            {"id": "adj", "label": "地块邻接表\n7210条（2024）\nFrom-To", "x": 4, "y": 70, "w": 21, "h": 15, "fill": LIGHT_BLUE},
            {"id": "metro", "label": "地铁-地块关系\n2146条（2024）\n500m关联", "x": 36, "y": 25, "w": 22, "h": 18, "fill": LIGHT_GREEN},
            {"id": "road", "label": "道路-地块关系\n7244条（2024）\n道路ID-地块ID", "x": 36, "y": 58, "w": 22, "h": 18, "fill": LIGHT_ORANGE},
            {"id": "unify", "label": "统一数据处理模块\nID对齐 / 字段选择 / 特征构建 / 图快照", "x": 70, "y": 38, "w": 24, "h": 25, "fill": colors.white, "bold": True},
        ],
        [("parcel", "unify", None), ("poi", "unify", None), ("adj", "unify", None), ("metro", "unify", None), ("road", "unify", None)],
    )
    diagram(
        "fig-2-2-feature-flow",
        "特征构建流程图",
        [
            {"id": "raw", "label": "原始字段\n中文类别 / 数值指标 / 几何坐标 / POI类别", "x": 5, "y": 34, "w": 22, "h": 20, "fill": LIGHT_GRAY},
            {"id": "num", "label": "数值特征\n面积、容积率、建筑高度\n归一化", "x": 35, "y": 18, "w": 20, "h": 16, "fill": LIGHT_BLUE},
            {"id": "cat", "label": "类别特征\n用地性质、临路类型\n编码", "x": 35, "y": 42, "w": 20, "h": 16, "fill": LIGHT_GREEN},
            {"id": "poi", "label": "POI功能比例\n按一级类别聚合\n比例化", "x": 35, "y": 66, "w": 20, "h": 16, "fill": LIGHT_ORANGE},
            {"id": "geo", "label": "交通设施几何\n长度、中心点、经纬度范围", "x": 61, "y": 42, "w": 20, "h": 16, "fill": LIGHT_RED},
            {"id": "mat", "label": "节点特征矩阵\n地块 / 地铁 / 道路", "x": 84, "y": 42, "w": 12, "h": 16, "fill": colors.white, "bold": True},
        ],
        [("raw", "num", None), ("raw", "cat", None), ("raw", "poi", None), ("raw", "geo", None), ("num", "mat", None), ("cat", "mat", None), ("poi", "mat", None), ("geo", "mat", None)],
    )
    diagram(
        "fig-2-3-hetero-graph",
        "南京地块异构图结构示意",
        [
            {"id": "p1", "label": "地块A", "x": 20, "y": 25, "w": 14, "h": 12, "fill": LIGHT_BLUE, "bold": True},
            {"id": "p2", "label": "地块B", "x": 48, "y": 25, "w": 14, "h": 12, "fill": LIGHT_BLUE, "bold": True},
            {"id": "p3", "label": "地块C", "x": 34, "y": 58, "w": 14, "h": 12, "fill": LIGHT_BLUE, "bold": True},
            {"id": "m", "label": "地铁站点", "x": 14, "y": 62, "w": 14, "h": 12, "fill": LIGHT_GREEN},
            {"id": "r", "label": "道路节点", "x": 66, "y": 54, "w": 14, "h": 12, "fill": LIGHT_ORANGE},
            {"id": "legend", "label": "边类型：\n地块-地块邻接\n地铁-地块关联\n道路-地块关联", "x": 76, "y": 20, "w": 18, "h": 20, "fill": colors.white},
        ],
        [("p1", "p2", "邻接"), ("p1", "p3", "邻接"), ("m", "p1", "500m"), ("m", "p3", None), ("r", "p2", "道路"), ("r", "p3", None)],
    )
    diagram(
        "fig-2-4-task1",
        "任务一：2024 年预测",
        [
            {"id": "hist", "label": "历史地块序列\nX2015, X2016, ..., X2023", "x": 8, "y": 38, "w": 24, "h": 18, "fill": LIGHT_BLUE},
            {"id": "graph", "label": "2024空间关系图\n邻接 / 地铁 / 道路", "x": 38, "y": 38, "w": 22, "h": 18, "fill": LIGHT_GREEN},
            {"id": "model", "label": "时序图模型\n或非图 baseline", "x": 66, "y": 38, "w": 18, "h": 18, "fill": LIGHT_ORANGE, "bold": True},
            {"id": "out", "label": "输出 Y2024\nMorph 指标 + POI分布", "x": 66, "y": 68, "w": 24, "h": 14, "fill": colors.white},
        ],
        [("hist", "model", None), ("graph", "model", None), ("model", "out", "预测")],
    )
    diagram(
        "fig-2-5-task2-mask",
        "任务二：遮蔽属性补全",
        [
            {"id": "mask", "label": "被遮蔽地块\n输入特征置零\nmissing mask=1", "x": 8, "y": 42, "w": 20, "h": 18, "fill": LIGHT_RED, "bold": True},
            {"id": "neighbors", "label": "可见邻域信息\n邻接地块 / 地铁 / 道路", "x": 34, "y": 22, "w": 22, "h": 18, "fill": LIGHT_BLUE},
            {"id": "time", "label": "历史年度快照\n2015-2024", "x": 34, "y": 64, "w": 22, "h": 14, "fill": LIGHT_GREEN},
            {"id": "model", "label": "MART-HGNN\n结构与时序联合推断", "x": 63, "y": 42, "w": 18, "h": 18, "fill": LIGHT_ORANGE, "bold": True},
            {"id": "rec", "label": "补全结果\n缺失 Morph + POI", "x": 85, "y": 42, "w": 12, "h": 18, "fill": colors.white},
        ],
        [("mask", "model", None), ("neighbors", "model", None), ("time", "model", None), ("model", "rec", "恢复")],
    )
    diagram(
        "fig-3-1-baselines",
        "Baseline 分层选择逻辑",
        [
            {"id": "nn", "label": "NN\n非图结构参照", "x": 6, "y": 35, "w": 16, "h": 16, "fill": LIGHT_GRAY},
            {"id": "sp", "label": "GeoHG\n空间异构图", "x": 28, "y": 22, "w": 16, "h": 16, "fill": LIGHT_BLUE},
            {"id": "miss", "label": "HetGFD\n缺失特征补全", "x": 28, "y": 56, "w": 16, "h": 16, "fill": LIGHT_BLUE},
            {"id": "temp", "label": "SE-HTGNN\n异构时序图", "x": 52, "y": 22, "w": 16, "h": 16, "fill": LIGHT_GREEN},
            {"id": "trans", "label": "HHGT\n异构图Transformer", "x": 52, "y": 56, "w": 16, "h": 16, "fill": LIGHT_GREEN},
            {"id": "hyper", "label": "HTHGN\n时序超图", "x": 76, "y": 39, "w": 16, "h": 16, "fill": LIGHT_ORANGE},
        ],
        [("nn", "sp", None), ("sp", "temp", None), ("miss", "trans", None), ("temp", "hyper", None), ("trans", "hyper", None)],
    )
    diagram(
        "fig-3-2-marthgnn",
        "MART-HGNN 总体结构",
        [
            {"id": "input", "label": "输入\n节点特征 + 图关系 + 年度序列", "x": 4, "y": 34, "w": 17, "h": 18, "fill": LIGHT_GRAY},
            {"id": "mask", "label": "显式缺失感知\nmissing embedding", "x": 25, "y": 20, "w": 17, "h": 15, "fill": LIGHT_RED},
            {"id": "rel", "label": "关系自适应融合\n邻接 / 地铁 / 道路", "x": 25, "y": 52, "w": 17, "h": 15, "fill": LIGHT_BLUE},
            {"id": "hyper", "label": "高阶超图分支\n局部 + 高阶上下文", "x": 48, "y": 36, "w": 18, "h": 18, "fill": LIGHT_GREEN},
            {"id": "temp", "label": "GRU + 时序注意力\n年度变化建模", "x": 70, "y": 36, "w": 18, "h": 18, "fill": LIGHT_ORANGE},
            {"id": "heads", "label": "双解码头\nMorph Head / POI Head", "x": 89, "y": 36, "w": 9, "h": 18, "fill": colors.white, "bold": True},
        ],
        [("input", "mask", None), ("input", "rel", None), ("mask", "hyper", None), ("rel", "hyper", None), ("hyper", "temp", None), ("temp", "heads", None)],
    )
    diagram(
        "fig-3-3-relation-fusion",
        "关系自适应融合机制",
        [
            {"id": "node", "label": "目标地块表示", "x": 7, "y": 42, "w": 15, "h": 15, "fill": LIGHT_GRAY},
            {"id": "r1", "label": "地块邻接聚合\nh_parcel", "x": 32, "y": 20, "w": 18, "h": 14, "fill": LIGHT_BLUE},
            {"id": "r2", "label": "地铁关系聚合\nh_metro", "x": 32, "y": 43, "w": 18, "h": 14, "fill": LIGHT_GREEN},
            {"id": "r3", "label": "道路关系聚合\nh_road", "x": 32, "y": 66, "w": 18, "h": 14, "fill": LIGHT_ORANGE},
            {"id": "alpha", "label": "自适应权重\nα_parcel / α_metro / α_road", "x": 58, "y": 42, "w": 20, "h": 15, "fill": LIGHT_RED},
            {"id": "fusion", "label": "融合表示\nh = Σ αr hr", "x": 84, "y": 42, "w": 12, "h": 15, "fill": colors.white, "bold": True},
        ],
        [("node", "r1", None), ("node", "r2", None), ("node", "r3", None), ("r1", "alpha", None), ("r2", "alpha", None), ("r3", "alpha", None), ("alpha", "fusion", None)],
    )
    diagram(
        "fig-4-1-experiment-flow",
        "实验流程图",
        [
            {"id": "split", "label": "数据划分\n训练 / 验证 / 测试", "x": 5, "y": 38, "w": 15, "h": 18, "fill": LIGHT_BLUE},
            {"id": "train", "label": "模型训练\n最多 epoch + early stopping", "x": 24, "y": 38, "w": 18, "h": 18, "fill": LIGHT_GREEN},
            {"id": "valid", "label": "验证集选择\n按 Overall 保存最佳模型", "x": 46, "y": 38, "w": 18, "h": 18, "fill": LIGHT_ORANGE},
            {"id": "test", "label": "测试集评估\nMAE / KL / Overall", "x": 68, "y": 38, "w": 16, "h": 18, "fill": LIGHT_RED},
            {"id": "out", "label": "结果输出\nCSV/JSON + 前端展示", "x": 87, "y": 38, "w": 10, "h": 18, "fill": colors.white, "bold": True},
        ],
        [("split", "train", None), ("train", "valid", None), ("valid", "test", None), ("test", "out", None)],
    )
    bar_chart("fig-4-2-task1-overall", "任务一 Overall 对比", ["NN", "MART-HGNN", "HTHGN", "HHGT", "GeoHG", "HetGFD", "SE-HTGNN"], [0.1572, 0.1706, 0.1990, 0.2016, 0.2108, 0.2138, 0.2167], 0)
    bar_chart("fig-4-3-task2-overall", "任务二 Overall 对比", ["MART-HGNN", "HTHGN", "SE-HTGNN", "GeoHG", "HHGT", "HetGFD", "NN"], [0.2031, 0.3090, 0.3165, 0.4896, 0.5054, 0.5109, 0.5473], 0)
    grouped_bar("fig-4-4-graph-variant")
    bar_chart("fig-4-5-ablation", "MART-HGNN 组件消融", ["MART-HGNN", "w/o mask", "w/o hyper", "shared decoder", "w/o temp attn"], [0.2045, 0.2065, 0.2065, 0.2224, 0.2552], 0)
    bar_chart("fig-4-6-relation-ablation", "关系消融实验", ["去道路\n保留地铁", "完整图", "仅地块\n邻接", "去地铁\n保留道路"], [0.2020, 0.2045, 0.2059, 0.2095], 0)
    line_chart_mask()
    scatter_complexity()
    diagram(
        "fig-5-1-system",
        "系统实现与可视化展示架构",
        [
            {"id": "raw", "label": "原始数据层\nCSV / Excel / Shapefile", "x": 6, "y": 28, "w": 18, "h": 18, "fill": LIGHT_GRAY},
            {"id": "process", "label": "数据处理层\n特征构建 / 图构建", "x": 30, "y": 28, "w": 18, "h": 18, "fill": LIGHT_BLUE},
            {"id": "train", "label": "训练评估层\n模型训练 / 指标计算", "x": 54, "y": 28, "w": 18, "h": 18, "fill": LIGHT_GREEN},
            {"id": "out", "label": "结果文件层\nmetrics / predictions", "x": 78, "y": 28, "w": 16, "h": 18, "fill": LIGHT_ORANGE},
            {"id": "ui", "label": "Streamlit 前端\n任务对比 / 消融 / 明细", "x": 35, "y": 65, "w": 30, "h": 16, "fill": colors.white, "bold": True},
        ],
        [("raw", "process", None), ("process", "train", None), ("train", "out", None), ("out", "ui", None)],
    )
    (IMAGE_DIR / "FRONTEND_SCREENSHOT_TODO.md").write_text(
        "# 需要手动截图的图片\n\n"
        "- `fig-5-2-frontend-home.png`：前端首页截图。\n"
        "- `fig-5-3-task1-page.png`：任务一模型对比页面截图。\n"
        "- `fig-5-4-task2-page.png`：任务二模型对比页面截图。\n"
        "- `fig-5-5-prediction-detail.png`：地块级预测明细页面截图。\n",
        encoding="utf-8",
    )
    copy_to_seu()
    print(f"images={IMAGE_DIR}")
    print(f"drawio={DRAWIO_DIR}")
    print(f"seu_imgs={SEU_IMG_DIR if SEU_IMG_DIR.exists() else 'not copied'}")


if __name__ == "__main__":
    main()
