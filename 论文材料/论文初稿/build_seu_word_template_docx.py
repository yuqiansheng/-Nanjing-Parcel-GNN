from __future__ import annotations

import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent.parent
TEMPLATE_PATH = PROJECT_ROOT / "论文材料" / "论文模板" / "seu_word_template_2025.docx"
MD_PATH = ROOT / "毕业论文正文重写版_含插图占位.md"
OUT_PATH = ROOT / "南京地块毕业论文正文重写版_SEU官方Word模板.docx"


TITLE = "面向南京地块形态与功能预测的异构时序图神经网络研究"
SUBTITLE = "基于 MART-HGNN 的属性补全与预测方法"


FIGURE_MAP = {
    "图1-1": ("fig-1-1-framework.pdf", "研究总体框架图"),
    "图1-2": ("fig-1-2-tasks.pdf", "任务一与任务二示意图"),
    "图2-1": ("fig-2-1-data-sources.pdf", "原始数据组织图"),
    "图2-2": ("fig-2-2-feature-flow.pdf", "特征构建流程图"),
    "图2-3": ("fig-2-3-hetero-graph.pdf", "南京地块异构图结构示意图"),
    "图2-4": ("fig-2-4-task1.pdf", "任务一输入输出示意图"),
    "图2-5": ("fig-2-5-task2-mask.pdf", "任务二遮蔽补全示意图"),
    "图3-1": ("fig-3-1-baselines.pdf", "Baseline 分类图"),
    "图3-2": ("fig-3-2-marthgnn.pdf", "MART-HGNN 总体结构图"),
    "图3-3": ("fig-3-3-relation-fusion.pdf", "关系自适应融合示意图"),
    "图4-1": ("fig-4-1-experiment-flow.pdf", "实验流程图"),
    "图4-2": ("fig-4-2-task1-overall.pdf", "任务一 Overall 对比图"),
    "图4-3": ("fig-4-3-task2-overall.pdf", "任务二 Overall 对比图"),
    "图4-4": ("fig-4-4-graph-variant.pdf", "完整图与仅地块邻接图对比图"),
    "图4-5": ("fig-4-5-ablation.pdf", "组件消融结果图"),
    "图4-6": ("fig-4-6-relation-ablation.pdf", "关系消融结果图"),
    "图4-7": ("fig-4-7-mask-ratio.pdf", "遮蔽比例鲁棒性图"),
    "图4-8": ("fig-4-8-complexity.pdf", "参数量与性能关系图"),
    "图5-1": ("fig-5-1-system.pdf", "系统架构图"),
    "图5-2": ("fig-5-2-frontend-home.png", "前端首页截图"),
    "图5-3": ("fig-5-3-task1-page.png", "任务一模型对比截图"),
    "图5-4": ("fig-5-4-task2-page.png", "任务二模型对比截图"),
    "图5-5": ("fig-5-5-prediction-detail.png", "地块级预测明细截图"),
}


EN_ABSTRACT = [
    "Urban parcels are fundamental spatial units for land-use management, transport facility allocation, and public service evaluation. Morphological indicators describe development intensity and spatial form, while point-of-interest distributions describe surrounding urban functions such as commerce, residence, transport, healthcare, and education. Based on parcel, POI, metro, and road data in Nanjing from 2015 to 2024, this thesis constructs an urban heterogeneous graph containing parcel nodes, metro-station nodes, road nodes, and multiple relation types.",
    "Two tasks are designed for parcel morphology and function modelling. The first task predicts 2024 parcel attributes and POI functional distributions from historical observations between 2015 and 2023. The second task masks part of parcel attributes and uses neighbouring parcels, metro relations, and road relations to complete missing parcel attributes and POI distributions. The two tasks correspond to temporal prediction and spatial attribute completion in urban parcel analysis.",
    "This thesis builds a unified data processing, graph construction, model training, and evaluation pipeline. A simple neural network is retained as a non-graph baseline, and several recent graph neural network baselines related to spatial heterogeneous graphs, missing feature completion, heterogeneous temporal graphs, heterogeneous graph Transformers, and temporal hypergraphs are included. Furthermore, this thesis proposes MART-HGNN, a missing-aware adaptive relation-temporal hypergraph neural network. The model integrates explicit missingness awareness, adaptive relation fusion, high-order hypergraph modelling, temporal attention, and dual decoders for morphology and POI prediction.",
    "Experimental results show that the non-graph neural network achieves the best Overall score of 0.1572 on the 2024 prediction task. On the attribute completion task, MART-HGNN achieves the best Overall score of 0.2031 under the complete heterogeneous graph setting and outperforms HTHGN, SE-HTGNN, and NN. Ablation studies, relation analysis, multi-seed experiments, and mask-ratio robustness experiments further demonstrate the effectiveness and stability of the proposed model.",
]


REFERENCES = [
    "KIPF T N, WELLING M. Semi-supervised classification with graph convolutional networks[C]//International Conference on Learning Representations. 2017.",
    "HAMILTON W L, YING R, LESKOVEC J. Inductive representation learning on large graphs[C]//Advances in Neural Information Processing Systems. 2017.",
    "VELIČKOVIĆ P, CUCURULL G, CASANOVA A, et al. Graph attention networks[C]//International Conference on Learning Representations. 2018.",
    "SCHLICHTKRULL M, KIPF T N, BLOEM P, et al. Modeling relational data with graph convolutional networks[C]//European Semantic Web Conference. 2018.",
    "Space-aware socioeconomic indicator inference with heterogeneous graphs[EB/OL]. arXiv preprint, 2024. https://arxiv.org/abs/2405.14135.",
    "Relation-aware diffusion for heterogeneous graphs with partially observed features[EB/OL]. OpenReview, 2025. https://openreview.net/forum?id=TPYwwqF0bv.",
    "Simple and efficient heterogeneous temporal graph neural network[EB/OL]. OpenReview, 2025. https://openreview.net/forum?id=FOkbHmaW0I.",
    "HHGT: Hierarchical heterogeneous graph transformer for heterogeneous graph representation learning[EB/OL]. arXiv preprint, 2024. https://arxiv.org/abs/2407.13158.",
    "Heterogeneous temporal hypergraph neural network[C]//Proceedings of the Thirty-Fourth International Joint Conference on Artificial Intelligence. 2025.",
]


def parse_blocks(text: str):
    lines = text.splitlines()
    blocks = []
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("|"):
            table = []
            while i < len(lines) and lines[i].startswith("|"):
                table.append(lines[i].strip())
                i += 1
            blocks.append(("table", table))
            continue
        if line.startswith("# "):
            blocks.append(("title", line[2:].strip()))
        elif line.startswith("## "):
            blocks.append(("h1", line[3:].strip()))
        elif line.startswith("### "):
            blocks.append(("h2", line[4:].strip()))
        elif line.startswith(">"):
            blocks.append(("note", line.lstrip("> ").strip()))
        elif line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(lines[i][2:].strip())
                i += 1
            blocks.append(("ul", items))
            continue
        elif re.match(r"^\d+\.\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i]):
                items.append(re.sub(r"^\d+\.\s+", "", lines[i]).strip())
                i += 1
            blocks.append(("ol", items))
            continue
        else:
            blocks.append(("p", line.strip()))
        i += 1
    return blocks


def table_rows(table_lines):
    rows = []
    for line in table_lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
            continue
        rows.append(cells)
    return rows


def set_run_font(run, east_asia="宋体", latin="Times New Roman", size=10.5, bold=None, color=None):
    run.font.name = latin
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def set_para_text(para, text, east_asia="宋体", latin="Times New Roman", size=10.5, bold=None):
    para.text = ""
    run = para.add_run(text)
    set_run_font(run, east_asia=east_asia, latin=latin, size=size, bold=bold)
    return run


def set_cell_text(cell, text, size=10.5, bold=False, align=WD_ALIGN_PARAGRAPH.LEFT):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def unique_cells(table):
    seen = set()
    for row in table.rows:
        for cell in row.cells:
            ident = id(cell._tc)
            if ident not in seen:
                seen.add(ident)
                yield cell


def body_child_text(child) -> str:
    texts = []
    for node in child.iter():
        if node.tag.endswith("}t") and node.text:
            texts.append(node.text)
    return "".join(texts)


def remove_from_abstract_onward(doc: Document) -> None:
    body = doc.element.body
    children = list(body.iterchildren())
    start = None
    for i, child in enumerate(children):
        text = re.sub(r"\s+", "", body_child_text(child))
        if text == "摘要":
            start = i
            break
    if start is None:
        raise RuntimeError("Could not locate abstract heading in the Word template")
    for child in children[start:]:
        if child.tag.endswith("}sectPr"):
            continue
        body.remove(child)


def add_field(paragraph, field_code: str) -> None:
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = field_code
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "separate")
    fld_char3 = OxmlElement("w:fldChar")
    fld_char3.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)
    run._r.append(fld_char3)


def set_cell_border(cell, top=None, bottom=None, left=None, right=None):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge_name, edge_data in {"top": top, "bottom": bottom, "left": left, "right": right}.items():
        edge = borders.find(qn(f"w:{edge_name}"))
        if edge is None:
            edge = OxmlElement(f"w:{edge_name}")
            borders.append(edge)
        if edge_data is None:
            edge.set(qn("w:val"), "nil")
        else:
            edge.set(qn("w:val"), "single")
            edge.set(qn("w:sz"), str(edge_data.get("sz", 8)))
            edge.set(qn("w:space"), "0")
            edge.set(qn("w:color"), edge_data.get("color", "000000"))


def apply_three_line_table(table):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row in table.rows:
        for cell in row.cells:
            set_cell_border(cell)
    if not table.rows:
        return
    line = {"sz": 8, "color": "000000"}
    for cell in table.rows[0].cells:
        set_cell_border(cell, top=line, bottom=line)
    for cell in table.rows[-1].cells:
        set_cell_border(cell, bottom=line)


def style_document(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.first_line_indent = Cm(0.74)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(0)

    for style_name in ["Heading 1", "Heading 2"]:
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.font.bold = True
        style.paragraph_format.line_spacing = 1.5
        style.paragraph_format.space_before = Pt(0)
        style.paragraph_format.space_after = Pt(0)


def fill_front_matter(doc: Document) -> None:
    if len(doc.tables) < 3:
        raise RuntimeError("Unexpected official Word template structure")
    title_table = doc.tables[0]
    set_cell_text(title_table.cell(0, 0), TITLE, size=22, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(title_table.cell(1, 0), SUBTITLE, size=16, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER)

    meta_values = ["待填写", "刘子涵", "待填写学院", "待填写专业", "待填写", "2026.03—2026.05"]
    meta_table = doc.tables[1]
    for idx, value in enumerate(meta_values):
        set_cell_text(meta_table.cell(idx, 1), value, size=12, align=WD_ALIGN_PARAGRAPH.LEFT)

    ai_table = doc.tables[2]
    set_cell_text(ai_table.cell(0, 1), TITLE + "：" + SUBTITLE, size=9)
    set_cell_text(ai_table.cell(1, 1), "待填写", size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(ai_table.cell(1, 3), "刘子涵", size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(ai_table.cell(2, 1), "☑是                  □否", size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(ai_table.cell(4, 0), "ChatGPT / Codex", size=8)
    set_cell_text(ai_table.cell(4, 1), "☑文本生成及内容修改\n☑数据、图表分析、代码调试\n□其他", size=8)
    set_cell_text(
        ai_table.cell(4, 2),
        "辅助进行代码调试、实验结果整理、论文初稿组织和语言润色；模型设计、实验结论和最终表述均由本人核验与修改。",
        size=8,
    )
    set_cell_text(
        ai_table.cell(4, 4),
        "论文初稿相关章节、实验表格和插图说明（页码待定稿后更新）",
        size=8,
    )
    for r in range(5, len(ai_table.rows)):
        for cell in unique_cells(type("T", (), {"rows": [ai_table.rows[r]]})()):
            set_cell_text(cell, "", size=8)


def add_heading(doc: Document, text: str, level: int):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    set_run_font(run, east_asia="黑体", size=16 if level == 1 else 14, bold=True)
    return p


def add_body_paragraph(doc: Document, text: str):
    p = doc.add_paragraph(style="Normal")
    p.paragraph_format.first_line_indent = Cm(0.74)
    p.paragraph_format.line_spacing = 1.5
    run = p.add_run(text)
    set_run_font(run, size=10.5)
    return p


def add_center_paragraph(doc: Document, text: str, size=10.5, bold=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold)
    return p


def add_figure_placeholder(doc: Document, text: str):
    normalized = re.sub(r"\s+", "", text)
    fig_id = next((key for key in FIGURE_MAP if key in normalized), None)
    filename, caption = FIGURE_MAP.get(fig_id, ("placeholder.pdf", "插图占位"))
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    set_cell_text(
        cell,
        f"[插图占位] {caption}\n建议文件：imgs/{filename}\n{text.strip('【】')}",
        size=9,
        align=WD_ALIGN_PARAGRAPH.CENTER,
    )
    for paragraph in cell.paragraphs:
        paragraph.paragraph_format.line_spacing = 1.2
    add_center_paragraph(doc, f"{fig_id or '图'} {caption}", size=9)


def infer_table_caption(rows, chapter_no: int, table_no: int) -> str:
    text = " ".join(" ".join(row) for row in rows[:2])
    if "Overall" in text and "模型" in text:
        name = "模型性能对比结果"
    elif "组件" in text or "消融" in text:
        name = "消融实验结果"
    elif "seed" in text.lower():
        name = "多 seed 稳定性结果"
    elif "遮蔽" in text:
        name = "遮蔽比例鲁棒性结果"
    elif "参数" in text or "复杂度" in text:
        name = "模型复杂度分析结果"
    else:
        name = "实验结果表"
    return f"表{chapter_no}.{table_no} {name}"


def add_markdown_table(doc: Document, table_lines, chapter_no: int, table_no: int):
    rows = table_rows(table_lines)
    if not rows:
        return
    caption = doc.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = caption.add_run(infer_table_caption(rows, chapter_no, table_no))
    set_run_font(run, size=9)
    cols = max(len(row) for row in rows)
    table = doc.add_table(rows=len(rows), cols=cols)
    table.autofit = True
    for r_idx, row in enumerate(rows):
        padded = row + [""] * (cols - len(row))
        for c_idx, value in enumerate(padded):
            cell = table.cell(r_idx, c_idx)
            set_cell_text(cell, value, size=9, bold=(r_idx == 0), align=WD_ALIGN_PARAGRAPH.CENTER if len(value) < 20 else WD_ALIGN_PARAGRAPH.LEFT)
    apply_three_line_table(table)
    doc.add_paragraph()


def normalize_h2(text: str) -> str:
    return text


def fix_cover_year(docx_path: Path) -> None:
    tmp_path = docx_path.with_suffix(".tmp.docx")
    with ZipFile(docx_path, "r") as zin, ZipFile(tmp_path, "w", ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/document.xml":
                text = data.decode("utf-8", errors="ignore")
                text = text.replace("2025", "2026", 1)
                data = text.encode("utf-8")
            zout.writestr(item, data)
    tmp_path.replace(docx_path)


def build_docx(blocks):
    doc = Document(TEMPLATE_PATH)
    style_document(doc)
    fill_front_matter(doc)
    remove_from_abstract_onward(doc)

    abstract = []
    keywords = "城市地块；异构图神经网络；时序建模；属性补全；兴趣点"
    current_mode = None
    chapter_no = 0
    table_no = 0
    appendix_blocks = []

    # Abstracts
    for kind, value in blocks:
        if kind == "h1" and value == "摘要":
            current_mode = "abstract"
            continue
        if kind == "h1" and current_mode == "abstract":
            break
        if current_mode == "abstract":
            if kind == "p" and value.startswith("关键词"):
                keywords = value.replace("关键词：", "")
            elif kind == "p":
                abstract.append(value)

    add_heading(doc, "摘    要", 1)
    for para in abstract:
        add_body_paragraph(doc, para)
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run("关键词：")
    set_run_font(run, east_asia="黑体", size=10.5, bold=True)
    run = p.add_run(keywords)
    set_run_font(run, size=10.5)

    doc.add_page_break()
    add_heading(doc, "ABSTRACT", 1)
    for para in EN_ABSTRACT:
        add_body_paragraph(doc, para)
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run("KEY WORDS: ")
    set_run_font(run, latin="Times New Roman", size=10.5, bold=True)
    run = p.add_run("Urban parcel, Heterogeneous graph neural network, Temporal modelling, Attribute completion, Point of interest")
    set_run_font(run, latin="Times New Roman", size=10.5)

    doc.add_page_break()
    add_heading(doc, "目    录", 1)
    add_field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')
    doc.add_page_break()

    mode = None
    for kind, value in blocks:
        if kind in {"title", "note"}:
            continue
        if kind == "h1":
            if value == "摘要":
                mode = "skip"
                continue
            if value == "插图占位汇总":
                mode = "appendix"
                continue
            mode = "chapter"
            chapter_no += 1
            table_no = 0
            if chapter_no > 1:
                doc.add_page_break()
            add_heading(doc, value, 1)
        elif mode == "chapter":
            if kind == "h2":
                add_heading(doc, normalize_h2(value), 2)
            elif kind == "p":
                if value.startswith("【图"):
                    add_figure_placeholder(doc, value)
                elif not value.startswith("关键词"):
                    add_body_paragraph(doc, value)
            elif kind == "ul":
                for item in value:
                    add_body_paragraph(doc, "• " + item)
            elif kind == "ol":
                for idx, item in enumerate(value, start=1):
                    add_body_paragraph(doc, f"{idx}. {item}")
            elif kind == "table":
                table_no += 1
                add_markdown_table(doc, value, chapter_no, table_no)
        elif mode == "appendix":
            appendix_blocks.append((kind, value))

    doc.add_page_break()
    add_heading(doc, "参考文献", 1)
    for idx, ref in enumerate(REFERENCES, start=1):
        p = doc.add_paragraph(style="List Paragraph")
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.left_indent = Cm(0.7)
        p.paragraph_format.line_spacing = 1.5
        run = p.add_run(f"[{idx}] {ref}")
        set_run_font(run, size=9)

    if appendix_blocks:
        doc.add_page_break()
        add_heading(doc, "附录A 插图占位汇总", 1)
        table_no = 0
        for kind, value in appendix_blocks:
            if kind == "h2":
                add_heading(doc, normalize_h2(value), 2)
            elif kind == "p":
                add_body_paragraph(doc, value)
            elif kind == "table":
                table_no += 1
                add_markdown_table(doc, value, max(chapter_no, 1), table_no)

    doc.add_page_break()
    add_heading(doc, "致    谢", 1)
    add_body_paragraph(
        doc,
        "本文仍为毕业论文初稿版本，后续将根据导师和学长意见继续完善实验结果、插图和文字表述。在项目完成过程中，感谢导师和学长对研究方向、baseline 选择、实验设计和论文结构提出的建议。",
    )

    doc.save(OUT_PATH)
    fix_cover_year(OUT_PATH)


def main() -> None:
    blocks = parse_blocks(MD_PATH.read_text(encoding="utf-8"))
    build_docx(blocks)
    print(f"DOCX={OUT_PATH}")


if __name__ == "__main__":
    main()
