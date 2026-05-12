from __future__ import annotations

import re
import shutil
import subprocess
import textwrap
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
MD_PATH = ROOT / "毕业论文正文重写版_含插图占位.md"
DOCX_PATH = ROOT / "南京地块毕业论文正文重写版.docx"
LATEX_DIR = ROOT / "Overleaf-LaTeX-南京地块论文"
PDF_COPY = ROOT / "南京地块毕业论文正文重写版_LaTeX.pdf"
ZIP_PATH = ROOT / "Overleaf-LaTeX-南京地块论文.zip"


FIGURE_MAP = {
    "图 1-1": ("fig-1-1-framework.pdf", "研究总体框架图"),
    "图 1-2": ("fig-1-2-tasks.pdf", "任务一与任务二示意图"),
    "图 2-1": ("fig-2-1-data-sources.pdf", "原始数据组织图"),
    "图 2-2": ("fig-2-2-feature-flow.pdf", "特征构建流程图"),
    "图 2-3": ("fig-2-3-hetero-graph.pdf", "南京地块异构图结构示意图"),
    "图 2-4": ("fig-2-4-task1.pdf", "任务一输入输出示意图"),
    "图 2-5": ("fig-2-5-task2-mask.pdf", "任务二遮蔽补全示意图"),
    "图 3-1": ("fig-3-1-baselines.pdf", "Baseline 分类图"),
    "图 3-2": ("fig-3-2-marthgnn.pdf", "MART-HGNN 总体结构图"),
    "图 3-3": ("fig-3-3-relation-fusion.pdf", "关系自适应融合示意图"),
    "图 4-1": ("fig-4-1-experiment-flow.pdf", "实验流程图"),
    "图 4-2": ("fig-4-2-task1-overall.pdf", "任务一 Overall 对比图"),
    "图 4-3": ("fig-4-3-task2-overall.pdf", "任务二 Overall 对比图"),
    "图 4-4": ("fig-4-4-graph-variant.pdf", "完整图与仅地块邻接图对比图"),
    "图 4-5": ("fig-4-5-ablation.pdf", "组件消融结果图"),
    "图 4-6": ("fig-4-6-relation-ablation.pdf", "关系消融结果图"),
    "图 4-7": ("fig-4-7-mask-ratio.pdf", "遮蔽比例鲁棒性图"),
    "图 4-8": ("fig-4-8-complexity.pdf", "参数量与性能关系图"),
    "图 5-1": ("fig-5-1-system.pdf", "系统架构图"),
    "图 5-2": ("fig-5-2-frontend-home.png", "前端首页截图"),
    "图 5-3": ("fig-5-3-task1-page.png", "任务一模型对比截图"),
    "图 5-4": ("fig-5-4-task2-page.png", "任务二模型对比截图"),
    "图 5-5": ("fig-5-5-prediction-detail.png", "地块级预测明细截图"),
}


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(text)
    run.bold = bold
    for r in p.runs:
        r.font.name = "宋体"
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        r.font.size = Pt(10)


def set_doc_font(doc: Document) -> None:
    styles = doc.styles
    for style_name in ["Normal", "Body Text"]:
        if style_name in styles:
            style = styles[style_name]
            style.font.name = "Times New Roman"
            style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
            style.font.size = Pt(10.5)
    for i in range(1, 4):
        style = styles[f"Heading {i}"]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        style.font.color.rgb = RGBColor(31, 78, 121)
        style.font.bold = True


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


def add_manual_toc(doc: Document, blocks) -> None:
    """Word fields do not render until manually updated, so provide a visible outline."""
    for kind, value in blocks:
        if kind not in {"h1", "h2"}:
            continue
        level = 1 if kind == "h1" else 2
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0 if level == 1 else 0.7)
        p.paragraph_format.space_after = Pt(3)
        run = p.add_run(value)
        run.font.name = "Times New Roman"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        run.font.size = Pt(11 if level == 1 else 10)
        run.bold = level == 1
    note = doc.add_paragraph()
    note.paragraph_format.space_before = Pt(8)
    r = note.add_run("注：Word 版这里采用可见章节目录；最终定稿时可在 Word 中插入自动目录生成页码。")
    r.font.name = "宋体"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(127, 127, 127)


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


def add_figure_note_docx(doc: Document, text: str) -> None:
    fig_id = None
    for key in FIGURE_MAP:
        if key in text:
            fig_id = key
            break
    filename = FIGURE_MAP.get(fig_id, ("按图号命名.pdf", ""))[0]
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.bold = True
    run.font.color.rgb = RGBColor(192, 0, 0)
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p2.add_run(f"建议文件名：images/{filename}")
    r2.font.color.rgb = RGBColor(127, 127, 127)


def build_docx(blocks) -> None:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.8)
    section.right_margin = Cm(2.8)
    set_doc_font(doc)

    title = "面向南京地块形态与功能预测的异构时序图神经网络研究"
    subtitle = "基于 MART-HGNN 的属性补全与预测方法"
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(title)
    run.bold = True
    run.font.size = Pt(20)
    run.font.name = "黑体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(subtitle)
    run.font.size = Pt(15)
    run.font.name = "黑体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    doc.add_paragraph()
    meta = [
        ("姓名", "刘子涵"),
        ("学号", "待填写"),
        ("学院", "待填写学院"),
        ("专业", "待填写专业"),
        ("指导教师", "待填写"),
        ("版本", "Word 重写版草稿"),
    ]
    t = doc.add_table(rows=len(meta), cols=2)
    t.style = "Table Grid"
    for row, (k, v) in zip(t.rows, meta):
        set_cell_text(row.cells[0], k, True)
        set_cell_text(row.cells[1], v)
    doc.add_page_break()

    toc_p = doc.add_paragraph()
    toc_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = toc_p.add_run("目录")
    r.bold = True
    r.font.size = Pt(16)
    add_manual_toc(doc, blocks)
    doc.add_page_break()

    skip_until = None
    for kind, value in blocks:
        if kind == "title":
            continue
        if kind == "note" and "正文重写版第一稿" in value:
            continue
        if kind == "h1":
            doc.add_heading(value, level=1)
        elif kind == "h2":
            doc.add_heading(value, level=2)
        elif kind == "p":
            if value.startswith("【图"):
                add_figure_note_docx(doc, value)
            else:
                p = doc.add_paragraph(value)
                p.paragraph_format.first_line_indent = Cm(0.74)
                p.paragraph_format.line_spacing = 1.35
        elif kind == "ul":
            for item in value:
                doc.add_paragraph(item, style="List Bullet")
        elif kind == "ol":
            for item in value:
                doc.add_paragraph(item, style="List Number")
        elif kind == "table":
            rows = table_rows(value)
            if not rows:
                continue
            table = doc.add_table(rows=len(rows), cols=max(len(r) for r in rows))
            table.style = "Table Grid"
            for r_i, row in enumerate(rows):
                for c_i, cell_text in enumerate(row):
                    cell = table.rows[r_i].cells[c_i]
                    set_cell_text(cell, cell_text, bold=(r_i == 0))
                    if r_i == 0:
                        set_cell_shading(cell, "D9EAF7")
            doc.add_paragraph()
    doc.save(DOCX_PATH)


def tex_escape(text: str) -> str:
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def strip_latex_heading_number(text: str) -> str:
    text = re.sub(r"^第[一二三四五六七八九十百零〇两]+章\s*", "", text).strip()
    text = re.sub(r"^\d+(?:\.\d+)*\s*", "", text).strip()
    return text or "未命名标题"


def figure_tex(text: str) -> str:
    fig_id = next((key for key in FIGURE_MAP if key in text), None)
    filename, caption = FIGURE_MAP.get(fig_id, ("placeholder.pdf", "插图占位"))
    label = Path(filename).stem.replace("_", "-")
    note = text.replace("【", "").replace("】", "")
    return (
        "\\ThesisFigure"
        f"{{{filename}}}"
        f"{{{tex_escape(caption)}}}"
        f"{{{tex_escape(note)}}}"
        f"{{fig:{label}}}\n"
    )


def table_tex(table_lines) -> str:
    rows = table_rows(table_lines)
    if not rows:
        return ""
    cols = max(len(r) for r in rows)
    spec = "p{0.22\\textwidth}" + "p{0.24\\textwidth}" * (cols - 1)
    out = ["\\begin{table}[htbp]", "\\centering", "\\small", "\\begin{tabular}{" + spec + "}", "\\toprule"]
    for i, row in enumerate(rows):
        row = row + [""] * (cols - len(row))
        out.append(" & ".join(tex_escape(c) for c in row) + r" \\")
        if i == 0:
            out.append("\\midrule")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(out) + "\n"


def build_latex(blocks) -> None:
    if LATEX_DIR.exists():
        shutil.rmtree(LATEX_DIR)
    (LATEX_DIR / "chapters").mkdir(parents=True, exist_ok=True)
    (LATEX_DIR / "images").mkdir(parents=True, exist_ok=True)

    preamble = r"""
\documentclass[UTF8,zihao=-4,oneside]{ctexbook}
\usepackage[a4paper,top=2.5cm,bottom=2.5cm,left=2.8cm,right=2.6cm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{longtable}
\usepackage{tabularx}
\usepackage{amsmath,amssymb}
\usepackage{float}
\usepackage{xcolor}
\usepackage{caption}
\usepackage{hyperref}
\usepackage{enumitem}
\usepackage[backend=biber,style=numeric,sorting=none]{biblatex}
\addbibresource{references.bib}

\hypersetup{colorlinks=true,linkcolor=black,citecolor=black,urlcolor=blue}
\setlength{\parindent}{2em}
\linespread{1.35}
\graphicspath{{images/}}
\captionsetup{font=small,labelsep=quad}

\newcommand{\ThesisFigure}[4]{%
  \begin{figure}[htbp]
    \centering
    \IfFileExists{images/#1}{%
      \includegraphics[width=0.86\textwidth]{images/#1}%
    }{%
      \fbox{\parbox[c][0.22\textheight][c]{0.84\textwidth}{\centering
      \textbf{#2}\\[0.6em]
      \small 当前为插图占位。请将 draw.io 或前端截图导出为：\\
      \texttt{images/#1}\\[0.6em]
      #3}}%
    }
    \caption{#2}
    \label{#4}
  \end{figure}
}

\begin{document}
\begin{titlepage}
\centering
\vspace*{2.2cm}
{\zihao{2}\heiti 面向南京地块形态与功能预测的异构时序图神经网络研究\par}
\vspace{0.8cm}
{\zihao{3}\heiti 基于 MART-HGNN 的属性补全与预测方法\par}
\vspace{2.2cm}
{\zihao{4}
\begin{tabular}{rl}
学号： & 待填写\\
姓名： & 刘子涵\\
学院： & 待填写学院\\
专业： & 待填写专业\\
指导教师： & 待填写\\
版本： & Overleaf LaTeX 重写版草稿\\
\end{tabular}
}
\vfill
{\zihao{4}2026 年 5 月\par}
\end{titlepage}

"""
    ending = r"""
\nocite{*}
\printbibliography
\end{document}
"""
    current = []
    abstract_lines = []
    in_abstract = False
    chapter_idx = 0
    chapter_files = []
    in_appendix = False
    for kind, value in blocks:
        if kind == "title":
            continue
        if kind == "note" and "正文重写版第一稿" in value:
            continue
        if kind == "h1":
            if value.strip() == "摘要":
                if current and chapter_idx > 0:
                    ch_path = LATEX_DIR / "chapters" / f"chapter{chapter_idx}.tex"
                    ch_path.write_text("\n".join(current), encoding="utf-8")
                    chapter_files.append(ch_path.name)
                    current = []
                in_abstract = True
                abstract_lines = [r"\chapter*{摘要}", r"\addcontentsline{toc}{chapter}{摘要}"]
                continue
            in_abstract = False
            if current and chapter_idx > 0:
                ch_path = LATEX_DIR / "chapters" / f"chapter{chapter_idx}.tex"
                ch_path.write_text("\n".join(current), encoding="utf-8")
                chapter_files.append(ch_path.name)
                current = []
            chapter_idx += 1
            current.append(f"\\chapter{{{tex_escape(strip_latex_heading_number(value))}}}")
        elif kind == "h2":
            target = abstract_lines if in_abstract else current
            target.append(f"\\section{{{tex_escape(strip_latex_heading_number(value))}}}")
        elif kind == "p":
            target = abstract_lines if in_abstract else current
            if value.startswith("【图"):
                target.append(figure_tex(value))
            else:
                target.append(tex_escape(value) + "\n")
        elif kind == "ul":
            target = abstract_lines if in_abstract else current
            target.append("\\begin{itemize}[leftmargin=2.5em]")
            for item in value:
                target.append("\\item " + tex_escape(item))
            target.append("\\end{itemize}")
        elif kind == "ol":
            target = abstract_lines if in_abstract else current
            target.append("\\begin{enumerate}[leftmargin=2.5em]")
            for item in value:
                target.append("\\item " + tex_escape(item))
            target.append("\\end{enumerate}")
        elif kind == "table":
            target = abstract_lines if in_abstract else current
            target.append(table_tex(value))
    if current and chapter_idx > 0:
        ch_path = LATEX_DIR / "chapters" / f"chapter{chapter_idx}.tex"
        ch_path.write_text("\n".join(current), encoding="utf-8")
        chapter_files.append(ch_path.name)

    inputs = "\n".join(f"\\input{{chapters/{name}}}" for name in chapter_files)
    frontmatter = "\\frontmatter\n"
    if abstract_lines:
        frontmatter += "\n".join(abstract_lines) + "\n"
    frontmatter += "\\tableofcontents\n\\mainmatter\n"
    (LATEX_DIR / "main.tex").write_text(preamble + "\n" + frontmatter + inputs + "\n" + ending, encoding="utf-8")
    (LATEX_DIR / "references.bib").write_text(
        textwrap.dedent(
            r"""
            @inproceedings{kipf2017gcn,
              author    = {Kipf, Thomas N. and Welling, Max},
              title     = {Semi-Supervised Classification with Graph Convolutional Networks},
              booktitle = {International Conference on Learning Representations},
              year      = {2017},
              url       = {https://openreview.net/forum?id=SJU4ayYgl}
            }
            @inproceedings{hamilton2017graphsage,
              author    = {Hamilton, William L. and Ying, Rex and Leskovec, Jure},
              title     = {Inductive Representation Learning on Large Graphs},
              booktitle = {Advances in Neural Information Processing Systems},
              year      = {2017}
            }
            @inproceedings{velickovic2018gat,
              author    = {Veli{\v{c}}kovi{\'c}, Petar and Cucurull, Guillem and Casanova, Arantxa and Romero, Adriana and Li{\`o}, Pietro and Bengio, Yoshua},
              title     = {Graph Attention Networks},
              booktitle = {International Conference on Learning Representations},
              year      = {2018}
            }
            @inproceedings{schlichtkrull2018rgcn,
              author    = {Schlichtkrull, Michael and Kipf, Thomas N. and Bloem, Peter and van den Berg, Rianne and Titov, Ivan and Welling, Max},
              title     = {Modeling Relational Data with Graph Convolutional Networks},
              booktitle = {European Semantic Web Conference},
              year      = {2018}
            }
            @misc{geohg2024,
              title        = {Space-aware Socioeconomic Indicator Inference with Heterogeneous Graphs},
              year         = {2024},
              howpublished = {arXiv preprint},
              url          = {https://arxiv.org/abs/2405.14135}
            }
            @misc{hetgfd2025,
              title        = {Relation-Aware Diffusion for Heterogeneous Graphs with Partially Observed Features},
              year         = {2025},
              howpublished = {OpenReview},
              url          = {https://openreview.net/forum?id=TPYwwqF0bv}
            }
            @misc{sehtgnn2025,
              title        = {Simple and Efficient Heterogeneous Temporal Graph Neural Network},
              year         = {2025},
              howpublished = {OpenReview},
              url          = {https://openreview.net/forum?id=FOkbHmaW0I}
            }
            @misc{hhgt2024,
              title        = {HHGT: Hierarchical Heterogeneous Graph Transformer for Heterogeneous Graph Representation Learning},
              year         = {2024},
              howpublished = {arXiv preprint},
              url          = {https://arxiv.org/abs/2407.13158}
            }
            @inproceedings{hthgn2025,
              title     = {Heterogeneous Temporal Hypergraph Neural Network},
              booktitle = {Proceedings of the Thirty-Fourth International Joint Conference on Artificial Intelligence},
              year      = {2025},
              url       = {https://www.ijcai.org/proceedings/2025/347}
            }
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    fig_lines = ["# images 文件夹使用说明", "", "请将 draw.io 导出图或前端截图按下列文件名放入本文件夹。LaTeX 会优先引用真实图片；如果文件不存在，则显示占位框。", ""]
    for fig_id, (filename, caption) in FIGURE_MAP.items():
        fig_lines.append(f"- `{filename}`：{fig_id} {caption}")
    (LATEX_DIR / "images" / "README.md").write_text("\n".join(fig_lines) + "\n", encoding="utf-8")
    (LATEX_DIR / "README_Overleaf使用说明.md").write_text(
        textwrap.dedent(
            """
            # Overleaf 使用说明

            1. 将整个 `Overleaf-LaTeX-南京地块论文` 文件夹压缩成 zip 后上传到 Overleaf，或直接上传本文件夹内所有文件。
            2. 在 Overleaf 左上角 `Menu` 中将 Compiler 设置为 `XeLaTeX`。
            3. 当前没有真实插图时也能编译，因为正文会显示插图占位框。
            4. 你用 draw.io 画图后，建议导出为 PDF；前端截图建议保存为 PNG。
            5. 将图片放入 `images/` 文件夹，并保持 `images/README.md` 中列出的文件名不变。
            6. 重新编译后，占位框会自动替换成真实图片。

            注意：如果后续使用东南大学官方模板，可将 `chapters/`、`images/`、`references.bib` 的内容迁移到官方模板中。
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in LATEX_DIR.rglob("*"):
            zf.write(path, path.relative_to(LATEX_DIR.parent))


def compile_latex() -> None:
    env = None
    tmp = Path("C:/seu_tmp")
    tmp.mkdir(exist_ok=True)
    commands = [
        ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        ["biber", "main"],
        ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
    ]
    import os

    env = os.environ.copy()
    env["TEMP"] = str(tmp)
    env["TMP"] = str(tmp)
    for cmd in commands:
        result = subprocess.run(
            cmd,
            cwd=LATEX_DIR,
            env=env,
            text=True,
            encoding="utf-8",
            errors="ignore",
            capture_output=True,
            timeout=180,
        )
        if result.returncode != 0:
            (LATEX_DIR / "compile_error.log").write_text(result.stdout + "\n" + result.stderr, encoding="utf-8", errors="ignore")
            return
    pdf = LATEX_DIR / "main.pdf"
    if pdf.exists():
        shutil.copy2(pdf, PDF_COPY)


def main() -> None:
    blocks = parse_blocks(MD_PATH.read_text(encoding="utf-8"))
    build_docx(blocks)
    build_latex(blocks)
    compile_latex()
    print(f"DOCX={DOCX_PATH}")
    print(f"LATEX_DIR={LATEX_DIR}")
    print(f"PDF={PDF_COPY if PDF_COPY.exists() else 'NOT_BUILT'}")
    print(f"ZIP={ZIP_PATH}")


if __name__ == "__main__":
    main()
