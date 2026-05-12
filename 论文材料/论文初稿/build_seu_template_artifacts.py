from __future__ import annotations

import os
import re
import shutil
import subprocess
import textwrap
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent.parent
TEMPLATE_DIR = PROJECT_ROOT / "论文材料" / "论文模板" / "SEU-Graduation-Thesis-Template-main"
MD_PATH = ROOT / "毕业论文正文重写版_含插图占位.md"
OUT_DIR = ROOT / "SEU-Overleaf-南京地块论文"
ZIP_PATH = ROOT / "SEU-Overleaf-南京地块论文.zip"
PDF_COPY = ROOT / "南京地块毕业论文正文重写版_SEU模板.pdf"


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


EN_ABSTRACT = """Urban parcels are fundamental spatial units for land-use management, transport facility allocation, and public service evaluation. Morphological indicators describe development intensity and spatial form, while point-of-interest distributions describe surrounding urban functions such as commerce, residence, transport, healthcare, and education. Based on parcel, POI, metro, and road data in Nanjing from 2015 to 2024, this thesis constructs an urban heterogeneous graph containing parcel nodes, metro-station nodes, road nodes, and multiple relation types.

Two tasks are designed for parcel morphology and function modelling. The first task predicts 2024 parcel attributes and POI functional distributions from historical observations between 2015 and 2023. The second task masks part of parcel attributes and uses neighbouring parcels, metro relations, and road relations to complete missing parcel attributes and POI distributions. The two tasks correspond to temporal prediction and spatial attribute completion in urban parcel analysis.

This thesis builds a unified data processing, graph construction, model training, and evaluation pipeline. A simple neural network is retained as a non-graph baseline, and several recent graph neural network baselines related to spatial heterogeneous graphs, missing feature completion, heterogeneous temporal graphs, heterogeneous graph Transformers, and temporal hypergraphs are included. Furthermore, this thesis proposes MART-HGNN, a missing-aware adaptive relation-temporal hypergraph neural network. The model integrates explicit missingness awareness, adaptive relation fusion, high-order hypergraph modelling, temporal attention, and dual decoders for morphology and POI prediction.

Experimental results show that the non-graph neural network achieves the best Overall score of 0.1572 on the 2024 prediction task, indicating the strong explanatory power of parcel historical features under the current setting. On the attribute completion task, MART-HGNN achieves the best Overall score of 0.2031 under the complete heterogeneous graph setting and outperforms HTHGN, SE-HTGNN, and NN. Ablation studies, relation analysis, multi-seed experiments, and mask-ratio robustness experiments further demonstrate the effectiveness and stability of the proposed model."""


REFERENCES_BIB = r"""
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


def strip_heading_number(text: str) -> str:
    text = re.sub(r"^第[一二三四五六七八九十百零〇两]+章\s*", "", text).strip()
    text = re.sub(r"^\d+(?:\.\d+)*\s*", "", text).strip()
    return text or "未命名标题"


def figure_tex(text: str) -> str:
    normalized = re.sub(r"\s+", "", text)
    fig_id = next((key for key in FIGURE_MAP if key in normalized), None)
    filename, caption = FIGURE_MAP.get(fig_id, ("placeholder.pdf", "插图占位"))
    label = "fig:" + Path(filename).stem.replace("_", "-")
    note = text.strip("【】")
    return (
        "\\ThesisFigure"
        f"{{{filename}}}"
        f"{{{tex_escape(caption)}}}"
        f"{{{tex_escape(note)}}}"
        f"{{{label}}}\n"
    )


def table_tex(table_lines) -> str:
    rows = table_rows(table_lines)
    if not rows:
        return ""
    col_count = max(len(row) for row in rows)
    spec = " ".join([r">{\raggedright\arraybackslash}X" for _ in range(col_count)])
    out = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        rf"\begin{{tabularx}}{{\textwidth}}{{{spec}}}",
        r"\toprule",
    ]
    for idx, row in enumerate(rows):
        padded = row + [""] * (col_count - len(row))
        out.append(" & ".join(tex_escape(cell) for cell in padded) + r" \\")
        if idx == 0:
            out.append(r"\midrule")
    out.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table}", ""])
    return "\n".join(out)


def block_to_tex(kind: str, value) -> str:
    if kind == "h2":
        return f"\\section{{{tex_escape(strip_heading_number(value))}}}\n"
    if kind == "p":
        if value.startswith("【图"):
            return figure_tex(value)
        return tex_escape(value) + "\n"
    if kind == "note":
        return ""
    if kind == "ul":
        lines = [r"\begin{itemize}"]
        lines.extend("\\item " + tex_escape(item) for item in value)
        lines.append(r"\end{itemize}")
        return "\n".join(lines) + "\n"
    if kind == "ol":
        lines = [r"\begin{enumerate}"]
        lines.extend("\\item " + tex_escape(item) for item in value)
        lines.append(r"\end{enumerate}")
        return "\n".join(lines) + "\n"
    if kind == "table":
        return table_tex(value)
    return ""


def ensure_safe_rmtree(path: Path) -> None:
    resolved = path.resolve()
    root = ROOT.resolve()
    if root not in resolved.parents or not resolved.name.startswith("SEU-Overleaf-"):
        raise RuntimeError(f"Refusing to remove unexpected path: {resolved}")
    shutil.rmtree(resolved)


def copy_template() -> None:
    if not TEMPLATE_DIR.exists():
        raise FileNotFoundError(f"Template directory not found: {TEMPLATE_DIR}")
    if OUT_DIR.exists():
        ensure_safe_rmtree(OUT_DIR)
    ignore = shutil.ignore_patterns(
        ".git",
        ".github",
        "main.pdf",
        "*.aux",
        "*.bbl",
        "*.bcf",
        "*.blg",
        "*.fdb_latexmk",
        "*.fls",
        "*.log",
        "*.out",
        "*.run.xml",
        "*.toc",
        "*.synctex.gz",
    )
    shutil.copytree(TEMPLATE_DIR, OUT_DIR, ignore=ignore)


def patch_template_for_long_title() -> None:
    cls_path = OUT_DIR / "seuthesis.cls"
    text = cls_path.read_text(encoding="utf-8")
    text = text.replace(
        r"""\seu_cover_draw_center_text:nnn
          { 10.73cm }
          { 11.79cm }
          { {\seucovertitlefont \seutitle} }""",
        r"""\seu_overlay_top:nnn
          { 10.73cm }
          { 10.92cm }
          { {\parbox[t]{12.843cm}{\centering\seunaturalheiti\fontsize{19pt}{23pt}\selectfont \seutitle}} }""",
        1,
    )
    text = text.replace(
        r"\seu_cover_draw_horizontal_rule:nnn { 4.31cm } { 12.38cm } { 12.843cm }",
        r"\seu_cover_draw_horizontal_rule:nnn { 4.31cm } { 12.78cm } { 12.843cm }",
        1,
    )
    text = text.replace(
        r"""\seu_cover_draw_center_text:nnn
              { 10.73cm }
              { 13.50cm }
              { {\seucoversubtitlefont \seusubtitle} }""",
        r"""\seu_overlay_top:nnn
              { 10.73cm }
              { 13.08cm }
              { {\parbox[t]{12.843cm}{\centering\seunaturalheiti\fontsize{19pt}{23pt}\selectfont \seusubtitle}} }""",
        1,
    )
    text = text.replace(
        r"\seu_cover_draw_horizontal_rule:nnn { 4.28cm } { 14.03cm } { 12.843cm }",
        r"\seu_cover_draw_horizontal_rule:nnn { 4.28cm } { 14.08cm } { 12.843cm }",
        1,
    )
    cls_path.write_text(text, encoding="utf-8")


def write_content(blocks) -> None:
    content_dir = OUT_DIR / "content"
    if content_dir.exists():
        shutil.rmtree(content_dir)
    content_dir.mkdir(parents=True, exist_ok=True)

    abstract_lines = []
    current = []
    chapters = []
    appendix = [r"\chapter{插图占位汇总}"]
    mode = None
    chapter_idx = 0

    def flush_chapter():
        nonlocal current, chapter_idx
        if current:
            chapter_idx += 1
            path = content_dir / f"chapter{chapter_idx}.tex"
            path.write_text("\n".join(current).strip() + "\n", encoding="utf-8")
            chapters.append(path.name)
            current = []

    for kind, value in blocks:
        if kind == "title":
            continue
        if kind == "note" and "正文重写版第一稿" in value:
            continue
        if kind == "h1":
            if value == "摘要":
                flush_chapter()
                mode = "abstract"
                continue
            if value == "插图占位汇总":
                flush_chapter()
                mode = "appendix"
                continue
            flush_chapter()
            mode = "chapter"
            current = [f"\\chapter{{{tex_escape(strip_heading_number(value))}}}"]
            continue
        if mode == "abstract":
            if kind == "p" and value.startswith("关键词"):
                continue
            abstract_lines.append(block_to_tex(kind, value))
        elif mode == "appendix":
            appendix.append(block_to_tex(kind, value))
        elif mode == "chapter":
            current.append(block_to_tex(kind, value))

    flush_chapter()

    (content_dir / "abstract_zh.tex").write_text(
        "\n".join(line for line in abstract_lines if line.strip()).strip() + "\n",
        encoding="utf-8",
    )
    (content_dir / "abstract_en.tex").write_text(EN_ABSTRACT.strip() + "\n", encoding="utf-8")
    (content_dir / "appendix-a.tex").write_text("\n".join(appendix).strip() + "\n", encoding="utf-8")
    (content_dir / "acknowledgements.tex").write_text(
        textwrap.dedent(
            r"""
            \chapter*{致谢}
            \addcontentsline{toc}{chapter}{致谢}

            本文仍为毕业论文初稿版本，后续将根据导师和学长意见继续完善实验结果、插图和文字表述。在项目完成过程中，感谢导师和学长对研究方向、baseline 选择、实验设计和论文结构提出的建议。
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    return chapters


def write_main(chapters) -> None:
    chapter_inputs = "\n".join(f"\\input{{content/{name}}}" for name in chapters)
    main_tex = rf"""\documentclass{{seuthesis}}

\usepackage{{array}}
\usepackage{{tabularx}}

\newcommand{{\ThesisFigure}}[4]{{%
  \begin{{figure}}[htbp]
    \centering
    \IfFileExists{{imgs/#1}}{{%
      \includegraphics[width=0.86\textwidth]{{#1}}%
    }}{{%
      \fbox{{\parbox[c][0.20\textheight][c]{{0.82\textwidth}}{{\centering
      \textbf{{#2}}\\[0.6em]
      当前为插图占位。请将 draw.io 导出图或前端截图放入：\\
      \texttt{{imgs/#1}}\\[0.6em]
      \small #3}}}}%
    }}
    \caption{{#2}}
    \label{{#4}}
  \end{{figure}}
}}

\addkey{{城市地块}}{{Urban parcel}}
\addkey{{异构图神经网络}}{{Heterogeneous graph neural network}}
\addkey{{时序建模}}{{Temporal modelling}}
\addkey{{属性补全}}{{Attribute completion}}
\addkey{{兴趣点}}{{Point of interest}}

\seusetup{{
  title                          = {{面向南京地块形态与功能预测的异构时序图神经网络研究}},
  subtitle                       = {{基于 MART-HGNN 的属性补全与预测方法}},
  author                         = {{刘子涵}},
  student_id                     = {{待填写}},
  school                         = {{待填写学院}},
  major                          = {{待填写专业}},
  supervisor                     = {{待填写}},
  date_range                     = {{2026.03——2026.05}},
  cover_date                     = {{2026-05-11}},
  originality_date               = {{2026-05-11}},
  authorization_author_date      = {{2026-05-11}},
  authorization_supervisor_date  = {{2026-05-11}},
  ai_scope                       = {{12}},
  ai_used                        = yes,
  ai_checkbox_style              = checkedbox,
  ai_student_date                = {{2026-05-11}},
  ai_teacher_date                = {{2026-05-11}},
  ai_teacher_comment             = {{待指导教师确认。}}
}}

\seuaiitem{{
  tool_version = {{ChatGPT / Codex}},
  process = {{辅助进行代码调试、实验结果整理、论文初稿组织和语言润色；模型设计、实验结论和最终表述均由本人核验与修改。}},
  pages   = {{论文初稿相关章节、实验表格和插图说明}}
}}

\begin{{document}}

\seumakefrontmatter

\seuprefacematter
\seumakechineseabstract
\seumakeenglishabstract
\seumaketableofcontents

\seumainmatter
{chapter_inputs}

\nocite{{*}}
\seuprintbibliography

\appendix
\input{{content/appendix-a.tex}}
\input{{content/acknowledgements.tex}}

\seumottopage

\end{{document}}
"""
    (OUT_DIR / "main.tex").write_text(main_tex, encoding="utf-8")


def write_references_and_readme() -> None:
    (OUT_DIR / "bib").mkdir(exist_ok=True)
    (OUT_DIR / "bib" / "references.bib").write_text(REFERENCES_BIB.strip() + "\n", encoding="utf-8")
    imgs = OUT_DIR / "imgs"
    imgs.mkdir(exist_ok=True)
    image_lines = [
        "# imgs 文件夹使用说明",
        "",
        "本项目使用东南大学 LaTeX 模板，模板默认图片目录是 `imgs/`。请把 draw.io 导出图或前端截图按下列文件名放入本文件夹。",
        "",
        "如果对应文件暂时不存在，LaTeX 会显示占位框；放入同名图片后重新编译即可自动替换。",
        "",
    ]
    for fig_id, (filename, caption) in FIGURE_MAP.items():
        image_lines.append(f"- `{filename}`：{fig_id} {caption}")
    (imgs / "README.md").write_text("\n".join(image_lines) + "\n", encoding="utf-8")
    (OUT_DIR / "README_Overleaf使用说明.md").write_text(
        textwrap.dedent(
            """
            # Overleaf 使用说明

            1. 上传 `SEU-Overleaf-南京地块论文.zip` 到 Overleaf。
            2. 编译器选择 `XeLaTeX`。如果 Overleaf 提示参考文献未更新，请执行完整重新编译。
            3. 本模板使用 `imgs/` 作为图片文件夹，不是 `images/`。
            4. draw.io 建议导出为 PDF；前端截图建议导出为 PNG。文件名请参考 `imgs/README.md`。
            5. `main.tex` 中的学号、学院、专业、导师、日期和 AI 使用说明需要你最终按学校要求确认。
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )


def compile_pdf() -> None:
    env = os.environ.copy()
    env["TEXINPUTS"] = ".;" + env.get("TEXINPUTS", "")
    # MiKTeX/Biber can fail when its cache/temp path contains non-ASCII characters.
    tmp = Path("C:/seu_tex_tmp/nanjing_thesis")
    tmp.mkdir(parents=True, exist_ok=True)
    env["TEMP"] = str(tmp)
    env["TMP"] = str(tmp)
    env["BIBER_CACHE"] = str(tmp / "biber-cache")
    commands = [
        ["xelatex", "-interaction=nonstopmode", "-file-line-error", "-halt-on-error", "main.tex"],
        ["biber", "main"],
        ["xelatex", "-interaction=nonstopmode", "-file-line-error", "-halt-on-error", "main.tex"],
        ["xelatex", "-interaction=nonstopmode", "-file-line-error", "-halt-on-error", "main.tex"],
    ]
    for cmd in commands:
        result = subprocess.run(
            cmd,
            cwd=OUT_DIR,
            env=env,
            text=True,
            encoding="utf-8",
            errors="ignore",
            capture_output=True,
            timeout=240,
        )
        if result.returncode != 0:
            (OUT_DIR / "compile_error.log").write_text(
                result.stdout + "\n" + result.stderr,
                encoding="utf-8",
                errors="ignore",
            )
            return
    pdf = OUT_DIR / "main.pdf"
    if pdf.exists():
        shutil.copy2(pdf, PDF_COPY)


def zip_project() -> None:
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in OUT_DIR.rglob("*"):
            if path.is_file():
                rel = OUT_DIR.name / path.relative_to(OUT_DIR)
                if path.name in {"main.pdf", "compile_error.log", "main.run.xml"}:
                    continue
                if path.suffix.lower() in {".aux", ".bbl", ".bcf", ".blg", ".fdb_latexmk", ".fls", ".log", ".out", ".run.xml", ".toc"}:
                    continue
                zf.write(path, rel.as_posix())


def main() -> None:
    blocks = parse_blocks(MD_PATH.read_text(encoding="utf-8"))
    copy_template()
    patch_template_for_long_title()
    chapters = write_content(blocks)
    write_main(chapters)
    write_references_and_readme()
    compile_pdf()
    zip_project()
    print(f"SEU_DIR={OUT_DIR}")
    print(f"SEU_ZIP={ZIP_PATH}")
    print(f"SEU_PDF={PDF_COPY if PDF_COPY.exists() else 'compile failed; see compile_error.log'}")


if __name__ == "__main__":
    main()
