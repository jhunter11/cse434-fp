"""Build the final report as a PDF (LaTeX through tectonic) and as a Word file.

One source feeds both outputs: ``docs/paper/report.md``. It uses a small subset of
Markdown:

* a front-matter block with ``title``, ``subtitle``, ``authors``, and ``date``;
* ``##`` sections and ``###`` subsections (``## Abstract`` and ``## References`` are special);
* paragraphs, ``- `` bullet lists, and ``1. `` numbered lists (one line per item);
* pipe tables, each after a ``Table: <caption>`` line;
* figures as ``![wide](<figure name>) <caption>``, read from ``docs/figures``;
* ``**bold**``, ``*italic*``, ```code```, citations ``[@key]`` or ``[@a; @b]``, and
  figure references ``{<figure name>}``, which become the figure number.

Citations are numbered in the order of first use. The reference list prints in that
order. A citation with no entry, or an entry that is never cited, stops the build.

Example:
    python scripts/build_report.py --pdf --docx
"""

import argparse
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "paper" / "report.md"
FIGURES = ROOT / "docs" / "figures"
OUT = ROOT / "docs" / "paper"
INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\[@[^\]]+\]|\{fig[0-9][^}]*\}|(?<![\w*])\*[^*\s][^*]*?\*(?![\w*]))")


# ---------------------------------------------------------------- parsing

def parse(text):
    """Return (meta, blocks). Each block is a (kind, data) pair."""
    meta, body = {}, text
    if text.startswith("---\n"):
        head, body = text[4:].split("\n---\n", 1)
        for line in head.splitlines():
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    blocks, lines, i = [], body.splitlines(), 0
    caption = None
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
        elif line.startswith("### "):
            blocks.append(("subsection", line[4:]))
            i += 1
        elif line.startswith("## "):
            blocks.append(("section", line[3:]))
            i += 1
        elif line.startswith("Table: "):
            caption = line[7:]
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            blocks.append(("table", {"caption": caption, "rows": rows}))
            caption = None
        elif line.startswith("!["):
            m = re.match(r"!\[(\w*)\]\(([\w-]+)\)\s*(.*)", line)
            blocks.append(("figure", {"wide": m.group(1) == "wide", "name": m.group(2), "caption": m.group(3)}))
            i += 1
        elif line.startswith("- ") or re.match(r"\d+\. ", line):
            kind = "bullets" if line.startswith("- ") else "numbers"
            items = []
            while i < len(lines) and (lines[i].startswith("- ") if kind == "bullets" else re.match(r"\d+\. ", lines[i])):
                items.append(re.sub(r"^(- |\d+\. )", "", lines[i].rstrip()))
                i += 1
            blocks.append((kind, items))
        else:
            para = [line]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"(#|\||- |\d+\. |!\[|Table: )", lines[i]):
                para.append(lines[i].rstrip())
                i += 1
            blocks.append(("paragraph", " ".join(para)))
    return meta, blocks


def number_things(blocks):
    """Number figures and citations in order of first use; check the reference list."""
    figures, order = {}, []
    references = {}
    in_refs = False
    for kind, data in blocks:
        if kind == "section":
            in_refs = data.lower() == "references"
        if kind == "figure":
            figures[data["name"]] = len(figures) + 1
        if in_refs and kind == "bullets":
            for item in data:
                key, text = re.match(r"\[@([\w-]+)\]\s*(.*)", item).groups()
                references[key] = text
    in_refs = False
    for kind, data in blocks:
        if kind == "section":
            in_refs = data.lower() == "references"
        texts = []
        if kind == "paragraph":
            texts = [data]
        elif kind in ("bullets", "numbers") and not in_refs:
            texts = data
        elif kind == "figure":
            texts = [data["caption"]]
        elif kind == "table":
            texts = [cell for row in data["rows"] for cell in row] + [data["caption"] or ""]
        for text in texts:
            for group in re.findall(r"\[@([^\]]+)\]", text):
                for key in re.split(r";\s*@?", group):
                    key = key.strip().lstrip("@")
                    if key not in references:
                        raise SystemExit(f"citation [@{key}] has no reference entry")
                    if key not in order:
                        order.append(key)
    unused = set(references) - set(order)
    if unused:
        raise SystemExit(f"reference entries never cited: {sorted(unused)}")
    return figures, {key: n + 1 for n, key in enumerate(order)}, references


def pieces(text, figures, cites):
    """Split inline text into (style, text) pieces: plain, bold, italic, code."""
    out = []
    text = re.sub(r'(^|[\s(\[])"', "\\1\u201c", text).replace('"', "\u201d")
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            out.append(("bold", part[2:-2]))
        elif part.startswith("`"):
            out.append(("code", part[1:-1]))
        elif part.startswith("[@"):
            keys = [k.strip().lstrip("@") for k in re.split(r";", part[2:-1])]
            out.append(("plain", "[" + ", ".join(str(cites[k]) for k in keys) + "]"))
        elif part.startswith("{fig"):
            out.append(("plain", str(figures[part[1:-1]])))
        elif part.startswith("*"):
            out.append(("italic", part[1:-1]))
        else:
            out.append(("plain", part))
    return out


# ---------------------------------------------------------------- LaTeX

TEX_ESCAPE = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
              "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex_escape(text):
    return "".join(TEX_ESCAPE.get(ch, ch) for ch in text)


def tex_inline(text, figures, cites):
    out = []
    for style, part in pieces(text, figures, cites):
        body = tex_escape(part)
        if style == "bold":
            out.append(r"\textbf{" + body + "}")
        elif style == "italic":
            out.append(r"\emph{" + body + "}")
        elif style == "code":
            breakable = body.replace("-", "-\\allowbreak{}").replace("/", "/\\allowbreak{}").replace(r"\_", r"\_\allowbreak{}")
            out.append(r"\texttt{" + breakable + "}")
        else:
            out.append(body)
    return "".join(out).replace("[", "{[}").replace("]", "{]}")


TEX_HEAD = r"""\documentclass[11pt]{article}
\usepackage[letterpaper,margin=1in]{geometry}
\usepackage{fontspec}
\setmainfont{texgyretermes}[Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]
\setsansfont{texgyreheros}[Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]
\setmonofont{lmmono10-regular.otf}[Scale=0.95]
\usepackage{graphicx,booktabs,tabularx,array,xcolor,enumitem,titlesec,caption}
\usepackage[hidelinks]{hyperref}
\definecolor{accent}{HTML}{2A78D6}
\definecolor{inktwo}{HTML}{52514E}
\titleformat{\section}{\sffamily\large\bfseries}{}{0pt}{}
\titleformat{\subsection}{\sffamily\normalsize\bfseries\color{inktwo}}{}{0pt}{}
\titlespacing*{\section}{0pt}{10pt}{4pt}
\titlespacing*{\subsection}{0pt}{8pt}{3pt}
\captionsetup{font=small,labelfont={bf,sf},labelsep=period}
\setlist{leftmargin=1.4em,itemsep=1pt,topsep=3pt}
\setlength{\parskip}{3pt}
\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.12}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.8}
\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.75}
\begin{document}
"""


def to_tex(meta, blocks, figures, cites, references):
    out = [TEX_HEAD]
    out.append(r"\begin{center}" "\n"
               r"{\color{accent}\rule{\textwidth}{1.2pt}}\\[8pt]" "\n"
               r"{\sffamily\LARGE\bfseries " + tex_escape(meta["title"]) + r"}\\[4pt]" "\n"
               r"{\sffamily\large\color{inktwo} " + tex_escape(meta.get("subtitle", "")) + r"}\\[8pt]" "\n"
               r"{\normalsize " + tex_escape(meta.get("authors", "")) + r"}\\[2pt]" "\n"
               r"{\small\color{inktwo} " + tex_escape(meta.get("date", "")) + r"}\\[6pt]" "\n"
               r"{\color{accent}\rule{\textwidth}{0.4pt}}" "\n"
               r"\end{center}\vspace{4pt}" "\n")
    section = None
    for kind, data in blocks:
        if kind == "section":
            section = data.lower()
            if section == "abstract":
                out.append(r"\noindent{\sffamily\bfseries Abstract.} ")
            elif section == "references":
                out.append(r"\section*{References}" "\n" r"\begin{small}" "\n" r"\begin{enumerate}[label={[\arabic*]},leftmargin=2.2em,itemsep=1pt]" "\n")
                for key in sorted(cites, key=cites.get):
                    out.append(r"\item " + tex_inline(references[key], figures, cites) + "\n")
                out.append(r"\end{enumerate}" "\n" r"\end{small}" "\n")
            else:
                out.append(r"\section*{" + tex_escape(data) + "}\n")
        elif section == "references":
            continue
        elif kind == "subsection":
            out.append(r"\subsection*{" + tex_escape(data) + "}\n")
        elif kind == "paragraph":
            out.append(tex_inline(data, figures, cites) + "\n\n")
            if section == "abstract":
                out.append(r"\vspace{2pt}{\color{accent}\rule{\columnwidth}{0.4pt}}" "\n\n")
        elif kind in ("bullets", "numbers"):
            env = "itemize" if kind == "bullets" else "enumerate"
            out.append(r"\begin{" + env + "}\n")
            for item in data:
                out.append(r"\item " + tex_inline(item, figures, cites) + "\n")
            out.append(r"\end{" + env + "}\n")
        elif kind == "figure":
            env = "figure"
            width = r"\textwidth" if data["wide"] else r"0.78\textwidth"
            out.append(r"\begin{" + env + r"}[tbp]\centering" "\n"
                       r"\includegraphics[width=" + width + "]{" + "../figures/" + data["name"] + ".pdf" + "}\n"
                       r"\caption{" + tex_inline(data["caption"], figures, cites) + "}\n"
                       r"\end{" + env + "}\n")
        elif kind == "table":
            rows = data["rows"]
            columns = len(rows[0])
            wide = True
            env = "table"
            spec = "l" + "Y" * (columns - 1) if any(len(c) > 18 for r in rows for c in r[1:]) else "l" + "r" * (columns - 1)
            width = r"\textwidth" if wide else r"\columnwidth"
            out.append(r"\begin{" + env + r"}[tbp]\centering\small" "\n")
            if data["caption"]:
                out.append(r"\caption{" + tex_inline(data["caption"], figures, cites) + "}\n")
            if "Y" in spec:
                out.append(r"\begin{tabularx}{" + width + "}{" + spec + "}\n")
            else:
                out.append(r"\begin{tabular}{" + spec + "}\n")
            out.append(r"\toprule" "\n")
            for n, row in enumerate(rows):
                cells = [tex_inline(c, figures, cites) for c in row]
                if n == 0:
                    cells = [r"\textbf{" + c + "}" for c in cells]
                out.append(" & ".join(cells) + r" \\" + "\n")
                if n == 0:
                    out.append(r"\midrule" "\n")
            out.append(r"\bottomrule" "\n" + (r"\end{tabularx}" if "Y" in spec else r"\end{tabular}") + "\n")
            out.append(r"\end{" + env + "}\n")
    out.append(r"\end{document}" "\n")
    return "".join(out)


def build_pdf(tex):
    path = OUT / "report.tex"
    path.write_text(tex, encoding="utf-8")
    tectonic = shutil.which("tectonic") or str(Path.home() / ".local" / "bin" / "tectonic")
    subprocess.run([tectonic, "--keep-logs", "--outdir", str(OUT), str(path)], check=True)
    print(f"wrote {OUT / 'report.pdf'}")


# ---------------------------------------------------------------- Word

def build_docx(meta, blocks, figures, cites, references):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    accent, ink2 = RGBColor(0x2A, 0x78, 0xD6), RGBColor(0x52, 0x51, 0x4E)
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, side, Inches(1))
    styles = doc.styles
    styles["Normal"].font.name = "Calibri"
    styles["Normal"].font.size = Pt(11)
    styles["Normal"].paragraph_format.space_after = Pt(6)
    for name, size, color in (("Title", 24, None), ("Subtitle", 14, ink2), ("Heading 1", 15, accent),
                              ("Heading 2", 12.5, ink2), ("Caption", 9.5, ink2)):
        style = styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = color or RGBColor(0x0B, 0x0B, 0x0B)
        style.font.italic = False
        if name.startswith("Heading"):
            style.font.bold = True
            style.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
            style.paragraph_format.space_after = Pt(4)
            style.paragraph_format.keep_with_next = True

    def runs(paragraph, text):
        for style, part in pieces(text, figures, cites):
            run = paragraph.add_run(part)
            run.bold = style == "bold"
            run.italic = style == "italic"
            if style == "code":
                run.font.name = "Consolas"
                run.font.size = Pt(9.5)

    def rule(paragraph, color="2A78D6", size=8):
        border = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        for key, value in (("w:val", "single"), ("w:sz", str(size)), ("w:space", "4"), ("w:color", color)):
            bottom.set(qn(key), value)
        border.append(bottom)
        paragraph._p.get_or_add_pPr().append(border)

    doc.add_paragraph(meta["title"], style="Title")
    doc.add_paragraph(meta.get("subtitle", ""), style="Subtitle")
    byline = doc.add_paragraph()
    byline.add_run(meta.get("authors", "") + "  |  " + meta.get("date", "")).font.color.rgb = ink2
    rule(byline)

    current, table_count = None, 0
    for kind, data in blocks:
        if kind == "section":
            current = data.lower()
            if current == "references":
                doc.add_heading("References", level=1)
                for key in sorted(cites, key=cites.get):
                    p = doc.add_paragraph()
                    p.paragraph_format.left_indent = Inches(0.35)
                    p.paragraph_format.first_line_indent = Inches(-0.35)
                    p.add_run(f"[{cites[key]}]  ").bold = True
                    runs(p, references[key])
            else:
                doc.add_heading(data, level=1)
        elif current == "references":
            continue
        elif kind == "subsection":
            doc.add_heading(data, level=2)
        elif kind == "paragraph":
            p = doc.add_paragraph()
            runs(p, data)
            if current == "abstract":
                p.paragraph_format.left_indent = Inches(0.3)
                p.paragraph_format.right_indent = Inches(0.3)
        elif kind in ("bullets", "numbers"):
            for number, item in enumerate(data, start=1):
                if kind == "bullets":
                    p = doc.add_paragraph(style="List Bullet")
                else:
                    # Typed numbers, not Word auto-numbering: Word restarted one list part-way
                    # through when several lists shared a numbering definition.
                    p = doc.add_paragraph()
                    p.paragraph_format.left_indent = Inches(0.3)
                    p.paragraph_format.first_line_indent = Inches(-0.3)
                    p.paragraph_format.tab_stops.add_tab_stop(Inches(0.3))
                    p.paragraph_format.space_after = Pt(3)
                    p.add_run(f"{number}.\t")
                runs(p, item)
        elif kind == "figure":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(FIGURES / (data["name"] + ".png")),
                                    width=Inches(6.5 if data["wide"] else 5.2))
            caption = doc.add_paragraph(style="Caption")
            caption.add_run(f"Figure {figures[data['name']]}. ").bold = True
            runs(caption, data["caption"])
        elif kind == "table":
            table_count += 1
            if data["caption"]:
                caption = doc.add_paragraph(style="Caption")
                caption.paragraph_format.keep_with_next = True
                caption.add_run(f"Table {table_count}. ").bold = True
                runs(caption, data["caption"])
            rows = data["rows"]
            table = doc.add_table(rows=len(rows), cols=len(rows[0]))
            table.style = "Light List Accent 1"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    target = table.cell(r, c).paragraphs[0]
                    target.paragraph_format.space_after = Pt(0)
                    runs(target, cell)
                    for run in target.runs:
                        run.font.size = Pt(9.5)
                        if r == 0:
                            run.bold = True
            doc.add_paragraph()
    path = OUT / "report.docx"
    doc.save(path)
    print(f"wrote {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pdf", action="store_true", help="write report.tex and build report.pdf with tectonic")
    parser.add_argument("--docx", action="store_true", help="write report.docx")
    args = parser.parse_args(argv)
    meta, blocks = parse(SOURCE.read_text(encoding="utf-8"))
    figures, cites, references = number_things(blocks)
    if args.pdf:
        build_pdf(to_tex(meta, blocks, figures, cites, references))
    if args.docx:
        build_docx(meta, blocks, figures, cites, references)


if __name__ == "__main__":
    main()
