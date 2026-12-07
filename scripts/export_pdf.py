#!/usr/bin/env python3
"""Export docs/technical_report.md to a cleanly typeset A4 PDF via WeasyPrint."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import markdown
import weasyprint


CSS = """
@page {
    size: A4 portrait;
    margin: 18mm 14mm 18mm 14mm;
    @top-left {
        content: "__RUNNING_HEADER__";
        font-family: "Noto Sans CJK SC", "DejaVu Sans", sans-serif;
        font-size: 7.5pt;
        color: #64748b;
        border-bottom: 0.5pt solid #cbd5e1;
        padding-bottom: 3pt;
        margin-bottom: 6pt;
    }
    @bottom-center {
        content: "第 " counter(page) " 页 / 共 " counter(pages) " 页";
        font-family: "Noto Sans CJK SC", "DejaVu Sans", sans-serif;
        font-size: 8pt;
        color: #64748b;
    }
}

@page :first {
    margin-top: 15mm;
    @top-left {
        content: none;
        border: none;
    }
}

* {
    box-sizing: border-box;
}

body {
    font-family: "Noto Sans CJK SC", "DejaVu Sans", sans-serif;
    font-size: 9.2pt;
    line-height: 1.62;
    color: #1e293b;
    margin: 0;
    padding: 0;
}

h1 {
    font-size: 16.5pt;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.3;
    margin: 0 0 10pt 0;
    padding-bottom: 7pt;
    border-bottom: 1.8pt solid #1e40af;
    break-after: avoid;
}

h2 {
    font-size: 12pt;
    font-weight: 700;
    color: #0f172a;
    margin: 16pt 0 7pt 0;
    padding: 2pt 0 3pt 7pt;
    border-left: 3pt solid #1e40af;
    border-bottom: 0.5pt solid #e2e8f0;
    break-after: avoid;
}

h3 {
    font-size: 10.2pt;
    font-weight: 700;
    color: #1e293b;
    margin: 12pt 0 5pt 0;
    break-after: avoid;
}

h4 {
    font-size: 9.2pt;
    font-weight: 700;
    color: #1e293b;
    margin: 9pt 0 4pt 0;
    break-after: avoid;
    page-break-after: avoid;
}

p {
    margin: 0 0 6.5pt 0;
    text-align: left;
}

p.keep-with-next {
    break-after: avoid;
    page-break-after: avoid;
}

ul, ol {
    margin: 3pt 0 8pt 0;
    padding-left: 16pt;
}

li {
    margin-bottom: 3.5pt;
}

li > p {
    margin-bottom: 3pt;
}

hr {
    border: none;
    border-top: 0.6pt solid #cbd5e1;
    margin: 10pt 0;
}

.meta-block {
    background: #f8fafc;
    border: 0.6pt solid #e2e8f0;
    border-radius: 4pt;
    padding: 7pt 10pt;
    margin: 0 0 11pt 0;
    font-size: 8.4pt;
    line-height: 1.5;
}

.meta-block ul {
    margin: 0;
    padding-left: 13pt;
}

.meta-block li {
    margin-bottom: 2pt;
}

code {
    font-family: "DejaVu Sans Mono", "Noto Sans Mono CJK SC", monospace;
    font-size: 8pt;
    background: #f1f5f9;
    color: #0f172a;
    padding: 0.8pt 3pt;
    border-radius: 2.5pt;
}

pre {
    background: #f8fafc;
    border: 0.6pt solid #cbd5e1;
    border-radius: 4pt;
    padding: 6pt 8pt;
    margin: 5pt 0 9pt 0;
    overflow-x: hidden;
    break-inside: avoid;
}

pre code {
    background: transparent;
    padding: 0;
    font-size: 7.0pt;
    line-height: 1.38;
    white-space: pre-wrap;
    word-break: break-word;
}

table {
    width: 100%;
    border-collapse: collapse;
    margin: 8pt 0 11pt 0;
    font-size: 7.15pt;
    line-height: 1.32;
    table-layout: auto;
    break-inside: avoid;
}

table.long-table {
    break-inside: auto;
}

thead {
    display: table-header-group;
}

tr {
    break-inside: avoid;
}

th {
    background: #f1f5f9;
    color: #0f172a;
    font-weight: 700;
    padding: 4.5pt 3.5pt;
    border-top: 1.2pt solid #334155;
    border-bottom: 1pt solid #475569;
    text-align: center;
    vertical-align: middle;
}

td {
    padding: 3.8pt 3.5pt;
    border-bottom: 0.45pt solid #e2e8f0;
    text-align: center;
    vertical-align: middle;
}

th:first-child, td:first-child {
    text-align: left;
    padding-left: 4.5pt;
}

tbody tr:nth-child(even) {
    background: #fafbfc;
}

tbody tr:last-child td {
    border-bottom: 1.1pt solid #334155;
}

table code {
    font-size: 6.8pt;
    padding: 0.3pt 2pt;
    background: #eef2f6;
}

figure {
    margin: 10pt 0 12pt 0;
    padding: 0;
    text-align: center;
    break-inside: avoid;
}

figure img {
    max-width: 100%;
    max-height: 205mm;
    width: auto;
    height: auto;
    border: 0.5pt solid #e2e8f0;
    border-radius: 3pt;
    display: block;
    margin: 0 auto;
}

figure.tall-gallery img {
    max-height: 172mm;
}

figure.model-gallery img {
    max-height: 148mm;
}

figcaption {
    margin-top: 4.5pt;
    font-size: 8.2pt;
    color: #475569;
    text-align: center;
}

.math {
    font-family: "DejaVu Serif", "Noto Serif CJK SC", Georgia, serif;
    font-size: 9pt;
    white-space: nowrap;
}

.math-rm {
    font-style: normal;
    font-family: "DejaVu Sans", "Noto Sans CJK SC", sans-serif;
    font-size: 8.5pt;
}

.math i {
    font-style: italic;
}

.note-line {
    font-size: 8.2pt;
    color: #475569;
    margin-top: -4pt;
    margin-bottom: 9pt;
}
"""


def _latex_inline_to_html(expr: str) -> str:
    s = expr.strip()
    s = s.replace(r"\|", "‖")
    s = s.replace(r"\{", "{")
    s = s.replace(r"\}", "}")
    s = s.replace(r"\times", " × ")
    s = s.replace(r"\in", " ∈ ")
    s = s.replace(r"\ge", " ≥ ")
    s = s.replace(r"\le", " ≤ ")
    s = s.replace(r"\Delta", "Δ")
    s = s.replace(r"\sigma", "σ")
    s = s.replace(r"\tau", "τ")
    s = s.replace(r"\bmod", " <span class=\"math-rm\">mod</span> ")
    s = re.sub(r"\\text\{([^}]+)\}", r'<span class="math-rm">\1</span>', s)
    s = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"\^([A-Za-z0-9\-])", r"<sup>\1</sup>", s)
    s = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    # Collapse extra spaces around operators cleanly
    s = re.sub(r"\s{2,}", " ", s)
    return f'<span class="math">{s}</span>'


def _replace_math_outside_code(md_text: str) -> str:
    """Convert inline $...$ outside fenced code blocks and inline backticks."""
    out_lines = []
    in_fence = False
    for line in md_text.splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            out_lines.append(line)
            continue
        if in_fence:
            out_lines.append(line)
            continue

        # Split line by inline backtick spans so code spans are untouched
        parts = re.split(r"(`[^`]+`)", line)
        new_parts = []
        for idx, part in enumerate(parts):
            if idx % 2 == 1:
                new_parts.append(part)
            else:
                part = re.sub(
                    r"\$([^$\n]+?)\$",
                    lambda m: _latex_inline_to_html(m.group(1)),
                    part,
                )
                new_parts.append(part)
        out_lines.append("".join(new_parts))
    return "".join(out_lines)


def _postprocess_html(html_body: str, md_dir: Path) -> str:
    # Wrap metadata bullet list right after <h1> into a clean card
    html_body = re.sub(
        r"(<h1>.*?</h1>\s*)(<ul>.*?</ul>)\s*<hr\s*/?>",
        r'\1<div class="meta-block">\2</div>',
        html_body,
        count=1,
        flags=re.DOTALL,
    )

    # Convert standalone image paragraphs into <figure> with numbered captions
    fig_counter = 0

    def _img_to_figure(match: re.Match) -> str:
        nonlocal fig_counter
        fig_counter += 1
        img_tag = match.group(1)
        alt_m = re.search(r'alt="([^"]*)"', img_tag)
        src_m = re.search(r'src="([^"]*)"', img_tag)
        alt = alt_m.group(1) if alt_m else ""
        src = src_m.group(1) if src_m else ""
        abs_src = (md_dir / src).resolve().as_uri() if src and not src.startswith(("http", "file:")) else src
        img_fixed = re.sub(r'src="[^"]*"', f'src="{abs_src}"', img_tag)
        if "fig6_" in src or "fig10_" in src:
            cls = ' class="tall-gallery"'
        elif "gallery_" in src:
            cls = ' class="model-gallery"'
        else:
            cls = ""
        caption = f"图 {fig_counter}：{alt}" if alt else f"图 {fig_counter}"
        return f"<figure{cls}>{img_fixed}<figcaption>{caption}</figcaption></figure>"

    html_body = re.sub(
        r"<p>\s*(<img\b[^>]+/?>)\s*</p>",
        _img_to_figure,
        html_body,
    )

    # Allow tall tables (>= 12 rows) to split cleanly across pages with repeating headers
    def _tag_long_table(match: re.Match) -> str:
        tbl = match.group(0)
        if len(re.findall(r"<tr\b", tbl)) >= 12:
            return tbl.replace("<table>", '<table class="long-table">', 1)
        return tbl

    html_body = re.sub(r"<table>.*?</table>", _tag_long_table, html_body, flags=re.DOTALL)

    # Keep short intro paragraphs glued to following small tables or figures
    html_body = re.sub(
        r"<p>((?:(?!</p>).){1,220})</p>(\s*<table>)",
        r'<p class="keep-with-next">\1</p>\2',
        html_body,
        flags=re.DOTALL,
    )

    # Style italic parenthetical footnote paragraphs cleanly
    html_body = re.sub(
        r"<p><em>(\([^<]+\))</em></p>",
        r'<p class="note-line">\1</p>',
        html_body,
    )

    return html_body


def build_pdf(
    md_path: Path,
    pdf_path: Path,
    title: str | None = None,
    header: str | None = None,
) -> None:
    raw_md = md_path.read_text(encoding="utf-8")
    if title is None:
        m = re.search(r"^#\s+(.+)$", raw_md, flags=re.MULTILINE)
        title = m.group(1).strip() if m else "TurboRAS 技术报告"
    if header is None:
        header = "TurboRAS 技术报告 · 扩散模型稀疏推理算法与系统联合优化"
    css_rendered = CSS.replace("__RUNNING_HEADER__", header.replace('"', '\\"'))

    md_with_math = _replace_math_outside_code(raw_md)
    html_body = markdown.markdown(
        md_with_math,
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    html_body = _postprocess_html(html_body, md_path.parent)

    full_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>{title}</title>
<style>{css_rendered}</style>
</head>
<body>
{html_body}
</body>
</html>
"""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    weasyprint.HTML(string=full_html, base_url=str(md_path.parent.resolve())).write_pdf(str(pdf_path))
    print(f"Wrote PDF: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--md", type=Path, default=Path("docs/technical_report.md"))
    parser.add_argument("--out", type=Path, default=Path("docs/technical_report.pdf"))
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--header", type=str, default=None)
    args = parser.parse_args()
    build_pdf(args.md, args.out, title=args.title, header=args.header)


if __name__ == "__main__":
    main()
