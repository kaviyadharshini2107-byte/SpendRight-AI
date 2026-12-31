"""Build report/SpendRight_Report.pdf from report/REPORT.md and outputs/results.md."""
import re
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table

ROOT = Path(__file__).parent
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"  # DejaVu ships with matplotlib and has ₹
for name, file in (("DV", "DejaVuSans"), ("DVB", "DejaVuSans-Bold"), ("DVM", "DejaVuSansMono")):
    pdfmetrics.registerFont(TTFont(name, str(FONTS / f"{file}.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB")

BODY = ParagraphStyle("b", fontName="DV", fontSize=9.5, leading=12.6, spaceAfter=4)
STYLES = {"# ": ParagraphStyle("1", BODY, fontName="DVB", fontSize=15, leading=19),
          "## ": ParagraphStyle("2", BODY, fontName="DVB", fontSize=12, leading=16, spaceBefore=6),
          "### ": ParagraphStyle("3", BODY, fontName="DVB", fontSize=10, spaceBefore=4)}
CELL = ParagraphStyle("c", fontName="DV", fontSize=7, leading=8.6)
WIDTH = A4[0] - 84
CHARTS = {"### Checks 1 and 2": "check12_errors.png", "### Check 3": "check3_calibration.png",
          "### Check 4": "check4_backtest.png"}


def md_tables(text: str) -> list:
    return [b.strip() for b in re.findall(r"(?:^\|.*\n?)+", text, re.M)]


def fill() -> str:
    text = (ROOT / "report" / "REPORT.md").read_text(encoding="utf-8")
    results = (ROOT / "outputs" / "results.md").read_text(encoding="utf-8")
    tables = md_tables(results)
    text = re.sub(r"\{\{table:(\d+)\}\}", lambda m: tables[int(m.group(1))], text)
    if (ROOT / "outputs" / "llm_guesses.csv").exists():
        note = "The language-model baseline is included in the tables above."
    else:
        note = ("**Not yet run:** the problem statement also asks for a language-model baseline. "
                "llm_baseline.py implements it, but no model was called for these results. Baseline (b) is a "
                "rule-based proxy, not a language model.")
    return text.replace("{{llm}}", note)


def inline(s: str) -> str:
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)


def table(lines: list) -> Table:
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines if not ln.startswith("|---")]
    n = len(rows[0])
    first = 0.22 if n > 7 else 0.30 if n > 4 else 0.40
    cell = ParagraphStyle("n", CELL, fontSize=6.3, leading=7.8) if n > 7 else CELL
    widths = [WIDTH * first] + [WIDTH * (1 - first) / (n - 1)] * (n - 1)
    data = [[Paragraph(f"<b>{inline(c)}</b>" if i == 0 else inline(c), cell) for c in r] for i, r in enumerate(rows)]
    return Table(data, colWidths=widths, repeatRows=1, spaceAfter=7, style=[
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d6d3d1")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f5f5f4")),
        ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)])


def main() -> None:
    lines, story, i = fill().split("\n"), [], 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            j = lines.index("```", i + 1)
            story.append(Preformatted("\n".join(lines[i + 1:j]), ParagraphStyle("m", fontName="DVM", fontSize=7.6, leading=9.4, spaceAfter=6)))
            i = j
        elif ln.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            story.append(table(lines[i:j]))
            i = j - 1
        elif ln.startswith("#"):
            key = ln[:ln.index(" ") + 1]
            story.append(Paragraph(inline(ln[len(key):]), STYLES[key]))
            chart = next((f for h, f in CHARTS.items() if ln.startswith(h)), None)
            if chart and (ROOT / "outputs" / chart).exists():
                img = Image(str(ROOT / "outputs" / chart))
                scale = WIDTH * 0.68 / img.imageWidth
                img.drawWidth, img.drawHeight = img.imageWidth * scale, img.imageHeight * scale
                story += [img, Spacer(1, 4)]
        elif ln.startswith("- "):
            story.append(Paragraph("• " + inline(ln[2:]), BODY))
        elif ln.strip():
            story.append(Paragraph(inline(ln), BODY))
        i += 1
    pages = []
    doc = SimpleDocTemplate(str(ROOT / "report" / "SpendRight_Report.pdf"), pagesize=A4, leftMargin=42,
                            rightMargin=42, topMargin=36, bottomMargin=36, title="SpendRight AI report")
    mark = lambda c, d: (pages.append(1), c.setFont("DV", 7), c.drawRightString(A4[0] - 42, 20, str(d.page)))
    doc.build(story, onFirstPage=mark, onLaterPages=mark)
    print(f"Report written: {len(pages)} pages")


if __name__ == "__main__":
    main()
