"""Build contribution_report.pdf in the repository root from docs/contribution_report_draft.md.

The Markdown file is the source of truth: edit the table and the statements there, then run
    python scripts/make_contribution_pdf.py
Requires reportlab (pip install reportlab). The PDF ends with a confirmation table that every member signs.
"""

import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "contribution_report_draft.md"
OUTPUT = ROOT / "contribution_report.pdf"


def parse(text: str) -> tuple[list[list[str]], list[str], list[str]]:
    """Return (table rows including header, statement paragraphs, intro paragraphs)."""
    rows, statements, intro = [], [], []
    section = "intro"
    for line in text.splitlines():
        if line.startswith("## Statements"):
            section = "statements"
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not set("".join(cells)) <= set("-: "):
                rows.append(cells)
        elif section == "statements" and line.startswith("- "):
            statements.append(line[2:].strip())
        elif section == "statements" and line.startswith("  ") and statements:
            statements[-1] += " " + line.strip()
        elif section == "intro" and line.strip() and not line.startswith("#") and not rows:
            intro.append(line.strip())
    return rows, statements, intro


def para(text: str, style: ParagraphStyle) -> Paragraph:
    text = escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return Paragraph(text, style)


def main() -> None:
    rows, statements, intro = parse(SOURCE.read_text(encoding="utf-8"))
    base = getSampleStyleSheet()
    cell = ParagraphStyle("cell", parent=base["BodyText"], fontSize=8, leading=9.6)
    head = ParagraphStyle("head", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
    body = ParagraphStyle("body", parent=base["BodyText"], fontSize=9, leading=12)

    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=landscape(A4), leftMargin=10 * mm, rightMargin=10 * mm,
        topMargin=10 * mm, bottomMargin=10 * mm, title="DocVision contribution report",
        author="DocVision team",
    )
    story = [Paragraph("DocVision: contribution report", base["Title"])]
    story += [para(t, body) for t in intro[1:]] + [Spacer(1, 4 * mm)]

    data = [[para(c, head) for c in rows[0]]]
    data += [[para(c, cell) for c in r] for r in rows[1:]]
    widths = [28, 28, 70, 40, 50, 30, 30]
    scale = (277 * mm) / (sum(widths) * mm)
    table = Table(data, colWidths=[w * mm * scale for w in widths], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b6f6a")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f6")]),
    ]))
    story += [table, PageBreak(), Paragraph("Statements", base["Heading2"])]
    story += [para(s, body) for s in statements]
    story += [Spacer(1, 8 * mm), Paragraph("Confirmation by all members", base["Heading2"])]
    sign = [["Member", "Signature or confirmation message", "Date"]]
    sign += [[r[0], "", ""] for r in rows[1:]]
    sign_table = Table(sign, colWidths=[70 * mm, 140 * mm, 40 * mm], rowHeights=[8 * mm] + [12 * mm] * (len(sign) - 1))
    sign_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eeee")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(sign_table)
    doc.build(story)
    print(f"Wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()