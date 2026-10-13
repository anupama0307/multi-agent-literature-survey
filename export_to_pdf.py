#!/usr/bin/env python3
"""
export_to_pdf.py — Convert Academic Literature Survey Markdown to Professional PDF
===================================================================================
Uses ReportLab to convert Markdown reports into publication-quality academic PDFs.
Includes:
  • Cover / Header banner with Team & Course metadata
  • Professional academic typography & palette
  • Numbered headings & clear section flow
  • Styled bullet points & paper review cards
  • Running header & dynamic page numbering ("Page X of Y")
"""

import os
import re
import sys
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas to dynamically compute and display total page count."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748b"))

        # Running Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 750, "Multi-Agent Academic Literature Survey — Team 01 (23CSE401)")
            self.setStrokeColor(colors.HexColor("#e2e8f0"))
            self.setLineWidth(0.5)
            self.line(54, 742, letter[0] - 54, 742)

        # Running Footer (all pages)
        self.setStrokeColor(colors.HexColor("#e2e8f0"))
        self.setLineWidth(0.5)
        self.line(54, 45, letter[0] - 54, 45)
        self.drawString(54, 32, "Foundations of Artificial Intelligence · Automated Survey Report")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(letter[0] - 54, 32, page_str)
        self.restoreState()


def clean_markdown_inline(text: str) -> str:
    """Convert common inline markdown tags to ReportLab XML tags."""
    # Escape XML ampersands that aren't entities
    text = re.sub(r"&(?!(amp|lt|gt|quot|apos);)", "&amp;", text)
    # Bold + Italic: ***text***
    text = re.sub(r"\*\*\*(.*?)\*\*\*", r"<b><i>\1</i></b>", text)
    # Bold: **text**
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    # Italic: *text* or _text_
    text = re.sub(r"\*(.*?)\*", r"<i>\1</i>", text)
    text = re.sub(r"(?<!\w)_(.*?)_(?!\w)", r"<i>\1</i>", text)
    # Inline code: `code`
    text = re.sub(r"`(.*?)`", r'<font face="Courier" color="#1e293b">\1</font>', text)
    return text


def markdown_to_pdf(md_path: Path, output_pdf_path: Path) -> Path:
    """Parse a literature survey Markdown file and output a styled PDF."""
    if not md_path.exists():
        raise FileNotFoundError(f"Markdown file not found: {md_path}")

    with open(md_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    doc = SimpleDocTemplate(
        str(output_pdf_path),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=25,
        textColor=colors.HexColor("#0f172a"),
        alignment=TA_LEFT,
        spaceAfter=8,
    )

    meta_style = ParagraphStyle(
        "DocMeta",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#475569"),
        spaceAfter=15,
    )

    h1_style = ParagraphStyle(
        "Heading1",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#1e3a8a"),  # Deep Navy
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True,
    )

    h2_style = ParagraphStyle(
        "Heading2",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#334155"),
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True,
    )

    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#1e293b"),
        alignment=TA_JUSTIFY,
        spaceAfter=7,
    )

    bullet_style = ParagraphStyle(
        "BulletText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
        leftIndent=15,
        spaceAfter=4,
    )

    callout_style = ParagraphStyle(
        "CalloutText",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#334155"),
    )

    story = []

    # Metadata banner block
    meta_box_data = [
        [
            Paragraph(
                "<b>TEAM 01 — 23CSE401 FOUNDATIONS OF ARTIFICIAL INTELLIGENCE</b><br/>"
                "<font color='#64748b'>Multi-Agent Academic Literature Survey Pipeline</font>",
                meta_style,
            )
        ]
    ]
    meta_table = Table(meta_box_data, colWidths=[letter[0] - 108])
    meta_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LINELEFT", (0, 0), (0, 0), 3.5, colors.HexColor("#2563eb")),
        ])
    )
    story.append(meta_table)
    story.append(Spacer(1, 12))

    lines = raw_text.splitlines()
    i = 0
    in_title = False

    while i < len(lines):
        line = lines[i].strip()

        if not line:
            i += 1
            continue

        # Document Title (# Title)
        if line.startswith("# ") and not in_title:
            in_title = True
            title_text = clean_markdown_inline(line[2:].strip())
            story.append(Paragraph(title_text, title_style))
            story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2563eb"), spaceAfter=12))
            i += 1
            continue

        # Major Headings (## Heading)
        if line.startswith("## "):
            heading_text = clean_markdown_inline(line[3:].strip())
            story.append(Spacer(1, 6))
            story.append(Paragraph(heading_text, h1_style))
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cbd5e1"), spaceAfter=6))
            i += 1
            continue

        # Sub Headings (### Heading)
        if line.startswith("### "):
            sub_text = clean_markdown_inline(line[4:].strip())
            story.append(Spacer(1, 4))
            story.append(Paragraph(sub_text, h2_style))
            i += 1
            continue

        # Bullet lists (- item or * item)
        if line.startswith("- ") or line.startswith("* "):
            bullet_content = clean_markdown_inline(line[2:].strip())
            bullet_text = f"•&nbsp;&nbsp;{bullet_content}"
            story.append(Paragraph(bullet_text, bullet_style))
            i += 1
            continue

        # Regular Paragraph text
        # Accumulate multi-line paragraphs
        para_lines = [clean_markdown_inline(line)]
        while i + 1 < len(lines) and lines[i + 1].strip() and not lines[i + 1].strip().startswith(("#", "-", "*")):
            i += 1
            para_lines.append(clean_markdown_inline(lines[i].strip()))

        para_text = " ".join(para_lines)
        story.append(Paragraph(para_text, body_style))
        i += 1

    doc.build(story, canvasmaker=NumberedCanvas)
    return output_pdf_path


def main():
    if len(sys.argv) > 1:
        md_file = Path(sys.argv[1])
    else:
        # Default: latest modified final_literature_survey.md in outputs/
        reports = list(Path("outputs").glob("**/final_literature_survey.md"))
        if not reports:
            print("No final_literature_survey.md found in outputs/")
            sys.exit(1)
        reports.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        md_file = reports[0]

    out_pdf = md_file.parent / (md_file.stem + ".pdf")
    print(f"Converting: {md_file}")
    print(f"Target PDF: {out_pdf}")

    pdf_path = markdown_to_pdf(md_file, out_pdf)
    print(f"✓ Successfully generated PDF: {pdf_path}")
    print(f"File size: {os.path.getsize(pdf_path):,} bytes")


if __name__ == "__main__":
    main()
