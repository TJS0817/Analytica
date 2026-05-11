"""Utility helpers for safe execution and report export generation."""

from __future__ import annotations

import ast
import traceback
from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def _strip_code_fences(code: str) -> str:
    """Remove Markdown code fences from generated code."""
    cleaned = code.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines)
    return cleaned.strip()


def _validate_ast(code: str) -> None:
    """Reject obviously unsafe syntax before executing AI-generated code."""
    blocked_calls = {"eval", "exec", "open", "compile", "__import__", "input"}
    blocked_methods = {
        "eval",
        "query",
        "read_clipboard",
        "read_csv",
        "read_excel",
        "read_feather",
        "read_fwf",
        "read_hdf",
        "read_html",
        "read_json",
        "read_orc",
        "read_parquet",
        "read_pickle",
        "read_sas",
        "read_spss",
        "read_sql",
        "read_sql_query",
        "read_sql_table",
        "read_stata",
        "read_table",
        "to_clipboard",
        "to_csv",
        "to_excel",
        "to_feather",
        "to_gbq",
        "to_hdf",
        "to_html",
        "to_json",
        "to_latex",
        "to_markdown",
        "to_orc",
        "to_parquet",
        "to_pickle",
        "to_sql",
        "to_stata",
        "write_html",
        "write_image",
        "write_json",
    }
    tree = ast.parse(code, mode="exec")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("Import statements are not allowed in generated code.")

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in blocked_calls:
                raise ValueError(
                    f"Blocked unsafe function call detected: {node.func.id}"
                )

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in blocked_methods or node.func.attr.startswith("write_"):
                raise ValueError(
                    f"Blocked unsafe method call detected: {node.func.attr}"
                )

        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("Dunder attribute access is not allowed.")


def safe_execute(code: str, df: pd.DataFrame) -> dict[str, Any]:
    """Execute AI-generated Plotly code with restricted globals and local scope."""
    cleaned_code = _strip_code_fences(code)

    local_scope: dict[str, Any] = {
        "df": df.copy(),
        "pd": pd,
        "px": px,
        "go": go,
        "figures": [],
    }

    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "Exception": Exception,
        "TypeError": TypeError,
        "tuple": tuple,
        "ValueError": ValueError,
        "zip": zip,
    }

    global_scope = {"__builtins__": safe_builtins}

    try:
        if not cleaned_code:
            raise ValueError("No code was provided for execution.")

        _validate_ast(cleaned_code)
        compiled_code = compile(cleaned_code, "<analytica_generated>", "exec")
        exec(compiled_code, global_scope, local_scope)

        figures: list[go.Figure] = []
        seen_ids: set[int] = set()

        if isinstance(local_scope.get("figures"), list):
            for item in local_scope["figures"]:
                if isinstance(item, go.Figure) and id(item) not in seen_ids:
                    figures.append(item)
                    seen_ids.add(id(item))

        for value in local_scope.values():
            if isinstance(value, go.Figure) and id(value) not in seen_ids:
                figures.append(value)
                seen_ids.add(id(value))

        return {
            "success": True,
            "figures": figures,
            "locals": local_scope,
            "error": None,
            "traceback": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "figures": [],
            "locals": local_scope,
            "error": f"{exc.__class__.__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def _parse_markdown_sections(markdown_text: str) -> list[tuple[str, str]]:
    """Convert simple Markdown into a lightweight structured representation."""
    sections: list[tuple[str, str]] = []

    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        if not line:
            sections.append(("spacer", ""))
            continue

        if line.startswith("### "):
            sections.append(("heading3", line[4:].strip()))
        elif line.startswith("## "):
            sections.append(("heading2", line[3:].strip()))
        elif line.startswith("# "):
            sections.append(("heading1", line[2:].strip()))
        elif line.startswith("- "):
            sections.append(("bullet", line[2:].strip()))
        else:
            sections.append(("paragraph", line))

    return sections


def generate_report_docx(
    report_markdown: str,
    title: str,
    dataset_name: str,
) -> bytes:
    """Generate a DOCX report from Markdown-like content."""
    from docx import Document

    document = Document()
    document.core_properties.title = title
    document.core_properties.subject = dataset_name

    title_paragraph = document.add_heading(title, level=0)
    title_paragraph.alignment = 1
    document.add_paragraph(f"Dataset: {dataset_name}")

    for section_type, text in _parse_markdown_sections(report_markdown):
        if section_type == "spacer":
            document.add_paragraph("")
        elif section_type == "heading1":
            document.add_heading(text, level=1)
        elif section_type == "heading2":
            document.add_heading(text, level=2)
        elif section_type == "heading3":
            document.add_heading(text, level=3)
        elif section_type == "bullet":
            document.add_paragraph(text, style="List Bullet")
        else:
            document.add_paragraph(text)

    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def generate_report_pdf(
    report_markdown: str,
    title: str,
    dataset_name: str,
) -> bytes:
    """Generate a styled PDF report from Markdown-like content."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AnalyticaTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#0f172a"),
        fontSize=20,
        leading=24,
        spaceAfter=18,
    )
    meta_style = ParagraphStyle(
        "AnalyticaMeta",
        parent=styles["Normal"],
        textColor=colors.HexColor("#475569"),
        fontSize=10,
        leading=14,
        spaceAfter=14,
    )
    heading1_style = ParagraphStyle(
        "AnalyticaHeading1",
        parent=styles["Heading1"],
        textColor=colors.HexColor("#0f172a"),
        fontSize=15,
        leading=18,
        spaceBefore=10,
        spaceAfter=8,
    )
    heading2_style = ParagraphStyle(
        "AnalyticaHeading2",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#0f172a"),
        fontSize=13,
        leading=16,
        spaceBefore=8,
        spaceAfter=6,
    )
    paragraph_style = ParagraphStyle(
        "AnalyticaParagraph",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=15,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=7,
    )
    bullet_style = ParagraphStyle(
        "AnalyticaBullet",
        parent=paragraph_style,
        leftIndent=14,
        bulletIndent=4,
    )

    story: list[Any] = [
        Paragraph(escape(title), title_style),
        Paragraph(f"Dataset: {escape(dataset_name)}", meta_style),
        Spacer(1, 6),
    ]

    for section_type, text in _parse_markdown_sections(report_markdown):
        escaped_text = escape(text)
        if section_type == "spacer":
            story.append(Spacer(1, 8))
        elif section_type == "heading1":
            story.append(Paragraph(escaped_text, heading1_style))
        elif section_type == "heading2":
            story.append(Paragraph(escaped_text, heading2_style))
        elif section_type == "heading3":
            story.append(Paragraph(escaped_text, heading2_style))
        elif section_type == "bullet":
            story.append(Paragraph(escaped_text, bullet_style, bulletText="-"))
        else:
            story.append(Paragraph(escaped_text, paragraph_style))

    document.build(story)
    return buffer.getvalue()
