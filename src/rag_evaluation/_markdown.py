"""Small helpers to write Markdown tables."""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def cell(text: str) -> str:
    """Escape ``text`` so that it stays inside one table cell."""
    return " ".join(text.replace("\\", "\\\\").replace("|", "\\|").split())


def table(header: Sequence[str], rows: Iterable[Sequence[str]], *, text_columns: int) -> str:
    """Render a table whose first ``text_columns`` are left-aligned and the rest right-aligned."""
    align = ["---" if i < text_columns else "---:" for i in range(len(header))]
    lines = [[cell(item) for item in header], align]
    lines.extend([cell(item) for item in row] for row in rows)
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)
