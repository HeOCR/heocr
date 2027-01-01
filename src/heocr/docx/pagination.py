"""Keep the context of a table when Word paginates it."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from heocr.contract import Block


# A PDF grid often has no semantic header. Require a band of short labels
# and either several field names or numbers in the following rows.
_LABEL = re.compile(
    r"\b(?:שם|מספר|מס|פריט|תיאור|סכום|מחיר|כמות|תאריך|סוג|יחידה|מועד|הערות|שיעור|יום|כתובת|שלב|סעיף|תשלום|התעריף|"
    r"item|name|description|quantity|amount|price|date|total)\b", re.I,
)


def _inferred_headers(rows) -> int:
    if len(rows) < 3:
        return 0
    first = rows[0]
    labels = [cell.text.strip() for cell in first if cell.text.strip()]
    if len(labels) < max(2, len(first) - 1):
        return 0
    # A year band above column names describes the groups, not a data row.
    if (len(rows) >= 4 and all(c.colspan > 1 for c in first)
            and all(re.fullmatch(r"(?:19|20)\d{2}", s) for s in labels)
            and len(rows[1]) == sum(c.colspan for c in first)
            and all(any(c.isalpha() for c in cell.text) for cell in rows[1])
            and sum(bool(_LABEL.search(cell.text)) for cell in rows[1]) >= 2):
        return 2
    if any(len(s) > 55 or any(c.isdigit() for c in s) or s.endswith(":") for s in labels):
        return 0
    named = sum(bool(_LABEL.search(s)) for s in labels)
    values = sum(any(c.isdigit() for cell in row for c in cell.text) for row in rows[1:5])
    if not named or (named == 1 and values < 2):
        return 0
    if all(c.colspan == c.rowspan == 1 for c in first):
        return 1
    if (len(rows) >= 4 and any(c.colspan > 1 for c in first)
            and any(c.rowspan == 2 for c in first)
            and not any(c.isdigit() for cell in rows[1] for c in cell.text)):
        return 2
    return 0


def header_count(block: Block) -> int:
    rows = block.cells or []
    count = block.header_rows or (_inferred_headers(rows) if block.bbox else 0)
    if not 0 < count < len(rows):
        return 0
    # A repeating band must not cut a vertical merge in two.
    if any(i + c.rowspan > count for i, row in enumerate(rows[:count]) for c in row):
        return 0
    return count


_TITLE = re.compile(r"^(?:טבלה|טבלת|לוח|נספח|table|schedule)\b", re.I)
_UNITS = re.compile(r'^[(\[]?\s*(?:ב?(?:אלפי|מיליוני|יחידות|אחוזים|ש[״"]ח)|units?|in (?:thousands|millions)|NIS|USD|EUR)\b', re.I)
_NOTE = re.compile(r"^(?:מקור(?:ות)?|הער(?:ה|ות)|sources?|notes?)\s*[:\-–]", re.I)


def _near(line: Block, table: Block, *, below: bool) -> bool:
    if (line.kind not in ("text", "heading", "paragraph") or not line.text.strip()
            or (line.page, line.slide, line.half) != (table.page, table.slide, table.half)):
        return False
    if not (line.bbox and table.bbox):
        return True
    x, y, right, bottom = line.bbox
    left, top, end, base = table.bbox
    gap = y - base if below else top - bottom
    return min(end, right) > max(left, x) and -2 <= gap <= 3 * (bottom - y)


def _title(line: Block, table: Block) -> bool:
    text = line.text.strip()
    if len(text) > 110 or "\n" in text or _NOTE.match(text):
        return False
    if line.kind == "heading" or _TITLE.match(text):
        return True
    if not (line.bbox and table.bbox and any(c.isalpha() for c in text)):
        return False
    if text.endswith(":"):
        return len(text.split()) <= 10
    # The centres differ by at most 7.5% of the table width.
    offset = abs(sum(line.bbox[::2]) - sum(table.bbox[::2]))
    return offset <= .15 * (table.bbox[2] - table.bbox[0]) and not text.endswith((".", "?", "!"))


def landscape_groups(body: list[Block], wide: list[int]) -> dict[int, int]:
    """Map each landscape block to its table. Keep consecutive tables distinct."""
    groups = {i: i for i in wide}
    for i in wide:
        table = body[i]
        j = i - 1
        if (j >= 0 and _near(body[j], table, below=False) and len(body[j].text) <= 60
                and (_UNITS.match(body[j].text.strip()) or body[j].text.strip(" ()[]") in {"₪", "$", "€", "%"})):
            groups[j] = i
            j -= 1
        if (j >= 0 and j not in groups and _near(body[j], body[j + 1], below=False)
                and _title(body[j], table)):
            groups[j] = i
        if i + 1 < len(body):
            line = body[i + 1]
            if _near(line, table, below=True) and _NOTE.match(line.text.strip()):
                groups[i + 1] = i
    return groups
