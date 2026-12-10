"""The whole-page reader's literal text and inline HTML table format."""

from html import unescape
import re
from xml.etree.ElementTree import ParseError

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException

from heocr.contract import Block, Cell, MAX_SPAN

_TABLE = re.compile(r"(<table\b[^>]*>.*?</table\s*>)", re.IGNORECASE | re.DOTALL)
_TAG = re.compile(r"<[/!]?[a-zA-Z][^>]*>")
_GROUPS = {"thead", "tbody", "tfoot"}


def _span(value: str) -> int:
    if not re.fullmatch(r"[1-9][0-9]{0,3}", value) or int(value) > MAX_SPAN:
        raise ValueError("invalid table span")
    return int(value)


def _children(node):
    if (node.text or "").strip() or any((child.tail or "").strip() for child in node):
        raise ValueError("table text outside a cell")
    return list(node)


def _cell(node) -> Cell:
    if node.tag not in {"td", "th"} or node.attrib.keys() - {"rowspan", "colspan"}:
        raise ValueError("invalid table cell")
    text = [node.text or ""]
    for child in node:
        if child.tag != "br" or child.attrib or child.text or len(child):
            raise ValueError("unsupported markup in a cell")
        text.extend(("\n", child.tail or ""))
    return Cell("".join(text), colspan=_span(node.get("colspan", "1")), rowspan=_span(node.get("rowspan", "1")))


def _table(fragment: str) -> Block:
    # Only the model's small HTML vocabulary is accepted. Keep malformed output as flagged text.
    if re.search(r"<[!?]", fragment):
        raise ValueError("unexpected declaration in a table")
    root = ElementTree.fromstring(re.sub(r"<br\s*/?>", "<br/>", fragment), forbid_dtd=True)
    direction = root.get("dir", "rtl")
    if root.tag != "table" or root.attrib.keys() - {"dir"} or direction not in {"rtl", "ltr"}:
        raise ValueError("invalid table")
    rows = []
    for child in _children(root):
        rows.extend(_children(child) if child.tag in _GROUPS and not child.attrib else [child])
    if not rows or any(row.tag != "tr" or row.attrib for row in rows):
        raise ValueError("invalid table rows")
    cells = [[_cell(cell) for cell in _children(row)] for row in rows]
    if not any(cells) or any(cell.rowspan > len(cells) - index for index, row in enumerate(cells) for cell in row):
        raise ValueError("invalid merged rows")
    # Reuse the exporter's placement and put the implied continuations in the JSON record too.
    from heocr.docx.writer import _grid

    grid = _grid(cells)
    if any(sum(span for _, _, span in row) > 1024 for row in grid):
        raise ValueError("table exceeds the column limit")
    rows = [
        [cell if cell is not None else Cell("", colspan=span, flags=["merged_above"] if kind == "continue" else [])
         for kind, cell, span in row]
        for row in grid
    ]
    return Block("table", cells=rows, direction=direction)


def transcription(text: str) -> tuple[list[Block], bool]:
    """Preserve reading order and return whether any markup fell outside the output format."""
    blocks = []
    invalid = False
    for index, fragment in enumerate(_TABLE.split(text)):
        if index % 2:
            try:
                blocks.append(_table(fragment))
                continue
            except (ParseError, ValueError, DefusedXmlException):
                invalid = True
        elif _TAG.search(fragment):
            invalid = True
        blocks.extend(Block("text", unescape(part.strip())) for part in re.split(r"\n\s*\n", fragment) if part.strip())
    return blocks, invalid
