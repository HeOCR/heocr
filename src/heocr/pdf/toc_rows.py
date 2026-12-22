"""A table of contents is a list, not a table.

On a scan, a contents page (section number, title, dot leaders, page number) is found by the unruled-table
detector, because its rows line up in three columns. Its rows are entries of one list; an ordinary table
only ever shares this shape by accident. ``toc_tables_to_lists`` replaces such a table by one ``list_item``
block per row: the section number as the label, the title and page number as the text. A table counts as a
contents table only when every row is ``number | title | page``, there are at least three rows, and the
page numbers never go down (a table of contents is in page order; a numbered data table rarely is).
"""
import re

from heocr.contract import Block

MIN_ROWS = 3
_LABEL = re.compile(r"\d{1,2}(?:\.\d{1,2})*\.?")
_PAGE = re.compile(r"\d{1,3}")
_LETTERS = re.compile(r"[^\W\d_]{2}")


def _entries(block: Block):
    rows = block.cells or []
    if len(rows) < MIN_ROWS or any(len(row) != 3 or any(c.colspan != 1 or c.rowspan != 1 for c in row) for row in rows):
        return None
    out = []
    for first, title, last in rows:
        label, name, page = first.text.strip(), title.text.strip(), last.text.strip()
        if not (_LABEL.fullmatch(label) and _PAGE.fullmatch(page) and _LETTERS.search(name)):
            return None
        out.append((label, name, page, [first, title, last]))
    pages = [int(e[2]) for e in out]
    if any(b < a for a, b in zip(pages, pages[1:])):
        return None
    return out


def _box(cells):
    boxes = [c.bbox for c in cells if c.bbox]
    if len(boxes) != len(cells):
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def toc_tables_to_lists(blocks: list[Block], first: int) -> int:
    """Replace contents-shaped table blocks in ``blocks[first:]`` by list items, in place; return how many tables."""
    changed = 0
    index = first
    while index < len(blocks):
        block = blocks[index]
        entries = _entries(block) if block.kind == "table" and "unruled_table" in block.flags else None
        if entries is None:
            index += 1
            continue
        items = [Block(kind="list_item", text=f"{name} {page}", role=block.role, source=block.source, tool=block.tool,
                       page=block.page, bbox=_box(cells), label=label, direction=block.direction, ocr=block.ocr,
                       flags=[f for f in block.flags if f != "unruled_table"] + ["toc_list"], half=block.half)
                 for label, name, page, cells in entries]
        blocks[index:index + 1] = items
        index += len(items)
        changed += 1
    return changed
