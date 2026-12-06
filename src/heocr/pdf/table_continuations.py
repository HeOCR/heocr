"""Link adjacent physical table fragments: by a corroborated repeated header, or, for a table that runs on without one
(a form's question / answer / comment table), by the same columns at the same places."""

from collections import defaultdict
import unicodedata

from heocr.contract import Block, Document, Page
from heocr.table_export import table_grid


def _header(block: Block) -> tuple[str, ...] | None:
    if not block.cells or len(block.cells) < 2:
        return None
    if any(cell.rowspan != 1 or cell.colspan != 1 or "merged_above" in cell.flags for cell in block.cells[0]):
        return None
    if any(cell.rowspan > len(block.cells) - row for row, cells in enumerate(block.cells) for cell in cells):
        return None
    grid, _ = table_grid(block)
    header = tuple(" ".join(unicodedata.normalize("NFC", cell).casefold().split()) for cell in grid[0])
    labels = {text for text in header if any(c.isalpha() for c in text)}
    if len(labels) < 2 or not any(any(cell.strip() for cell in row) for row in grid[1:]):
        return None
    return header


def _edge(blocks: list[Block], page: Page, *, bottom: bool) -> Block | None:
    # Page-edge support plus a unique table. Repeated headers alone are
    # common in reports with unrelated tables on successive pages.
    eligible = [b for b in blocks if b.kind == "table" and b.role == "body" and b.bbox and not b.half
                and (b.bbox[3] >= .80 * page.height if bottom else b.bbox[1] <= .20 * page.height)]
    if len(eligible) != 1:
        return None
    table = eligible[0]
    edge = table.bbox[3] if bottom else table.bbox[1]
    allowance = .045 * page.height
    for block in blocks:
        if block is table or not block.bbox or block.role not in {"body", "textbox"}:
            continue
        if bottom and block.bbox[1] > edge + 2 and block.bbox[1] < page.height - allowance:
            return None
        if not bottom and allowance < block.bbox[3] < edge - 2:
            return None
    return table


COLUMN_SLACK = .025  # of the page width: a column edge of one part lies this close to the other's


def _edges(row: list, width: float) -> list[float] | None:
    """A row's column edges as shares of the page width, when every cell is one column wide and has a box."""
    if not row or any(cell.colspan != 1 or cell.bbox is None for cell in row):
        return None
    xs = sorted({round(v, 1) for cell in row for v in (cell.bbox[0], cell.bbox[2])})
    return [x / width for x in xs]


def _header_like(row: list) -> bool:
    """A row that could open a table of its own: every cell holds a label, none a number."""
    return bool(row) and all(cell.text.strip() and not any(ch.isdigit() for ch in cell.text) for cell in row)


def _same_columns(earlier: Block, later: Block, left: Page, right: Page) -> bool:
    """The later part goes on with the earlier one's columns, and its first row is not a new header."""
    if _header_like(later.cells[0]):
        return False
    last, first = _edges(earlier.cells[-1], left.width), _edges(later.cells[0], right.width)
    return (last is not None and first is not None and len(last) == len(first)
            and all(abs(a - b) <= COLUMN_SLACK for a, b in zip(last, first)))


def _compatible(earlier: Block, later: Block, left: Page, right: Page) -> str | None:
    """How the two parts are one table: "header" (a repeated header) or "columns" (no header, the same columns)."""
    if earlier.direction != later.direction or earlier.source != later.source:
        return None
    if abs(left.width - right.width) > .04 * max(left.width, right.width):
        return None
    if any(abs(earlier.bbox[i] / left.width - later.bbox[i] / right.width) > .025 for i in (0, 2)):
        return None
    first = _header(earlier)
    if first is not None and first == _header(later):
        return "header"
    if earlier.cells and later.cells and _same_columns(earlier, later, left, right):
        return "columns"
    return None


def mark(doc: Document) -> None:
    """Attach stable group/part metadata, keeping physical table blocks as read."""
    if len(doc.pages) < 2 or not any(b.kind == "table" for b in doc.blocks):
        return
    pages = {p.index: p for p in doc.pages if p.width > 0 and p.height > 0}
    blocks = defaultdict(list)
    for block in doc.blocks:
        if block.page in pages:
            blocks[block.page].append(block)
    groups = {}
    for index in sorted(pages):
        if index + 1 not in pages:
            continue
        left, right = pages[index], pages[index + 1]
        earlier = _edge(blocks[index], left, bottom=True)
        later = _edge(blocks[index + 1], right, bottom=False)
        basis = None if earlier is None or later is None else _compatible(earlier, later, left, right)
        if basis is None:
            continue
        if id(earlier) in groups:
            group, part, _ = groups[id(earlier)]
        else:
            group, part = f"table-p{index + 1}", 0
            groups[id(earlier)] = (group, part, None)
        groups[id(later)] = (group, part + 1, basis)
    for block in doc.blocks:
        if id(block) not in groups:
            continue
        group, part, basis = groups[id(block)]
        link = {"group": group, "part": part, "repeated_header_rows": int(basis == "header")}
        if basis is not None:
            link["basis"] = basis
        block.checks = {**(block.checks or {}), "table_continuation": link}
        block.flags = [*block.flags, "table_continuation"]
