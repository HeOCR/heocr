"""Link adjacent physical table fragments: by a corroborated repeated header, or, for a table that runs on without one
(a form's question / answer / comment table), by the same columns at the same places. Also link a heading left at the
very bottom of a page to the prose that starts the next page."""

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
    header = tuple(_norm(cell) for cell in grid[0])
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


BOTTOM_MARGIN = .90  # of the page height: a table whose next row would end below this has run into the bottom margin


def _runs_into_bottom(table: Block, page: Page) -> bool:
    """The table's last row reaches the bottom margin area: another row of the same height would not fit above it."""
    heights = [cell.bbox[3] - cell.bbox[1] for cell in table.cells[-1] if cell.bbox is not None and cell.rowspan == 1]
    row = max(heights, default=0.0) or .02 * page.height
    return table.bbox[3] + row >= BOTTOM_MARGIN * page.height


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _row_goes_on(earlier: Block, later: Block) -> bool:
    """The later part's first row repeats a value the earlier part holds in the same column (an answer such as yes or
    no): a row of the table's body, not a new header, though every cell of it holds a label."""
    before, _ = table_grid(earlier)
    after, _ = table_grid(later)
    # The earlier part's own header rows do not count: a new header repeats their labels.
    before = before[max(earlier.header_rows or 0, int(_header_like(earlier.cells[0]))):]
    if not after or not before or len(after[0]) != len(before[0]):
        return False
    return any(text and any(_norm(row[col]) == text for row in before)
               for col, text in enumerate(_norm(value) for value in after[0]))


def _same_columns(earlier: Block, later: Block, left: Page, right: Page) -> str | None:
    """The later part goes on with the earlier one's columns, and its first row is not a new header: "columns".

    A first row of labels alone (no number, no empty cell) reads as a new header, unless the earlier part runs into the
    bottom margin and that row repeats a value of the earlier part's column: "page_bottom"."""
    last, first = _edges(earlier.cells[-1], left.width), _edges(later.cells[0], right.width)
    if not (last is not None and first is not None and len(last) == len(first)
            and all(abs(a - b) <= COLUMN_SLACK for a, b in zip(last, first))):
        return None
    if not _header_like(later.cells[0]):
        return "columns"
    if _runs_into_bottom(earlier, left) and _row_goes_on(earlier, later):
        return "page_bottom"
    return None


def _compatible(earlier: Block, later: Block, left: Page, right: Page) -> str | None:
    """How the two parts are one table: "header" (a repeated header), "columns" (no header, the same columns) or
    "page_bottom" (the same columns, the earlier part cut by the page's bottom margin, and a first row that only looks
    like a header)."""
    if earlier.direction != later.direction or earlier.source != later.source:
        return None
    if abs(left.width - right.width) > .04 * max(left.width, right.width):
        return None
    if any(abs(earlier.bbox[i] / left.width - later.bbox[i] / right.width) > .025 for i in (0, 2)):
        return None
    first = _header(earlier)
    if first is not None and first == _header(later):
        return "header"
    if earlier.cells and later.cells:
        return _same_columns(earlier, later, left, right)
    return None


HEADING_MAX_WORDS, HEADING_MAX_CHARS = 8, 60
CONTENT_ROLES = {"body", "textbox"}


def _heading_like(block: Block) -> bool:
    """A heading, or one short line of words that does not end as a sentence or a list item does."""
    if block.kind == "heading":
        return True
    text = block.text.strip()
    if block.kind != "text" or not text or "\n" in text or len(block.lines or []) > 1:
        return False
    words = text.split()
    return (len(words) <= HEADING_MAX_WORDS and len(text) <= HEADING_MAX_CHARS
            and sum(c.isalpha() for c in text) >= 2 and text[-1] not in ".,;")


def _content(blocks: list[Block]) -> list[Block]:
    return [b for b in blocks if b.role in CONTENT_ROLES and b.bbox and not b.half]


def _mark_headings(doc: Document, pages: dict, blocks: dict) -> None:
    """Link a heading at the very bottom of a page to the prose that opens the next page.

    The heading is the page's lowest content block (running headers, footers and notes aside) and ends in the
    page's bottom fifth; the prose is the next page's highest content block, a paragraph or list item that starts
    in its top fifth. Both blocks keep their place and text; the link is in ``checks.heading_continuation``."""
    for index in sorted(pages):
        if index + 1 not in pages:
            continue
        left, right = pages[index], pages[index + 1]
        below, above = _content(blocks[index]), _content(blocks[index + 1])
        if not below or not above:
            continue
        heading = max(below, key=lambda b: (b.bbox[3], b.bbox[1]))
        prose = min(above, key=lambda b: (b.bbox[1], b.bbox[3]))
        if (not _heading_like(heading) or heading.bbox[3] < .80 * left.height
                or any(b is not heading and b.bbox[3] > heading.bbox[1] + 2 for b in below)):
            continue
        if (prose.kind not in {"text", "list_item"} or prose.bbox[1] > .20 * right.height
                or any(b is not prose and b.bbox[1] < prose.bbox[3] - 2 for b in above)):
            continue
        group = f"heading-p{index + 1}"
        for part, block in enumerate((heading, prose)):
            block.checks = {**(block.checks or {}), "heading_continuation": {"group": group, "part": part}}
            block.flags = [*block.flags, "heading_continuation"]


def mark(doc: Document) -> None:
    """Attach stable group/part metadata, keeping physical table blocks as read; link page-bottom headings."""
    if len(doc.pages) < 2:
        return
    pages = {p.index: p for p in doc.pages if p.width > 0 and p.height > 0}
    blocks = defaultdict(list)
    for block in doc.blocks:
        if block.page in pages:
            blocks[block.page].append(block)
    _mark_headings(doc, pages, blocks)
    if not any(b.kind == "table" for b in doc.blocks):
        return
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
