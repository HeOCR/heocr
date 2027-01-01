"""Link adjacent physical table fragments: by a corroborated repeated header, or, for a table that runs on without one
(a form's question / answer / comment table), by the same columns at the same places. Also link a heading left at the
very bottom of a page to the prose that starts the next page."""

from collections import Counter, defaultdict
from contextlib import closing
import ctypes
import re
import unicodedata

from heocr.contract import Block, Document, Page, time_up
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


def _running_line(block: Block, page: Page, opposite: list[Block], other: Page, bottom: bool) -> bool:
    """A running title or folio still labelled as body text on both pages."""
    # A footer of a few lines (an address under the page number) is as much a running line as one of a single line.
    lines = min(2, 1 + block.text.strip().count("\n")) if block.text else 1
    if block.kind != "text" or not block.text or block.bbox[3] - block.bbox[1] > .035 * lines * page.height:
        return False
    in_margin = block.bbox[1] >= .86 * page.height if bottom else block.bbox[3] <= .14 * page.height
    if not in_margin:
        return False
    text = _norm(block.text)
    if not text:
        return False
    for peer in opposite:
        if peer.kind != "text" or not peer.bbox or not peer.text or peer.half:
            continue
        if any(abs(block.bbox[i] / page.width - peer.bbox[i] / other.width) > .01 for i in (0, 2)):
            continue
        if any(abs(block.bbox[i] / page.height - peer.bbox[i] / other.height) > .01 for i in (1, 3)):
            continue
        value = _norm(peer.text)
        if text == value:
            return True
        # A numbered section title is a real boundary. Only allow an advancing folio below the body.
        if not bottom:
            continue
        a, b = re.split(r"(\d+)", text), re.split(r"(\d+)", value)
        if len(a) == len(b) and a[::2] == b[::2]:
            changes = [(x, y) for x, y in zip(a[1::2], b[1::2]) if x != y]
            if len(changes) == 1:
                x, y = changes[0]
                if max(len(x), len(y)) <= 6 and int(y) - int(x) == other.index - page.index:
                    return True
        # A long line in the same place on two scans, read with a letter or a sign of difference.
        if block.source == peer.source == "ocr" and _nearly_same("".join(a[::2]), "".join(b[::2])):
            return True
    return False


RUNNING_LETTERS, RUNNING_SIMILAR = 25, .93  # of a long running line: its letters, at least, and how alike two readings are


def _nearly_same(first: str, second: str) -> bool:
    from difflib import SequenceMatcher

    return (min(sum(ch.isalpha() for ch in text) for text in (first, second)) >= RUNNING_LETTERS
            and SequenceMatcher(None, first, second, autojunk=False).ratio() >= RUNNING_SIMILAR)


def _open_pair(index, pages, blocks):
    """Check the margins around a grid whose open head matched the previous page.

    Allow a repeated running title even if it is absent from the preceding page.
    A damaged folio must still show the advancing page number and the same total.
    """
    left, right = pages[index], pages[index + 1]
    heads = [b for b in blocks[index + 1] if "table_open_top_matched" in b.flags]
    if len(heads) != 1:
        return None
    later = heads[0]

    # Do not let a heading or an intervening paragraph disappear into the join.
    def content(page, other, bottom):
        for b in blocks[page.index]:
            if b.kind == "text" and b.bbox:
                if _running_line(b, page, blocks[other.index], other, bottom):
                    continue
                if not bottom and index - 1 in pages and _running_line(
                        b, page, blocks[index - 1], pages[index - 1], False):
                    continue
                if bottom and _folio(b, page, blocks[other.index], other):
                    continue
            yield b

    a = _edge(list(content(left, right, True)), left, bottom=True)
    b = _edge(list(content(right, left, False)), right, bottom=False)
    if a and b is later and _compatible(a, b, left, right) == "columns":
        return a, b
    return None


def _folio(block, page, peers, other):
    if (block.bbox[1] < .9 * page.height or block.bbox[3] - block.bbox[1] > .035 * page.height
            or abs((block.bbox[0] + block.bbox[2]) / page.width - 1) > .05):
        return False
    digits = re.findall(r"\d+", block.text)
    if len(digits) != 2 or max(map(len, digits)) > 6:
        return False
    number, total = map(int, digits)
    return 0 < number < total and any(
        peer.kind == "text" and peer.role == "footer" and peer.bbox
        and abs(block.bbox[1] / page.height - peer.bbox[1] / other.height) <= .01
        and re.findall(r"\d+", peer.text) == [str(number + 1), str(total)] for peer in peers)


def _split_row(a, b):
    """Join a lone text fragment to the same field of a question/answer row."""
    matched = "table_open_top_matched" in b.flags or (
        "table_page_edge_tail" in a.flags and "table_open_top" in b.flags)
    if "table_open_bottom" not in a.flags or not matched:
        return False
    tail, head = a.cells[-1], b.cells[0]
    if len(tail) != 3 or len(head) != 3 or any(c.colspan != 1 or c.rowspan != 1 for c in tail + head):
        return False
    for fragment, row in ((tail, head), (head, tail)):
        occupied = [i for i, c in enumerate(fragment) if c.text.strip()]
        if len(occupied) != 1 or not row[0].text.strip() or not row[1].text.strip():
            continue
        col = occupied[0]
        if len(row[0].text.split()) < 2 or len(row[col].text.split()) < 2:
            continue
        text = fragment[col].text
        if not all(any(ch.isalpha() for ch in s) for s in (row[col].text, text)):
            continue
        # A single finishing word needs the four verified tracks of a
        # standalone page-head fragment, never just a sparse table row.
        if len(text.split()) >= 2 or (fragment is head and col == 0 and "table_page_edge_head" in b.flags
                                     and sum(ch.isalpha() for ch in text) >= 3):
            return True
    return False


def _edge(blocks: list[Block], page: Page, *, bottom: bool, opposite: tuple[list[Block], Page] | None = None) -> Block | None:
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
        between = (edge + 2 < block.bbox[1] < page.height - allowance if bottom
                   else allowance < block.bbox[3] < edge - 2)
        if between and not (opposite and _running_line(block, page, *opposite, bottom)):
            return None
    return table


RUN_ON_COLUMNS = 4  # a table past a running line, with no header repeated, has at least this many
COLUMN_SLACK = .025  # of the page width: a column edge of one part lies this close to the other's
# Two tables the scan-table detector found (``scan_table_detected``): each page is scanned at its own offset, and the
# detector's edges vary a little, so their edges may lie farther apart, and a repeated header may differ by a few
# letters the OCR read differently.
SCAN_SLACK = .05
SCAN_HEADER_SIMILAR = .8


def _scanned(earlier: Block, later: Block) -> bool:
    return "scan_table_detected" in earlier.flags and "scan_table_detected" in later.flags


def _same_header(first: tuple[str, ...] | None, second: tuple[str, ...] | None, scanned: bool) -> bool:
    if first is None or second is None or len(first) != len(second):
        return False
    if first == second:
        return True
    from difflib import SequenceMatcher

    return scanned and any(first) and all(
        a == b or (a and b and SequenceMatcher(None, a, b).ratio() >= SCAN_HEADER_SIMILAR) for a, b in zip(first, second))


SAME_EDGE = .006  # of the page width: on a scan, two neighbouring cells' boxes meet this close to one another


def _edges(row: list, width: float) -> list[float] | None:
    """A row's column edges as shares of the page width, when every cell is one column wide and has a box.

    On a page scanned a little askew each cell has its own box, so the edge two neighbours share is written twice, a
    hair apart. It counts once, or the same table would seem to have more columns on one page than on the next."""
    if not row or any(cell.colspan != 1 or cell.bbox is None for cell in row):
        return None
    boxes = sorted((cell.bbox for cell in row), key=lambda box: (box[0], box[2]))
    if any(abs(a[2] - b[0]) > SAME_EDGE * width for a, b in zip(boxes, boxes[1:])):
        return [x / width for x in sorted({round(v, 1) for box in boxes for v in (box[0], box[2])})]
    shared = [(a[2] + b[0]) / 2 for a, b in zip(boxes, boxes[1:])]
    return [round(x, 1) / width for x in (boxes[0][0], *shared, boxes[-1][2])]


def _side_edges(table: Block, width: float, *, bottom: bool) -> list[float] | None:
    """The column edges at the table's last row, or its first. A row holding the rest of a cell that began above it has
    no box there, so the nearest row with as many cells and all their boxes speaks for it."""
    rows = table.cells[::-1] if bottom else table.cells
    if any("merged_above" in cell.flags for cell in rows[0]):
        return next((edges for row in rows if len(row) == len(rows[0]) and (edges := _edges(row, width))), None)
    return _edges(rows[0], width)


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


def _new_header_after_total(earlier: Block, later: Block) -> bool:
    """A blank corner can hide a new header from _header_like even when the column widths agree."""
    if not earlier.cells:
        return False
    last = earlier.cells[-1]
    if not any(re.fullmatch(r'(?:סה["״]?כ(?: כללי)?|סך הכו?ל|(?:grand )?total):?', _norm(c.text)) for c in last):
        return False
    if not any(ch.isdigit() for c in last for ch in c.text):
        return False
    # A project subtotal can be followed by another ordinary record in the same table.
    head = _header(later)
    if not head or any(value and not any(ch.isalpha() for ch in value) for value in head):
        return False
    before = _header(earlier)
    return bool(before and any(a and b and a != b for a, b in zip(before, head)))


def _same_columns(earlier: Block, later: Block, left: Page, right: Page) -> str | None:
    """The later part goes on with the earlier one's columns, and its first row is not a new header: "columns".

    A first row of labels alone (no number, no empty cell) reads as a new header, unless the earlier part runs into the
    bottom margin and that row repeats a value of the earlier part's column: "page_bottom"."""
    last, first = _side_edges(earlier, left.width, bottom=True), _side_edges(later, right.width, bottom=False)
    if not (last is not None and first is not None and len(last) == len(first)
            and all(abs(a - b) <= (SCAN_SLACK if _scanned(earlier, later) else COLUMN_SLACK) for a, b in zip(last, first))):
        return None
    if not _header_like(later.cells[0]) or _split_row(earlier, later):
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
    scanned = _scanned(earlier, later)
    if any(abs(earlier.bbox[i] / left.width - later.bbox[i] / right.width) > (SCAN_SLACK if scanned else .025) for i in (0, 2)):
        return None
    if _same_header(_header(earlier), _header(later), scanned):
        return "header"
    if earlier.cells and later.cells:
        return _same_columns(earlier, later, left, right)
    return None


HEADING_MAX_WORDS, HEADING_MAX_CHARS = 8, 60
CONTENT_ROLES = {"body", "textbox"}
# A page-bottom heading has more space above it than the rows of a form or the lines of a list have between them: at
# least this many of its own line heights. A short line just under a heading (an answer such as "not checked"), the
# last line of a table cell, or a contents entry sits closer than this to the line above it.
SET_OFF = 2.75
# A line that opens a numbered section or item: a word and a number followed by a colon or a period ("Topic 3:",
# "Part 2."), a number with a period or a parenthesis ("3.", "3)", "2.1."; in right-to-left text the parenthesis can
# come out mirrored), a section number ("2.1 Title") or a letter label ("a)", "א.").
NUMBERED = re.compile(r"^\s*(?:\S+\s+\d+(?:\.\d+)*\s*[:.](?!\d)|[()]?\d+(?:\.\d+)*[.()](?:\s|$)|\d+(?:\.\d+)+\s"
                      r"|[()]?[א-תa-zA-Z][.()](?:\s|$))")
LEADER = re.compile(r"(?:\.\s?){4,}|…{2,}|_{4,}|·{4,}")  # dot leaders between a contents entry and its page number
CONTENTS_MIN_ENTRIES, CONTENTS_SHARE = 6, .8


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


def _side_by_side(block: Block, others: list[Block], reach: float = 0.0) -> bool:
    """Another block stands beside this one, level with it or up to ``reach`` below it: the two are cells of one row (a
    question and its answer, which can sit between the question's lines)."""
    top, bottom = block.bbox[1], block.bbox[3] + reach
    return any(other is not block and min(bottom, other.bbox[3]) - max(top, other.bbox[1]) > 2
               and (other.bbox[2] <= block.bbox[0] or other.bbox[0] >= block.bbox[2]) for other in others)


def _contents_page(content: list[Block]) -> bool:
    """A table of contents: dot leaders, or a single column of short titles with no table and no running text."""
    if sum(bool(LEADER.search(line.text)) for b in content for line in (b.lines or [])) >= 2:
        return True
    if any(b.kind == "table" for b in content):
        return False
    text = [b for b in content if b.kind in {"text", "heading", "list_item"}]
    if len(text) < CONTENTS_MIN_ENTRIES or any(_side_by_side(b, text) for b in text):
        return False
    return sum(_heading_like(b) or NUMBERED.match(b.text) is not None for b in text) >= CONTENTS_SHARE * len(text)


def _line_height(block: Block) -> float:
    return (block.bbox[3] - block.bbox[1]) / max(1, len(block.lines or []))


def _set_off(heading: Block, below: list[Block]) -> bool:
    """The heading has the space above it that headings have: nothing on its page ends within ``SET_OFF`` of its own
    line heights above it."""
    height = _line_height(heading)
    above = [b.bbox[3] for b in below if b is not heading]
    return height > 0 and (not above or heading.bbox[1] - max(above) >= SET_OFF * height)


def _opens_section(block: Block) -> bool:
    """A block that starts something of its own: a heading, a numbered topic ("Topic 3: ..."), or a numbered item."""
    return (block.kind == "heading" or NUMBERED.match(block.text) is not None
            or (block.kind == "list_item" and NUMBERED.match(f"{block.label or ''} ") is not None))


ALIGNED = .12  # of the page width: how far a heading's reading edge, or its middle, can be from its paragraph's
LARGER = 1.1  # times the size of other letters: larger print
MOSTLY = .9  # of a line's letters


def _in_place(heading: Block, prose: Block, left: Page, right: Page) -> bool:
    """The heading stands where its paragraph's column does: both start at about the same place, or it is centred over it."""
    edge = 0 if heading.direction == "ltr" else 2
    (a, b), (c, d) = [(block.bbox[0] / page.width, block.bbox[2] / page.width) for block, page in ((heading, left), (prose, right))]
    start = abs(a - c) if edge == 0 else abs(b - d)
    return min(start, abs((a + b) - (c + d)) / 2) <= ALIGNED


def _print_of(raw, page, box: list) -> tuple[bool, float, tuple] | None:
    """How the letters in this box are drawn: (bold, size, colour), each as most of them are."""
    from heocr.pdf.frame import frame_of
    from heocr.pdf.tagged_headings import _look

    frame, looks = frame_of(page), []
    with closing(page.get_textpage()) as text:
        left, right, bottom, top = (ctypes.c_double() for _ in range(4))
        for index in range(text.count_chars()):
            if (chr(raw.FPDFText_GetUnicode(text.raw, index)).isspace()
                    or not raw.FPDFText_GetCharBox(text.raw, index, left, right, bottom, top)):
                continue
            x0, y0, x1, y1 = frame.box(left.value, bottom.value, right.value, top.value)
            if box[0] - 1 <= (x0 + x1) / 2 <= box[2] + 1 and box[1] <= (y0 + y1) / 2 <= box[3]:
                looks.append(_look(raw, text, index))
    if not looks:
        return None
    return (sum(bold for bold, _, _ in looks) >= MOSTLY * len(looks),
            Counter(round(size, 1) for _, size, _ in looks).most_common(1)[0][0],
            Counter(colour for _, _, colour in looks).most_common(1)[0][0])


def _stands_out(body: bytes, heading: Block, prose: Block) -> bool:
    """In a PDF's own text a heading looks like one beside the first line it opens: it is larger, bold where that line
    is not, or of another colour, and that line does not look more like a heading than it does. A date on a cover, the
    source under a chart or a page number fails this: the next page then opens with a title, or with letters like its own."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    from heocr.pdf.pdfium_lock import PDFIUM
    from heocr.pdf.tagged_headings import _other_colour

    first = min((line.bbox for line in prose.lines or [] if line.bbox), key=lambda box: box[1], default=prose.bbox)
    try:
        with PDFIUM, closing(pdfium.PdfDocument(body)) as pdf:
            with closing(pdf[heading.page]) as page:
                title = _print_of(raw, page, heading.bbox)
            with closing(pdf[prose.page]) as page:
                opening = _print_of(raw, page, first)
    except pdfium.PdfiumError:
        return False
    if title is None or opening is None:
        return False
    larger, smaller = title[1] >= LARGER * opening[1], opening[1] >= LARGER * title[1]
    bolder, lighter = title[0] and not opening[0], opening[0] and not title[0]
    if (smaller and not bolder) or (lighter and not larger):
        return False
    return larger or bolder or heading.kind == "heading" or _other_colour(title[2], opening[2])


def _mark_headings(doc: Document, pages: dict, blocks: dict, body: bytes | None) -> None:
    """Link a heading at the very bottom of a page to the prose that opens the next page.

    Missing a link is better than a wrong one, so each side needs evidence:

    - the heading is the page's lowest content block (running headers, footers and notes aside), one short line that
      ends in the page's bottom fifth, set off from what is above it by more than the lines of a list or the rows of a
      form are (``SET_OFF``), on a page that is not a table of contents;
    - the prose is the next page's highest content block, a paragraph or list item that starts in its top fifth, that
      does not open a section of its own (a heading, "Topic 3: ...", "3.") and that shares its lines with no other
      block, as a table row's cells do;
    - the heading stands where the prose's column does (``_in_place``), and in a PDF's own text it also looks like a
      heading beside the prose's first line (``_stands_out``). A scan tells nothing sure about its letters' size or weight.

    A question cut by the page break, an answer under a heading, or a contents entry followed by the first topic is
    left unlinked. Both blocks keep their place and text; the link is in ``checks.heading_continuation``."""
    for index in sorted(pages):
        if index + 1 not in pages:
            continue
        left, right = pages[index], pages[index + 1]
        below, above = _content(blocks[index]), _content(blocks[index + 1])
        if not below or not above or _open_pair(index, pages, blocks):
            continue
        heading = max(below, key=lambda b: (b.bbox[3], b.bbox[1]))
        prose = min(above, key=lambda b: (b.bbox[1], b.bbox[3]))
        if (not _heading_like(heading) or heading.bbox[3] < .80 * left.height
                or any(b is not heading and b.bbox[3] > heading.bbox[1] + 2 for b in below)
                or not _set_off(heading, below) or _contents_page(below)):
            continue
        if (prose.kind not in {"text", "list_item"} or prose.bbox[1] > .20 * right.height
                or any(b is not prose and b.bbox[1] < prose.bbox[3] - 2 for b in above)
                or _opens_section(prose) or _side_by_side(prose, above, .5 * _line_height(prose))
                or not _in_place(heading, prose, left, right)):
            continue
        if body is not None and heading.source == prose.source == "text_layer":
            if time_up(doc):
                return
            if not _stands_out(body, heading, prose):
                continue
        group = f"heading-p{index + 1}"
        for part, block in enumerate((heading, prose)):
            block.checks = {**(block.checks or {}), "heading_continuation": {"group": group, "part": part}}
            block.flags = [*block.flags, "heading_continuation"]


def _scan_links(pages: dict, blocks: dict, links: list) -> list:
    """Add the scan-table detector's links (``ocr_scan_tables``) to the rules': where the rules join nothing, two scan
    tables at the edges of adjacent pages are one table when the detector's link head is sure of it (``LOGIT_CUT``),
    basis "scan_link". Where the rules join the very two tables the head scored and the head is sure they are not one
    (``VETO``), the join is undone (``checks.scan_table.rule_join_vetoed``: the rules' basis). The head's logit is
    recorded on the later part (``checks.scan_table.link_logit``)."""
    from heocr.pdf import scanlinks

    pairs, places = [], []
    for at, (index, _, _, basis) in enumerate(links):
        earlier = scanlinks.edge(blocks[index], pages[index], bottom=True)
        later = scanlinks.edge(blocks[index + 1], pages[index + 1], bottom=False)
        if earlier is None or later is None:
            continue
        described = scanlinks.describe(pages[index], earlier), scanlinks.describe(pages[index + 1], later)
        if None not in described:
            pairs.append(described)
            places.append((at, earlier, later))
    for (at, earlier, later), logit in zip(places, scanlinks.logits(pairs)):
        scan = {**((later.checks or {}).get("scan_table") or {}), "link_logit": round(logit, 3)}
        index, rule_earlier, rule_later, basis = links[at]
        if basis is None and logit >= scanlinks.LOGIT_CUT:
            links[at] = (index, earlier, later, "scan_link")
        elif basis is not None and rule_earlier is earlier and rule_later is later and logit <= scanlinks.VETO:
            links[at] = (index, earlier, later, None)
            scan["rule_join_vetoed"] = basis
        later.checks = {**(later.checks or {}), "scan_table": scan}
    return links


def mark(doc: Document, body: bytes | None = None) -> None:
    """Attach stable group/part metadata, keeping physical table blocks as read; link page-bottom headings. ``body`` is
    the PDF's bytes, where the document is one."""
    if len(doc.pages) < 2:
        return
    pages = {p.index: p for p in doc.pages if p.width > 0 and p.height > 0}
    blocks = defaultdict(list)
    for block in doc.blocks:
        if block.page in pages:
            blocks[block.page].append(block)
    _mark_headings(doc, pages, blocks, body)
    if not any(b.kind == "table" for b in doc.blocks):
        return
    links = []
    for index in sorted(pages):
        if index + 1 not in pages:
            continue
        left, right = pages[index], pages[index + 1]
        earlier = _edge(blocks[index], left, bottom=True)
        later = _edge(blocks[index + 1], right, bottom=False)
        basis = None if earlier is None or later is None else _compatible(earlier, later, left, right)
        if (earlier is None or later is None) and (pair := _open_pair(index, pages, blocks)):
            earlier, later = pair
            basis = "columns"
        if earlier is None or later is None:
            # A running title can escape the document-wide furniture classifier.
            # Require an established body (two rows), a repeated header and matching internal edges.
            # A heading and a single record may be a self-contained summary.
            a = earlier or _edge(blocks[index], left, bottom=True, opposite=(blocks[index + 1], right))
            b = later or _edge(blocks[index + 1], right, bottom=False, opposite=(blocks[index], left))
            if (a and b and len(a.cells or ()) >= 3 and _compatible(a, b, left, right) == "header"
                    and _header(a) == _header(b)):
                xs, ys = _edges(a.cells[0], left.width), _edges(b.cells[0], right.width)
                if xs and ys and len(xs) == len(ys) and all(abs(x - y) <= COLUMN_SLACK for x, y in zip(xs, ys)):
                    earlier, later, basis = a, b, "header"
            elif (a and b and min(len(a.cells or ()), len(b.cells or ())) >= 3 and _compatible(a, b, left, right) == "columns"
                    and len(_side_edges(a, left.width, bottom=True)) > RUN_ON_COLUMNS):
                # With no header to repeat, that many columns at the same places say it.
                earlier, later, basis = a, b, "columns"
        links.append((index, earlier, later, basis))
    links = _scan_links(pages, blocks, links)
    groups = {}
    for index, earlier, later, basis in links:
        if basis is None:
            continue
        # A part the link head joined may still open with the table's header again, read a little differently.
        repeated = basis == "header" or basis == "scan_link" and _same_header(_header(earlier), _header(later), True)
        if not repeated and _new_header_after_total(earlier, later):
            continue
        if id(earlier) in groups:
            group, part, _, _ = groups[id(earlier)]
        else:
            group, part = f"table-p{index + 1}", 0
            groups[id(earlier)] = (group, part, None, False)
        if basis == "columns" and _split_row(earlier, later):
            later.flags = [*later.flags, "table_row_continuation"]
        groups[id(later)] = (group, part + 1, basis, repeated)
    for block in doc.blocks:
        if id(block) not in groups:
            continue
        group, part, basis, repeated = groups[id(block)]
        link = {"group": group, "part": part, "repeated_header_rows": int(repeated)}
        if basis is not None:
            link["basis"] = basis
        block.checks = {**(block.checks or {}), "table_continuation": link}
        block.flags = [*block.flags, "table_continuation"]
