"""Footnotes below a separator on a text-layer PDF page: their own blocks, one per note, role ``footnote``.

A paginated text keeps its notes under a short rule (a drawn line, or a line of underscores), and the
fixed bands of :mod:`heocr.pdf.document_roles` miss them on a page with wide margins. Here the zone is
found from the page itself:

- the separator is a drawn horizontal rule 30 pt to 0.6 of the page wide in the lower 75% of the page,
  or a line of at least eight underscores or dashes;
- it counts only when no table lies below it and the first text line below it starts with a note number of one
  to three digits (or ends with one, in Latin text), or the separator is a line of underscores or a rule that begins
  at the text margin (notes that go on from the page before, or a note line whose number the bidi order hides);
- every line below it is a footnote, except a page number (digits only, in the last 7% of the page);
- a note starts at a line that begins with a note number, or (in Latin text, where the number stands at the line's end) ends with one in the margin column, and runs to the next one.

The separator line of underscores is kept as a block of its own (flag ``footnote_separator``), so no text
is lost. Notes follow the body on the page, before any footer. Nothing is guessed from the size of the
type: a note may be set as large as the body.
"""

from contextlib import closing
from dataclasses import replace
import re

from heocr.contract import Block, Document, Line, time_up
from heocr.pdf.document_roles import _split_safe
from heocr.pdf.frame import frame_of

def _text_layer(block: Block) -> bool:
    """A plain text block read from the PDF's own text layer (OCR lines are left to the other passes)."""
    return block.source == "text_layer" and _split_safe(block)


_SEPARATOR_TEXT = re.compile(r"[_\-–—\s]{8,}")
_NOTE_NUMBER = re.compile(r"\s*(\d{1,3})(?!\d)")
_TRAILING_NUMBER = re.compile(r".\s(\d{1,3})\s*$")  # a note set in Latin text carries its number at the line's end, in the margin column
MARGIN = 3.0  # points: a line reaches the number column when it ends this near the zone's far edge
_PAGE_NUMBER = re.compile(r"\s*\d{1,4}\s*")
MIN_RULE, MAX_RULE_SHARE, MAX_RULE_HEIGHT = 30.0, 0.6, 2.5
LOWER_FROM, PAGE_NUMBER_FROM = 0.25, 0.93


def _drawn_rules(page, frame) -> list[tuple[float, float, float]]:
    """(y, x0, x1) of each thin horizontal path in the visible frame."""
    import pypdfium2.raw as raw

    rules = []
    for obj in page.get_objects(filter=[raw.FPDF_PAGEOBJ_PATH]):
        left, bottom, right, top = obj.get_bounds()
        x0, y0, x1, y1 = frame.box(left, bottom, right, top)
        if y1 - y0 <= MAX_RULE_HEIGHT and x1 - x0 >= MIN_RULE:
            rules.append((y0, x0, x1))
    return rules


def _separators(blocks: list[Block], rules, width: float, height: float):
    """Candidate tops of the footnote zone, highest first: (y, anchored). A line of underscores is anchored; a drawn rule is
    when it starts at the text's left or right margin."""
    lines = [line for block in blocks if _text_layer(block) for line in block.lines]
    found = []
    for y, x0, x1 in rules:
        if LOWER_FROM * height < y < PAGE_NUMBER_FROM * height and x1 - x0 <= MAX_RULE_SHARE * width:
            above = [line.bbox for line in lines if line.bbox[3] <= y + 0.5]
            at_margin = bool(above) and (abs(x0 - min(b[0] for b in above)) <= MARGIN + 1 or abs(x1 - max(b[2] for b in above)) <= MARGIN + 1)
            found.append((y, at_margin))
    found += [(line.bbox[1], True) for line in lines
              if _SEPARATOR_TEXT.fullmatch(line.text) and LOWER_FROM * height < line.bbox[1] < PAGE_NUMBER_FROM * height]
    return sorted(found)


def _zone(blocks: list[Block], page, rules) -> float | None:
    """The first separator that heads notes: a numbered first line below it, or an anchored separator with at least two lines."""
    if any(b.kind == "table" and b.bbox and b.bbox[3] > page.height * LOWER_FROM for b in blocks):
        tables = [b.bbox[3] for b in blocks if b.kind == "table" and b.bbox]
    else:
        tables = []
    for y, anchored in _separators(blocks, rules, page.width, page.height):
        if any(bottom > y for bottom in tables):
            continue
        below = sorted(((line.bbox[1], line.bbox[0]), line) for block in blocks if _text_layer(block) for line in block.lines
                       if line.bbox[1] >= y - 0.5 and not _SEPARATOR_TEXT.fullmatch(line.text) and not _is_page_number(line, page))
        if not below:
            continue
        if _starts_note(below[0][1], max(line.bbox[2] for _, line in below)) or (anchored and len(below) >= 2):
            return y
    return None


def _is_page_number(line: Line, page) -> bool:
    return line.bbox[1] >= PAGE_NUMBER_FROM * page.height and bool(_PAGE_NUMBER.fullmatch(line.text))


def _starts_note(line: Line, edge: float) -> bool:
    return bool(_NOTE_NUMBER.match(line.text)) or (bool(_TRAILING_NUMBER.search(line.text)) and line.bbox[2] >= edge - MARGIN)


def _pieces(block: Block, page, y: float, edge: float) -> list[Block]:
    """A body block cut into the body above the zone, the separator, and the notes below it."""
    marks = []
    for line in block.lines:
        if line.bbox[1] < y - 0.5 or _is_page_number(line, page):
            marks.append("body")
        elif _SEPARATOR_TEXT.fullmatch(line.text):
            marks.append("separator")
        else:
            marks.append("footnote")
    if set(marks) == {"body"}:
        return [block]
    out = []
    start = 0
    for k in range(1, len(marks) + 1):
        if k == len(marks) or marks[k] != marks[start] or (marks[k] == "footnote" and _starts_note(block.lines[k], edge)):
            lines = block.lines[start:k]
            role = marks[start]
            box = [fn(line.bbox[i] for line in lines) for i, fn in enumerate((min, min, max, max))]
            flags = [*block.flags, "document_role_line_split"]
            if role != "body":
                flags.append("footnote_separator" if role == "separator" else "footnote_zone")
            out.append(replace(block, text="\n".join(line.text for line in lines), lines=lines, bbox=box,
                               role="body" if role == "body" else "footnote", flags=flags,
                               checks=block.checks if not out else None, repairs=block.repairs if not out else []))
            start = k
    return out


def mark(doc: Document, pdf_bytes: bytes) -> None:
    import pypdfium2 as pdfium

    pages = {p.index: p for p in doc.pages if p.width > 0 and p.height > 0}
    grouped: dict[int, list[Block]] = {}
    for block in doc.blocks:
        if block.page in pages:
            grouped.setdefault(block.page, []).append(block)
    changed: dict[int, list[Block]] = {}
    try:
        with closing(pdfium.PdfDocument(pdf_bytes)) as pdf:
            for index in sorted(grouped):
                if time_up(doc):
                    break
                blocks = grouped[index]
                if not any(_text_layer(b) for b in blocks):
                    continue
                try:
                    with closing(pdf[index]) as page:
                        rules = _drawn_rules(page, frame_of(page))
                except pdfium.PdfiumError:
                    continue
                y = _zone(blocks, pages[index], rules)
                if y is None:
                    continue
                edge = max((line.bbox[2] for b in blocks if _text_layer(b) for line in b.lines
                            if line.bbox[1] >= y - 0.5 and not _is_page_number(line, pages[index])), default=0.0)
                arranged: list[Block] = []
                notes: list[Block] = []
                for block in blocks:
                    for piece in (_pieces(block, pages[index], y, edge) if _text_layer(block) else [block]):
                        (notes if piece.role == "footnote" and "footnote_zone" in piece.flags or "footnote_separator" in piece.flags else arranged).append(piece)
                footers = [b for b in arranged if b.role == "footer"]
                arranged = [b for b in arranged if b.role != "footer"]
                changed[index] = arranged + notes + footers
                pages[index].flags = [*pages[index].flags, "footnote_zone"]
    except pdfium.PdfiumError:
        return
    if not changed:
        return
    if doc._plain_blocks is None:
        doc._plain_blocks = tuple(doc.blocks)
    emitted = set()
    result = []
    for block in doc.blocks:
        if block.page not in changed:
            result.append(block)
        elif block.page not in emitted:
            result.extend(changed[block.page])
            emitted.add(block.page)
    doc.blocks[:] = result
