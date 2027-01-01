"""Footnotes below a separator on a text-layer PDF page: their own blocks, one per note, role ``footnote``.

A paginated text keeps its notes under a short rule (a drawn line, or a line of underscores), and the
fixed bands of :mod:`heocr.pdf.document_roles` miss them on a page with wide margins. Lines like that
also underline headings and links, divide sections and take signatures, so a line alone proves nothing,
and neither does a number below it (a list has numbers too). The proof is the reference: a small raised
number in the body.

- A separator is a drawn horizontal rule 30 pt to 0.6 of the page wide in the lower 75% of the page, or a
  line of at least eight underscores or dashes, with no table below it. A rule through the foot of a line
  of text, or right under it from end to end, is an underline.
- It heads notes when the first line below it carries a note number that the text above refers to (or is the
  author's own note, marked with an asterisk, before note 1), and the text below it does not itself refer to a
  later note (then it is still body).
- A page whose notes only go on from the page before has no such number at the top. There the separator
  counts when it is as wide as one proved on another page of the document, stands at the text margin or in the
  same place, and has text below it set smaller than the body's.
- Every line below it in its own column is a footnote, down to a rule across the page (the edge of a box, or a
  footer's), except a page number (digits only, last on the page or in its last 7%, or set as "| 9 |").
- A note starts at a line whose first or last number, at the line's edge, is one the text refers to, or
  follows the note before it.

The separator line of underscores is kept as a block of its own (flag ``footnote_separator``), so no text
is lost. Notes follow the body on the page, before any footer.
"""

from contextlib import closing
import ctypes
from dataclasses import dataclass, replace
import math
import re
from statistics import median

from heocr.contract import Block, Document, Line, time_up
from heocr.pdf.document_roles import _split_safe
from heocr.pdf.frame import frame_of


def _text_layer(block: Block) -> bool:
    """A plain text block read from the PDF's own text layer (OCR lines are left to the other passes)."""
    return block.source == "text_layer" and _split_safe(block)


_SEPARATOR_TEXT = re.compile(r"[_\-–—\s]{8,}")
_NOTE_NUMBER = re.compile(r"\s*(\d{1,3})(?!\d|[.,]\d|\s?%)")  # not "14.9%", a number in a table
MARGIN = 3.0  # points: how near to an edge counts as at it
UNDERLINE = 5.0  # points: how far under a line of text its underline is drawn
_NUMBER_ONLY = re.compile(r"\s*\d{1,3}\s*")
_STARRED = re.compile(r"\s*\*")
_PAGE_NUMBER = re.compile(r"\s*\d{1,4}\s*")
_DRESSED_NUMBER = re.compile(r"\s*[|\-–—]\s*\d{1,4}\s*[|\-–—]\s*")  # "| 9 |", "- 9 -"
MIN_RULE, MAX_RULE_SHARE, MAX_RULE_HEIGHT = 30.0, 0.6, 2.5
LOWER_FROM, PAGE_NUMBER_FROM = 0.25, 0.93
SMALL = 0.88  # a reference is at most this share of the size of the text beside it
RAISED, RAISED_MOST = 0.1, 0.7  # and stands above its baseline by this share of that size
NUMBER_COLUMN = 30.0  # points: how far beside its text a note's number may stand
SAME_WIDTH = 2.0  # points: separators of one document are drawn to one width
SAME_SIZE = 0.03  # share: sizes this close are one size


@dataclass(frozen=True)
class _Number:
    """A run of one to three digits on the page, in the visible frame."""

    value: int
    x0: float
    x1: float
    y: float  # its baseline
    reference: bool  # small and raised beside full-size text


def _read(page, frame) -> tuple[list[_Number], list[tuple[float, float]]]:
    """The numbers on the page, and (baseline, size) of every other character."""
    import pypdfium2.raw as raw

    chars = []  # (character, size, x0, x1, baseline)
    with closing(page.get_textpage()) as text:
        box, matrix, x, y = raw.FS_RECTF(), raw.FS_MATRIX(), ctypes.c_double(), ctypes.c_double()
        for i in range(text.count_chars()):
            ch = chr(raw.FPDFText_GetUnicode(text.raw, i))
            if ch.isspace() or not raw.FPDFText_GetLooseCharBox(text.raw, i, ctypes.byref(box)) \
                    or not raw.FPDFText_GetCharOrigin(text.raw, i, ctypes.byref(x), ctypes.byref(y)):
                chars.append((" ", 0.0, 0.0, 0.0, 0.0))
                continue
            x0, top, x1, bottom = frame.box(box.left, box.bottom, box.right, box.top)
            size = raw.FPDFText_GetFontSize(text.raw, i) * math.hypot(matrix.c, matrix.d) if raw.FPDFText_GetMatrix(text.raw, i, ctypes.byref(matrix)) else 0.0
            chars.append((ch, size or bottom - top, x0, x1, frame.point(x.value, y.value)[1]))
    others = [c for c in chars if c[1] > 0 and c[0] not in "0123456789"]
    found = []
    i = 0
    while i < len(chars):
        if chars[i][0] not in "0123456789":
            i += 1
            continue
        j = i + 1
        while j < len(chars) and chars[j][0] in "0123456789" and abs(chars[j][1] - chars[i][1]) < 0.5 and abs(chars[j][4] - chars[i][4]) < 0.5:
            j += 1
        size, base = chars[i][1], chars[i][4]
        if j - i <= 3 and size > 0:
            run = chars[i:j]
            x0, x1 = min(c[2] for c in run), max(c[3] for c in run)
            beside = any(size <= SMALL * c[1] and RAISED * c[1] <= c[4] - base <= RAISED_MOST * c[1]
                         and c[2] <= x1 + c[1] and c[3] >= x0 - c[1] for c in others)
            found.append(_Number(int("".join(c[0] for c in run)), x0, x1, base, beside))
        i = j
    return found, [(c[4], c[1]) for c in others]


def _drawn_rules(page, frame) -> list[tuple[float, float, float]]:
    """(y, x0, x1) of each thin horizontal path in the visible frame."""
    import pypdfium2.raw as raw

    from heocr.pdf.forms import page_bounds

    rules = []
    for obj in page.get_objects(filter=[raw.FPDF_PAGEOBJ_PATH]):
        left, bottom, right, top = page_bounds(obj)
        x0, y0, x1, y1 = frame.box(left, bottom, right, top)
        if y1 - y0 <= MAX_RULE_HEIGHT and x1 - x0 >= MIN_RULE:
            rules.append((y0, x0, x1))
    return rules


@dataclass(frozen=True)
class _Separator:
    y: float
    drawn: bool
    x0: float
    x1: float
    column: tuple[float, float]  # the text column it stands in
    at_margin: bool
    end: float  # the next rule across the page, as a box or a footer has: nothing from there on is a note

    def like(self, other: "_Separator") -> bool:
        """The same line on another page: as wide, and at the margin or in the same place (facing pages mirror it)."""
        return (self.drawn == other.drawn and abs((self.x1 - self.x0) - (other.x1 - other.x0)) <= SAME_WIDTH
                and (self.at_margin or abs(self.x1 - other.x1) <= SAME_WIDTH))


def _underlines(y: float, x0: float, x1: float, box: list[float]) -> bool:
    """Whether a rule runs through the foot of a text line, or right under it from end to end."""
    if box[1] < y <= box[3] and box[0] - MARGIN <= x0 and x1 <= box[2] + MARGIN:
        return True
    return box[3] < y <= box[3] + UNDERLINE and abs(x0 - box[0]) <= MARGIN and abs(x1 - box[2]) <= MARGIN


def _separators(blocks: list[Block], rules, page) -> list[_Separator]:
    """The lines on the page that could head notes, from the top."""
    lines = [line for block in blocks if _text_layer(block) for line in block.lines]
    tables = max((b.bbox[3] for b in blocks if b.kind == "table" and b.bbox), default=0.0)
    rules = [rule for rule in rules if not any(_underlines(*rule, line.bbox) for line in lines)]
    drawn = [(y, x0, x1, True) for y, x0, x1 in rules if x1 - x0 <= MAX_RULE_SHARE * page.width]
    typed = [(line.bbox[1], line.bbox[0], line.bbox[2], False) for line in lines if _SEPARATOR_TEXT.fullmatch(line.text)]
    across = [y for y, x0, x1 in rules if x1 - x0 > MAX_RULE_SHARE * page.width]
    found = []
    for y, x0, x1, is_drawn in drawn + typed:
        if not max(LOWER_FROM * page.height, tables) < y < PAGE_NUMBER_FROM * page.height:
            continue
        # The column runs as wide as most of its lines, so a title across two columns does not join them.
        inside = [line.bbox for line in lines if line.bbox[0] < x1 and line.bbox[2] > x0]
        column = (median(b[0] for b in inside), median(b[2] for b in inside)) if inside else (x0, x1)
        above = [b for b in inside if b[3] <= y + 0.5]
        at_margin = bool(above) and (abs(x0 - min(b[0] for b in above)) <= MARGIN + 1 or abs(x1 - max(b[2] for b in above)) <= MARGIN + 1)
        found.append(_Separator(y, is_drawn, x0, x1, column, at_margin, min((at for at in across if at > y + 1), default=math.inf)))
    return sorted(found, key=lambda s: s.y)


def _noted(block: Block) -> bool:
    """A block the margin bands already took for a footnote."""
    return block.source == "text_layer" and block.role == "footnote"


def _below(blocks: list[Block], page, separator: _Separator) -> list[Line]:
    """The lines under the separator, in its own column."""
    y, (x0, x1) = separator.y, separator.column

    def inside(line: Line) -> bool:
        room = NUMBER_COLUMN if _NUMBER_ONLY.fullmatch(line.text) else 0.0  # note numbers may stand beside the column
        return line.bbox[0] < x1 + room and line.bbox[2] > x0 - room

    return sorted((line for block in blocks if _text_layer(block) or _noted(block) for line in block.lines
                   if line.bbox[1] >= y - 0.5 and line.bbox[1] + line.bbox[3] < 2 * separator.end and inside(line)
                   and not _SEPARATOR_TEXT.fullmatch(line.text) and not _is_page_number(line, page)),
                  key=lambda line: (line.bbox[1], line.bbox[0]))


def _note_starts(lines: list[Line], numbers: list[_Number], y: float) -> dict[int, int]:
    """id(line) -> note number, for each line below the separator that starts a note."""
    cited = {n.value for n in numbers if n.reference and n.y < y}
    right = max((line.bbox[2] for line in lines), default=0.0)
    starts: dict[int, int] = {}
    last = None
    for line in lines:
        x0, top, x1, bottom = line.bbox
        values = [n.value for n in numbers if top <= n.y <= bottom + 1 and x0 - 1 <= n.x0 and n.x1 <= x1 + 1
                  and (n.x1 >= max(x1, right - MARGIN) - MARGIN or (line.direction == "ltr" and n.x0 <= x0 + MARGIN))]
        leading = _NOTE_NUMBER.match(line.text)
        if leading:
            values.append(int(leading[1]))
        value = next((v for v in values if (v in cited or (last is not None and v == last + 1)) and (last is None or v > last)), None)
        if value is not None:
            starts[id(line)] = last = value
    return starts


def _still_body(lines: list[Line], starts: dict[int, int], numbers: list[_Number], separator: _Separator) -> bool:
    """Whether the text below the separator refers to a note that starts further down."""
    tops = {value: line.bbox[1] for line in lines if (value := starts.get(id(line))) is not None}
    every = [(int(m[1]), line.bbox[1]) for line in lines if (m := _NOTE_NUMBER.match(line.text))]
    x0, x1 = separator.column
    return any(n.reference and n.y >= separator.y and n.x0 < x1 and n.x1 > x0 and any(v == n.value and top > n.y + 1 for v, top in [*tops.items(), *every]) for n in numbers)


def _proved(blocks: list[Block], page, separators: list[_Separator], numbers: list[_Number]) -> _Separator | None:
    """The highest separator with a cited note right below it, unless the same notes start again below a lower one:
    then what the first one heads is a numbered list."""
    found = []
    for separator in separators:
        lines = _below(blocks, page, separator)
        starts = _note_starts(lines, numbers, separator.y)
        if not starts or _still_body(lines, starts, numbers, separator):
            continue
        # The author's own note, marked with an asterisk, stands before the first numbered one.
        if id(lines[0]) in starts or (_STARRED.match(lines[0].text) and next(iter(starts.values())) == 1):
            found.append((separator, next(iter(starts.values()))))
    return next((separator for i, (separator, first) in enumerate(found) if all(later > first for _, later in found[i + 1:])), None)


def _sizes(y: float, sizes: list[tuple[float, float]]) -> tuple[float, float]:
    """The usual size of the characters above and below a separator."""
    above, below = [s for at, s in sizes if at < y], [s for at, s in sizes if at >= y]
    return (median(above) if above else 0.0), (median(below) if below else 0.0)


def _continued(blocks: list[Block], page, separators: list[_Separator], numbers: list[_Number], sizes, known) -> _Separator | None:
    """A separator like one proved elsewhere, with smaller text than the body's below it."""
    for separator in separators:
        size = _sizes(separator.y, sizes)[1]
        if any(separator.like(other) and size < (1 - SAME_SIZE) * body for other, body in known):
            lines = _below(blocks, page, separator)
            if lines and not _still_body(lines, _note_starts(lines, numbers, separator.y), numbers, separator):
                return separator
    return None


def _is_page_number(line: Line, page) -> bool:
    return bool(_DRESSED_NUMBER.fullmatch(line.text)) or (line.bbox[1] >= PAGE_NUMBER_FROM * page.height and bool(_PAGE_NUMBER.fullmatch(line.text)))


def _pieces(block: Block, separator: _Separator, below: set[int], starts: dict[int, int]) -> list[Block]:
    """A body block cut into the body above the zone, the separator, and the notes below it."""
    marks = []
    for line in block.lines:
        typed = not separator.drawn and _SEPARATOR_TEXT.fullmatch(line.text) and abs(line.bbox[1] - separator.y) <= 0.5
        marks.append("separator" if typed else "footnote" if id(line) in below else "body")
    if set(marks) == {"body"}:
        return [block]
    out = []
    start = 0
    for k in range(1, len(marks) + 1):
        if k == len(marks) or marks[k] != marks[start] or (marks[k] == "footnote" and id(block.lines[k]) in starts):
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


@dataclass(frozen=True)
class PrintedNotes:
    calls: list[_Number]
    lines: list[Line]
    starts: dict[int, int]


def mark(doc: Document, pdf_bytes: bytes) -> dict[int, PrintedNotes]:
    import pypdfium2 as pdfium

    pages = {p.index: p for p in doc.pages if p.width > 0 and p.height > 0}
    grouped: dict[int, list[Block]] = {}
    for block in doc.blocks:
        if block.page in pages:
            grouped.setdefault(block.page, []).append(block)
    changed: dict[int, list[Block]] = {}
    seen: dict[int, tuple[list[_Separator], list[_Number], list[tuple[float, float]]]] = {}
    try:
        with closing(pdfium.PdfDocument(pdf_bytes)) as pdf:
            for index in sorted(grouped):
                if time_up(doc):
                    break
                if not any(_text_layer(b) for b in grouped[index]):
                    continue
                try:
                    with closing(pdf[index]) as page:
                        separators = _separators(grouped[index], _drawn_rules(page, frame_of(page)), pages[index])
                        if separators:
                            seen[index] = (separators, *_read(page, frame_of(page)))
                except pdfium.PdfiumError:
                    continue
    except pdfium.PdfiumError:
        return {}
    zones = {index: found for index, (separators, numbers, _) in seen.items()
             if (found := _proved(grouped[index], pages[index], separators, numbers))}
    proved = set(zones)
    evidence = {}
    known = [(found, _sizes(found.y, seen[index][2])[0]) for index, found in zones.items()]
    for index, (separators, numbers, sizes) in seen.items():
        if known and index not in zones and (found := _continued(grouped[index], pages[index], separators, numbers, sizes, known)):
            zones[index] = found
    for index, separator in zones.items():
        y = separator.y
        lines = _below(grouped[index], pages[index], separator)
        starts = _note_starts(lines, seen[index][1], y)
        if len(lines) > 1 and _PAGE_NUMBER.fullmatch(lines[-1].text) and id(lines[-1]) not in starts:
            lines.pop()  # a page number well above the edge of the page
        # Retain only the evidence from the existing pass. A continuation
        # under the next page's rule may still belong to this page's last note.
        if index in proved and (index + 1 not in zones or index + 1 in proved):
            numbers = seen[index][1]
            body_size, note_size = _sizes(y, seen[index][2])
            if 0 < note_size < (1 - SAME_SIZE) * body_size:
                evidence[index] = PrintedNotes([n for n in numbers if n.reference and n.y < y], lines, starts)
        below = {id(line) for line in lines}
        arranged: list[Block] = []
        notes: list[Block] = []
        for block in grouped[index]:
            for piece in (_pieces(block, separator, below, starts) if _text_layer(block) else [block]):
                in_zone = "footnote_zone" in piece.flags or "footnote_separator" in piece.flags or (_noted(piece) and any(id(line) in below for line in piece.lines))
                (notes if in_zone else arranged).append(piece)
        if any(_noted(block) for block in grouped[index]):
            notes.sort(key=lambda block: block.bbox[1])  # the bands had taken some of the notes out of their place
        if not any("footnote_zone" in b.flags for b in notes):
            continue  # the margin bands had found them all
        footers = [b for b in arranged if b.role == "footer"]
        changed[index] = [b for b in arranged if b.role != "footer"] + notes + footers
        pages[index].flags = [*pages[index].flags, "footnote_zone"]
    if not changed:
        return evidence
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
    return evidence
