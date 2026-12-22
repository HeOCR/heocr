"""Headings a PDF names itself, in its structure tags, as ``heading`` blocks.

A tagged PDF (Word and LibreOffice write one by default) marks each heading ``H1`` to ``H6``. The tag points at the
marked content on the page, and so at characters. This pass splits the text-layer block that holds the heading and
gives the heading its ``level``. No word changes: the plain-text view keeps the original blocks.

The size and weight of letters alone name no heading here: on real pages most bold or larger lines are none.
But authors also give a heading style to answers in a form, definitions and whole sentences, so a tag counts only where
the page bears it out:

- its characters fill whole lines, and nothing else stands on those lines (a run-in heading stays in its paragraph);
- these lines follow each other in one body block, at most ``_MAX_LINES`` of them: some files tag every paragraph as a heading;
- it holds a letter, at most ``_MAX_LETTERS`` letters and digits, and at most ``_SENTENCE`` if it ends as a sentence does;
- nearly all of it stands out from the page's other text: larger, or bold or of another colour where that
  text is not. A sentence with only its first words in bold does not.

A level is the tag's own, also where the levels skip one. An empty tag, or one whose text is not on the page, gives nothing.
"""

from collections import Counter, defaultdict
from contextlib import closing
import ctypes
import math
import re

from heocr.contract import Block, Document, Line, time_up
from heocr.pdf.document_roles import _split_safe
from heocr.pdf.frame import frame_of
from heocr.pdf.list_items import _build
from heocr.pdf.pdfium_lock import PDFIUM

_HEADING = re.compile(r"H([1-6]?)|Title")
_MAX_LINES = 3
_MAX_LETTERS = 120
_SENTENCE = 60  # a longer one that ends as a sentence does is a sentence
_LARGER = 1.1
_SHARE = .9  # of a heading's characters: a footnote sign in it may look otherwise
_MIN_BODY = 60  # characters of other text a page needs for a comparison
_FORCE_BOLD = 1 << 18  # font descriptor flag
_MAX_ELEMENTS = 20000  # structure elements looked at on one page


def _type(raw, element) -> str:
    size = raw.FPDF_StructElement_GetType(element, None, 0)
    if not 2 <= size <= 128:
        return ""
    value = ctypes.create_string_buffer(size)
    raw.FPDF_StructElement_GetType(element, value, size)
    return value.raw.decode("utf-16-le", errors="replace").rstrip("\0")


def _content_ids(raw, element) -> set[int]:
    """The marked-content ids below one element."""
    ids: set[int] = set()
    stack = [element]
    left = _MAX_ELEMENTS
    while stack and left > 0:
        element = stack.pop()
        left -= 1
        ids.update(raw.FPDF_StructElement_GetMarkedContentIdAtIndex(element, i)
                   for i in range(max(0, raw.FPDF_StructElement_GetMarkedContentIdCount(element))))
        for i in range(max(0, raw.FPDF_StructElement_CountChildren(element))):
            if child := raw.FPDF_StructElement_GetChildAtIndex(element, i):
                stack.append(child)
            else:
                ids.add(raw.FPDF_StructElement_GetChildMarkedContentID(element, i))
    return {i for i in ids if i >= 0}


def _tags(raw, page) -> list[tuple[int, set[int]]]:
    """The page's heading tags: (level, marked-content ids)."""
    tree = raw.FPDF_StructTree_GetForPage(page.raw)
    if not tree:
        return []
    try:
        found = []
        stack = [raw.FPDF_StructTree_GetChildAtIndex(tree, i) for i in range(max(0, raw.FPDF_StructTree_CountChildren(tree)))]
        left = _MAX_ELEMENTS
        while stack:
            element = stack.pop()
            if not element:
                continue
            left -= 1
            if left < 0:
                return []
            if m := _HEADING.fullmatch(_type(raw, element)):
                if ids := _content_ids(raw, element):
                    found.append((int(m.group(1) or 1), ids))
                continue
            stack.extend(raw.FPDF_StructElement_GetChildAtIndex(element, i) for i in range(max(0, raw.FPDF_StructElement_CountChildren(element))))
        return found
    finally:
        raw.FPDF_StructTree_Close(tree)


def _look(raw, text, index: int) -> tuple[bool, float, tuple[int, ...]]:
    """How one character is drawn: (bold, size on the page, colour)."""
    name = ctypes.create_string_buffer(128)
    flags = ctypes.c_int()
    raw.FPDFText_GetFontInfo(text.raw, index, name, 128, flags)
    matrix = raw.FS_MATRIX()
    scale = math.hypot(matrix.c, matrix.d) if raw.FPDFText_GetMatrix(text.raw, index, matrix) else 1.0
    colour = tuple(ctypes.c_uint() for _ in range(4))
    known = raw.FPDFText_GetFillColor(text.raw, index, *colour)
    return (b"bold" in name.value.lower() or bool(flags.value & _FORCE_BOLD), raw.FPDFText_GetFontSize(text.raw, index) * scale,
            tuple(c.value for c in colour[:3]) if known else ())


def _stands_out(looks: Counter, body: Counter) -> bool:
    """Whether nearly all characters of a heading are larger than the page's other text, or bold or of another colour where that is not."""
    if sum(body.values()) < _MIN_BODY:
        return True  # a title page
    size = Counter()
    bold = Counter()
    colour = Counter()
    for (heavy, points, paint), n in body.items():
        size[round(points, 1)] += n
        bold[heavy] += n
        colour[paint] += n
    usual, plain, paint = size.most_common(1)[0][0], not bold.most_common(1)[0][0], colour.most_common(1)[0][0]
    apart = sum(n for (heavy, points, ink), n in looks.items() if points >= _LARGER * usual or (heavy and plain) or ink != paint)
    return apart >= _SHARE * sum(looks.values())


def _heading_lines(raw, page, tags: list[tuple[int, set[int]]], lines: list[Line]) -> dict[int, tuple[int, int]]:
    """``id(line)`` -> (tag number, level) for the lines that one heading tag fills, where all of the tag's lines are filled."""
    owner = {content: number for number, (_, ids) in enumerate(tags) for content in ids}
    frame = frame_of(page)
    on_line: dict[int, set[int | None]] = defaultdict(set)
    lost: set[int] = set()  # tags with a character outside every line
    looks: dict[int | None, Counter] = defaultdict(Counter)
    with closing(page.get_textpage()) as text:
        left, right, bottom, top = (ctypes.c_double() for _ in range(4))
        for index in range(text.count_chars()):
            if chr(raw.FPDFText_GetUnicode(text.raw, index)).isspace():
                continue
            item = raw.FPDFText_GetTextObject(text.raw, index)
            number = owner.get(raw.FPDFPageObj_GetMarkedContentID(item)) if item else None
            looks[number][_look(raw, text, index)] += 1
            if not raw.FPDFText_GetCharBox(text.raw, index, left, right, bottom, top) or left.value >= right.value:
                continue
            x0, y0, x1, y1 = frame.box(left.value, bottom.value, right.value, top.value)
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            line = next((ln for ln in lines if ln.bbox[0] - 1 <= x <= ln.bbox[2] + 1 and ln.bbox[1] <= y <= ln.bbox[3]), None)
            if line is not None:
                on_line[id(line)].add(number)
            elif number is not None:
                lost.add(number)
    everything = sum(looks.values(), Counter())
    for number in range(len(tags)):
        # Where most of the page is tagged as headings, the other headings belong to the text to compare with.
        other = looks[None] if 2 * sum(looks[None].values()) >= sum(everything.values()) else everything - looks[number]
        if not _stands_out(looks[number], other):
            lost.add(number)
    mixed = {number for owners in on_line.values() if len(owners) > 1 for number in owners}
    return {line: (number, tags[number][0]) for line, owners in on_line.items() if len(owners) == 1
            for number in owners if number is not None and number not in mixed and number not in lost}


def _split(block: Block, marks: dict[int, tuple[int, int]], whole: set[int]) -> list[Block]:
    runs: list[tuple[tuple[int, int] | None, list[Line]]] = []
    for line in block.lines:
        mark = marks.get(id(line))
        if mark is not None and mark[0] not in whole:
            mark = None
        if runs and runs[-1][0] == mark:
            runs[-1][1].append(line)
        else:
            runs.append((mark, [line]))
    if all(mark is None for mark, _ in runs):
        return [block]
    out = [_build(block, lines, ["pdf_heading_split"]) if mark is None else
           _build(block, lines, ["pdf_tagged_heading"], kind="heading", level=mark[1]) for mark, lines in runs]
    # A block-level log has no line offsets: keep it once, on the first piece.
    out[0].checks = block.checks
    out[0].repairs = block.repairs
    return out


def _title(text: str) -> bool:
    letters = sum(c.isalnum() for c in text)
    return any(c.isalpha() for c in text) and letters <= (_SENTENCE if text.rstrip().endswith((".", ":", ";")) else _MAX_LETTERS)


def _whole(blocks: list[Block], marks: dict[int, tuple[int, int]]) -> set[int]:
    """The tags whose lines are one run of at most ``_MAX_LINES`` lines in one block, with a letter in it."""
    runs: dict[int, list[list[Line]]] = defaultdict(list)
    for block in blocks:
        previous = None
        for line in block.lines:
            number = marks.get(id(line), (None,))[0]
            if number is not None:
                if number != previous:
                    runs[number].append([])
                runs[number][-1].append(line)
            previous = number
    return {number for number, found in runs.items() if len(found) == 1 and len(found[0]) <= _MAX_LINES and _title(" ".join(line.text for line in found[0]))}


def mark(doc: Document, body: bytes) -> bool:
    """Make the lines under the PDF's own heading tags heading blocks. True if any block changed."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    if not callable(getattr(raw, "FPDFText_GetTextObject", None)) or not callable(getattr(raw, "FPDF_StructElement_GetChildMarkedContentID", None)):
        return False
    pages: dict[int, list[Block]] = defaultdict(list)
    for block in doc.blocks:
        if block.page is not None and block.source == "text_layer" and _split_safe(block):
            pages[block.page].append(block)
    if not pages or time_up(doc):
        return False
    pieces: dict[int, list[Block]] = {}
    try:
        with PDFIUM, closing(pdfium.PdfDocument(body)) as pdf:
            if not raw.FPDFCatalog_IsTagged(pdf.raw):
                return False
            for index, blocks in pages.items():
                if time_up(doc):
                    break
                try:
                    with closing(pdf[index]) as page:
                        tags = _tags(raw, page)
                        marks = _heading_lines(raw, page, tags, [line for b in blocks for line in b.lines]) if tags else {}
                except pdfium.PdfiumError:
                    continue
                whole = _whole(blocks, marks)
                if whole:
                    pieces.update((id(b), _split(b, marks, whole)) for b in blocks)
    except pdfium.PdfiumError:
        pass
    result = [piece for block in doc.blocks for piece in pieces.get(id(block), [block])]
    if [id(b) for b in result] == [id(b) for b in doc.blocks]:
        return False
    if doc._plain_blocks is None:
        doc._plain_blocks = tuple(doc.blocks)
    doc.blocks[:] = result
    return True
