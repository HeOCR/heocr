"""Set a conspicuously larger Hebrew line apart from the prose it introduces.

Measure only the start of a print block and the lines immediately below it in
reading order. Never assemble a title from fragments or move it between columns.
"""

from dataclasses import replace
from itertools import groupby
import re
from statistics import median

from heocr.contract import Block, Document, Line, Page
from heocr.pdf.document_roles import _split_safe
from heocr.pdf.list_items import _build

PRINTED_HEADINGS = True
_FLAG = "ocr_printed_heading"
_HEBREW = re.compile("[א-ת]")
_CAPTION = re.compile(r"(?:תרשים|איור|לוח|טבלה|תמונה|גרף|חתימה|לכבוד|בברכה|שלום רב)(?:\s|$)")
_LARGER = 1.3  # both the ink height and the mean advance, relative to nearby prose


def _height(line: Line) -> float:
    return line.bbox[3] - line.bbox[1]


def _advance(line: Line) -> float:
    return (line.bbox[2] - line.bbox[0]) / max(1, len(line.text.strip()))


def _above(title: Line, body: list[Line], page: Page, previous: Line | None) -> bool:
    """Three lines of similar print starting at the same edge under larger type."""
    left, top, right, bottom = title.bbox
    text = title.text.strip()
    if not (.07 * page.height <= top < .8 * page.height and 2 <= len(text.split()) <= 9
            and len(text) <= 60 and len(_HEBREW.findall(text)) >= 8 and _HEBREW.match(text)
            and text[-1].isalpha() and not _CAPTION.match(text) and not re.search(r"[\d:@_]|\.\.", text)):
        return False
    h = median(map(_height, body))
    if not (h > 0 and _LARGER * h <= bottom - top <= 3 * h
            and _advance(title) >= _LARGER * median(map(_advance, body))):
        return False
    a, y, b, _ = body[0].bbox
    if not (0 <= y - bottom <= 3 * h and min(right, b) - max(left, a) >= .35 * min(right - left, b - a)):
        return False
    if previous is not None:
        # A new column may start beside the end of the preceding one.
        x0, _, x1, end = previous.bbox
        if min(right, x1) > max(left, x0) and top - end < h:
            return False
    return (all(.7 * h <= _height(line) <= 1.25 * h and abs(line.bbox[2] - b) <= h
                and line.bbox[2] - line.bbox[0] >= 10 * h and len(_HEBREW.findall(line.text)) >= 15
                for line in body)
            and all(-.15 * h <= second.bbox[1] - first.bbox[3] <= 1.6 * h for first, second in zip(body, body[1:])))


def _print(block: Block) -> bool:
    return (block.source == "ocr" and _split_safe(block) and (block.ocr or {}).get("engine") in ("crnn", "tesseract")
            and not (block.half or block.fields or block.bidi_runs or "ocr_form_entry" in block.flags))


def _separate(block: Block) -> list[Block]:
    """Split before assigning kind. Never copy whole-block counts or checks to both pieces."""
    if len(block.lines) == 1:
        return [replace(block, flags=list(block.flags))]
    if (block.checks or block.repairs or block.ocr["engine"] != "crnn"
            or block.ocr.get("layout_words") != sum(len(line._words) for line in block.lines)):
        return []
    pieces = []
    for lines in (block.lines[:1], block.lines[1:]):
        scores = [score for line in lines for _, score in line._words]
        valid = [score for score in scores if score >= 0]
        ocr = dict(block.ocr, layout_words=len(scores), layout_confidence=round(sum(valid) / len(valid), 2) if valid else None)
        pieces.append(_build(block, lines, ["ocr_heading_split"], ocr=ocr))
    return pieces


def mark(doc: Document) -> None:
    """Keep the original plain-text view, as for headings from PDF tags."""
    if not PRINTED_HEADINGS:
        return
    pages = {p.index: p for p in doc.pages if p.route == "ocr" and not p.signals.get("ocr_page_turn_degrees")}
    changes = {}
    for index, group in groupby(doc.blocks, key=lambda b: b.page):
        page = pages.get(index)
        if page is None:
            continue
        blocks = list(group)
        # The last ordinary line above small notes is not display type.
        heights = [_height(line) for block in blocks if block.role == "body"
                   for line in block.lines or () if len(line.text) >= 20]
        usual = median(heights) if heights else 0
        for i, block in enumerate(blocks):
            if not block.lines or _height(block.lines[0]) < _LARGER * usual or not _print(block):
                continue
            body = block.lines[1:4]
            if len(block.lines) == 1 and i + 1 < len(blocks) and _print(blocks[i + 1]):
                body = blocks[i + 1].lines[:3]
            previous = blocks[i - 1].lines[-1] if i and blocks[i - 1].lines else None
            if len(body) != 3 or not _above(block.lines[0], body, page, previous):
                continue
            pieces = _separate(block)
            if not pieces:
                continue
            heading = pieces[0]
            heading.kind, heading.level = "heading", 1
            heading.flags.append(_FLAG)
            changes[id(block)] = pieces
            if _FLAG not in page.flags:
                page.flags.append(_FLAG)
            page.signals["ocr_printed_headings"] = page.signals.get("ocr_printed_headings", 0) + 1
    if changes:
        if doc._plain_blocks is None:
            doc._plain_blocks = tuple(doc.blocks)
        doc.blocks[:] = [piece for block in doc.blocks for piece in changes.get(id(block), [block])]
