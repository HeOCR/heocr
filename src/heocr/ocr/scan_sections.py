"""Underlined Hebrew section labels on scanned pages.

An underline is evidence about the print. Wait for margin roles, repairs and
reading order to settle before using it. Speaker names and form labels are
often underlined too, so require a centred or explicitly numbered opening.
"""

from collections import defaultdict
from dataclasses import replace
from itertools import groupby
import re

from heocr.contract import Block, Document, Line, Page
from heocr.pdf.document_roles import _split_safe
from heocr.pdf.list_items import _build

UNDERLINED_SECTIONS = True
_FLAG = "ocr_underlined_heading"
_LETTER = re.compile("[א-ת]")
_NUMBER = re.compile(r"^(?:\d{1,3}|[א-ת])[.)]\s+")
_LABEL = re.compile(r"(?:שם|חתימה|כתובת|טלפון|תאריך|לכבוד|בברכה|תרשים|טבלה|איור|תמונה|גרף|לוח)(?:\s|$)")


def _underline(gray, box) -> bool:
    x, y, right, bottom = box
    w, h = right - x, bottom - y
    if not (12 <= h <= 128 and 3 * h <= w <= .58 * gray.width and 0 <= x < right <= gray.width
            and 0 <= y < bottom <= gray.height):
        return False
    tile = gray.crop((x, y, right, min(gray.height, bottom + h // 2)))
    dark, paper = tile.getextrema()
    if paper - dark < 100:
        return False
    ink = tile.point(lambda v: int(v < (dark + paper) / 2)).tobytes()
    # A thin stroke under most of the letters, never a solid bar.
    rows = [i for i in range(tile.height) if ink.count(1, i * w, (i + 1) * w) >= .70 * w]
    return bool(rows and rows[0] >= 2 * h // 3 and rows[-1] - rows[0] < .22 * h)


def collect(gray, blocks: list[Block], scale: float) -> None:
    if not UNDERLINED_SECTIONS:
        return
    for block in blocks:
        if block.source != "ocr" or not _split_safe(block):
            continue
        for line in block.lines[:2]:
            line._scan_underline = _underline(gray, [round(v * scale) for v in line.bbox])


def _centred(line: Line, page: Page) -> bool:
    return abs(line.bbox[0] + line.bbox[2] - page.width) <= .11 * page.width


def _opens(title: Line, below: Line, previous: Line | None, page: Page) -> bool:
    text = title.text.strip()
    words = _NUMBER.sub("", text)
    if not (len(text) <= 68 and 2 <= len(text.split()) <= 10 and len(_LETTER.findall(words)) >= 6
            and _LETTER.match(words) and not _LABEL.match(words) and not re.search(r"[@_]|\.\.|[.!?,;:]$", words)):
        return False
    if words == text and (not _centred(title, page) or any(c.isdigit() for c in words)):
        return False
    x, y, right, bottom = title.bbox
    a, top, edge, end = below.bbox
    # An underlined list item flush with the lines below is not a section.
    if words != text and right - edge < end - top:
        return False
    h = bottom - y
    if previous and y - previous.bbox[3] < .45 * h:
        return False
    # Two stacked underlined lines can be the issuer and the document title.
    return (.09 * page.height <= y < .88 * page.height and 0 <= top - bottom <= min(6 * h, .085 * page.height)
            and min(right, edge) - max(x, a) >= .3 * min(right - x, edge - a)
            and len(_LETTER.findall(below.text)) >= 8 and not (below._scan_underline and _centred(below, page)))


def _eligible(block: Block) -> bool:
    return (block.source == "ocr" and _split_safe(block) and (block.ocr or {}).get("engine") in ("crnn", "tesseract")
            and not (block.half or block.fields or block.bidi_runs or "ocr_form_entry" in block.flags))


def _separate(block: Block) -> list[Block]:
    if len(block.lines) == 1:
        return [replace(block, flags=list(block.flags))]
    if (block.checks or block.repairs or block.ocr["engine"] != "crnn"
            or block.ocr.get("layout_words") != sum(len(line._words) for line in block.lines)):
        return []
    # Only the original layout has per-word scores. Never duplicate the block totals.
    parts = []
    for lines in (block.lines[:1], block.lines[1:]):
        scores = [score for line in lines for _, score in line._words]
        valid = [score for score in scores if score >= 0]
        ocr = dict(block.ocr, layout_words=len(scores), layout_confidence=round(sum(valid) / len(valid), 2) if valid else None)
        parts.append(_build(block, lines, ["ocr_heading_split"], ocr=ocr))
    return parts


def mark(doc: Document) -> None:
    if not UNDERLINED_SECTIONS:
        return
    pages = {p.index: p for p in doc.pages if p.route == "ocr"}
    seen = defaultdict(set)
    for b in doc.blocks:
        if b.page in pages and b.lines and b.lines[0]._scan_underline:
            seen[b.lines[0].text.strip()].add(b.page)
    if not seen:
        return
    changes = {}
    for index, group in groupby(doc.blocks, key=lambda b: b.page):
        if index not in pages:
            continue
        page = pages[index]
        blocks = list(group)
        for i, block in enumerate(blocks):
            if not block.lines or not block.lines[0]._scan_underline or not _eligible(block):
                continue
            title = block.lines[0]
            if len(seen[title.text.strip()]) > 1:
                continue
            if len(block.lines) > 1:
                below = block.lines[1]
            elif i + 1 < len(blocks) and _eligible(blocks[i + 1]):
                below = blocks[i + 1].lines[0]
            else:
                continue
            previous = blocks[i - 1].lines[-1] if i and blocks[i - 1].lines else None
            if not _opens(title, below, previous, page):
                continue
            parts = _separate(block)
            if not parts:
                continue
            parts[0].kind = "heading"  # no hierarchy inferred from the underline
            parts[0].flags.append(_FLAG)
            changes[id(block)] = parts
            if _FLAG not in page.flags:
                page.flags.append(_FLAG)
            page.signals["ocr_underlined_headings"] = page.signals.get("ocr_underlined_headings", 0) + 1
    if changes:
        if doc._plain_blocks is None:
            doc._plain_blocks = tuple(doc.blocks)
        doc.blocks[:] = [part for block in doc.blocks for part in changes.get(id(block), [block])]
