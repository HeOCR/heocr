"""Short bold headings in the same type size as the prose below them.

Measure the ink while the scan is available. Split blocks only after page order,
margin roles and text repairs have settled. No new recognition or reordering.
"""

from dataclasses import replace
from itertools import groupby
import re

from heocr.contract import Block, Document, Line
from heocr.pdf.document_roles import _split_safe
from heocr.pdf.list_items import _build

BOLD_OPENINGS = True
_FLAG = "ocr_bold_heading"
_LETTERS = re.compile("[א-ת]")
_MARKER = re.compile(r"^(?:\d{1,3}|[א-ת])?[.)]\s+")
_OTHER = re.compile(r"(?:תרשים|איור|לוח|טבלה|תמונה|גרף|חתימה|לכבוד|בברכה|שלום רב|כתובת|טלפון|שם)(?:\s|$)")


def _ink(gray, box):
    """Mean ink run length across both axes, excluding any underline.

    Count runs in the bitmap and its transpose. The same size letters in
    heavier type have longer runs. A rule must span most of the line.
    """
    from PIL import Image

    x, y, right, bottom = box
    w, h = right - x, bottom - y
    if not (12 <= h <= 128 and 3 * h <= w <= 4096 and 0 <= x < right <= gray.width
            and 0 <= y < bottom <= gray.height):
        return None
    tile = gray.crop((x, y, right, min(gray.height, bottom + h // 2)))
    dark, paper = tile.getextrema()
    if paper - dark < 100:
        return None
    mask = tile.point(lambda v: 255 if v < (dark + paper) / 2 else 0)
    pixels = mask.tobytes()
    rule = next((i for i in range(2 * h // 3, mask.height)
                 if pixels.count(255, i * w, (i + 1) * w) >= .7 * w), None)
    mask = mask.crop((0, 0, w, min(h, rule or h)))
    data = mask.tobytes()
    runs = data.count(b"\x00\xff") + mask.transpose(Image.Transpose.TRANSPOSE).tobytes().count(b"\x00\xff")
    if runs < 20:
        return None
    area = data.count(255)
    return 2 * area / runs, area / w, rule is not None


def _heading(gray, title: Line, below: list[Line], previous: Line | None, scale: float) -> bool:
    text = title.text.strip()
    words = _MARKER.sub("", text)
    if not (len(words) <= 70 and 2 <= len(words.split()) <= 9 and len(_LETTERS.findall(words)) >= 6
            and _LETTERS.match(words) and not _OTHER.match(words) and not re.search(r"[\d@_]|\.\.|[.!?,;]$", words)):
        return False
    if (len(below) >= 3 and below[0].text.strip() in (".", "•")
            and below[1].bbox[1] <= below[0].bbox[1] < below[1].bbox[3] and below[0].bbox[0] >= below[1].bbox[2]):
        below = below[1:]  # detached bullet beside the first prose line
    if len(below) < 2 or any(len(_LETTERS.findall(line.text)) < 16 for line in below[:2]):
        return False
    x, y, right, bottom = title.bbox
    a, top, edge, end = below[0].bbox
    b, second, far, last = below[1].bbox
    h = end - top
    width = max(edge - a, far - b)
    if not (h > 0 and .07 * gray.height <= y * scale <= .8 * gray.height
            and .65 * h <= bottom - y <= 1.55 * h and .7 * h <= last - second <= 1.3 * h
            and 0 <= top - bottom <= 4 * h and 0 <= second - end <= 1.6 * h
            and right - x <= .65 * width and min(edge - a, far - b) >= .3 * width
            and abs(edge - far) <= .1 * width and -.5 * width <= right - edge <= .25 * width
            and min(right, edge) - max(x, a) >= .3 * (right - x)):
        return False
    above = y - previous.bbox[3] if previous is not None else None
    if above is not None and above < h:
        return False
    measures = [_ink(gray, [round(v * scale) for v in line.bbox]) for line in (title, *below[:2])]
    if not all(measures):
        return False
    (stroke, density, underlined), one, two = measures
    # Numbered lists also have short, bold entries. Require the title itself
    # to be underlined and the prose to start further in than the number.
    spaced = above is not None and min(above, top - bottom) >= 1.5 * h
    if words != text and not (underlined and right - edge >= h):
        return False
    if (text.endswith(":") and words == text
            and not (spaced or underlined and above is not None and above >= 2 * h)):
        return False
    centred = abs((x + right) - (a + edge)) <= 2 * h
    # With no other emphasis, insist on a more pronounced change of weight.
    heavier = 1.25 if underlined or centred or spaced else 1.5
    if stroke < heavier * max(one[0], two[0]) or density < 1.2 * max(one[1], two[1]):
        return False
    # A drawn blank beside the text makes this a field, even if the label itself is underlined.
    start, stop = max(0, round(a * scale)), round((x - h / 2) * scale)
    if stop - start >= 3 * h * scale:
        beside = gray.crop((start, round(y * scale), stop, round((bottom + h / 2) * scale)))
        dark = beside.point(lambda v: 255 if v < 128 else 0)
        if b"\xff" * round(3 * h * scale) in dark.tobytes():
            return False
    return True


def _eligible(block: Block) -> bool:
    return (block.source == "ocr" and _split_safe(block) and (block.ocr or {}).get("engine") in ("crnn", "tesseract")
            and not (block.half or block.fields or block.bidi_runs or "ocr_form_entry" in block.flags))


def collect(gray, blocks: list[Block], scale: float) -> None:
    """Use adjacent lines in reading order, stopping at tables and non-body blocks."""
    if not BOLD_OPENINGS:
        return
    for eligible, group in groupby(blocks, _eligible):
        if not eligible:
            continue
        lines = [line for block in group for line in block.lines]
        for i, title in enumerate(lines[:-2]):
            if _heading(gray, title, lines[i + 1:i + 4], lines[i - 1] if i else None, scale):
                title._bold_heading = True


def _pieces(block: Block) -> list[Block]:
    """Split around a single heading, only when each part can keep its own scores."""
    if len(block.lines) == 1:
        return [replace(block, flags=list(block.flags))]
    if (block.checks or block.repairs or block.ocr["engine"] != "crnn"
            or block.ocr.get("layout_words") != sum(len(line._words) for line in block.lines)):
        return []
    parts = []
    for _, group in groupby(block.lines, lambda line: line._bold_heading):
        lines = list(group)
        scores = [score for line in lines for _, score in line._words]
        valid = [score for score in scores if score >= 0]
        ocr = dict(block.ocr, layout_words=len(scores), layout_confidence=round(sum(valid) / len(valid), 2) if valid else None)
        parts.append(_build(block, lines, ["ocr_heading_split"], ocr=ocr))
    return parts


def mark(doc: Document) -> None:
    """Preserve the exact plain-text view, including paragraph joins."""
    if not BOLD_OPENINGS:
        return
    changes = {}
    for block in doc.blocks:
        if (not block.lines or block.page is None or sum(line._bold_heading for line in block.lines) != 1
                or not _eligible(block)):
            continue
        parts = _pieces(block)
        if not parts:
            continue
        heading = next(b for b in parts if b.lines[0]._bold_heading)
        heading.kind, heading.level = "heading", 1
        heading.flags.append(_FLAG)
        changes[id(block)] = parts
        page = doc.pages[block.page]
        if _FLAG not in page.flags:
            page.flags.append(_FLAG)
        page.signals["ocr_bold_headings"] = page.signals.get("ocr_bold_headings", 0) + 1
    if changes:
        if doc._plain_blocks is None:
            doc._plain_blocks = tuple(doc.blocks)
        doc.blocks[:] = [part for block in doc.blocks for part in changes.get(id(block), [block])]
