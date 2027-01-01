"""Roles supported by one scan. Only reclassify intact blocks, never edit an OCR line."""

from dataclasses import replace
import re
from statistics import median

from heocr.contract import Block, Document, Line, Page
from heocr.ocr.routes import PHOTO_CAPTURES
from heocr.pdf.document_roles import _split_safe

_SUBJECT = re.compile(r"הני?דון\s*:\s*[א-ת]")
_PATH = re.compile(r"([1-9][0-9]?(?:\.[1-9][0-9]?){1,3})\.? +[א-ת]")
_NUMBER = re.compile(r"[1-9][0-9]{0,2}|[-–—] *[1-9][0-9]{0,2} *[-–—]")
_PAGE_OF = re.compile(r"עמוד +([1-9][0-9]{0,3}) +מתוך +([1-9][0-9]{0,3})")


def _subject(block: Block, page: Page) -> bool:
    """The centred subject of a letter, including a short centred wrap."""
    if len(block.lines) > 2 or not _SUBJECT.match(block.text) or len(block.text.split()) < 3:
        return False
    for line in block.lines:
        left, top, right, bottom = line.bbox
        if not (.06 * page.height < top < bottom < .48 * page.height
                and abs(left + right - page.width) < .12 * page.width
                and right - left < .75 * page.width):
            return False
    return True


def _byline_title(block: Block, lines: list[Line], page: Page) -> bool:
    """A large opening line over a separate, centred 'by' and author."""
    if len(block.lines) != 1 or block.lines[0] is not lines[0] or len(lines) < 7 or lines[1].text.strip() != "מאת":
        return False
    title, by, author = lines[:3]
    if (not re.fullmatch(r"[א-ת\u0591-\u05c7 ]+", title.text)
            or len(re.findall("[א-ת]", title.text)) < 4 or not re.search("[א-ת]", author.text)):
        return False
    left, top, right, bottom = title.bbox
    centre = (left + right) / 2
    h = bottom - top
    prose = [row for row in lines[3:] if row.bbox[2] - row.bbox[0] > .5 * page.width and len(row.text) >= 25]
    return (len(prose) >= 4 and .1 * page.height < top < .5 * page.height
            and h > 1.4 * median(row.bbox[3] - row.bbox[1] for row in prose)
            and abs(centre - page.width / 2) < .1 * page.width
            and all(abs((row.bbox[0] + row.bbox[2]) / 2 - centre) < .04 * page.width for row in (by, author))
            and 0 < by.bbox[1] - bottom < 2 * h and 0 < author.bbox[1] - by.bbox[3] < 2 * h)


def _clause(block: Block, page: Page) -> tuple[int, ...] | None:
    """A numbered paragraph, not an amount or a short numbered heading."""
    first, *rest = block.lines
    match = _PATH.match(first.text)
    if not match or not rest or len(first.text.split()) < 4:
        return None
    left, top, edge, _ = first.bbox
    if edge - left < .45 * page.width or not .06 * page.height < top < .86 * page.height:
        return None
    for line in rest:
        inset = edge - line.bbox[2]
        if not .015 * page.width < inset < .16 * page.width or not line.text.strip() or _PATH.match(line.text):
            return None
    return tuple(map(int, match[1].split(".")))


def _numbered_head(block: Block, page: Page, lines: list[Line], boxes: list[list[float]]) -> bool:
    """Test for an outer folio and a centred title boxed as one line."""
    line = block.lines[0]
    left, top, right, bottom = line.bbox
    if len(block.lines) != 1 or bottom > .12 * page.height or not 0 < bottom - top <= .03 * page.height:
        return False
    words = line.text.split()
    if not 2 <= len(words) <= 5:
        return False
    at_right = words[0].isdecimal()
    number = words[0] if at_right else words[-1]
    title = words[1:] if at_right else words[:-1]
    if (not re.fullmatch("[1-9][0-9]{1,2}", number) or not all(re.fullmatch("[א-ת]+", w) for w in title)
            or title[0] in {"פרק", "סעיף", "סימן", "חלק", "טבלה", "איור"}
            or not any(w == number and score >= 60 for w, score in line._words)):
        return False
    if any(b is not line.bbox and b[1] < bottom + .008 * page.height for b in boxes):
        return False

    # Compare with full prose lines. A normal-width phrase ending in a
    # number, or one set in display type, is not evidence of a gap.
    body = [row for row in lines if row.bbox[2] - row.bbox[0] > .55 * page.width and len(row.text) >= 25][:6]
    if len(body) < 4 or bottom - top > 1.4 * median(row.bbox[3] - row.bbox[1] for row in body):
        return False
    step = median((row.bbox[2] - row.bbox[0]) / len(row.text) for row in body)
    edge = 2 if at_right else 0
    return (abs(line.bbox[edge] - median(row.bbox[edge] for row in body)) < .035 * page.width
            and abs(line.bbox[2 - edge] - page.width / 2) <= .15 * page.width
            and right - left - step * len(line.text) > .20 * page.width)


def _folio(block: Block, page: Page, boxes: list[list[float]]) -> str | None:
    if len(block.lines) != 1:
        return None
    text = block.text.strip()
    explicit = _PAGE_OF.fullmatch(text)
    if explicit:
        if int(explicit[1]) > int(explicit[2]):
            return None
    elif not _NUMBER.fullmatch(text):
        return None
    framed = not explicit and not text.isdecimal()
    box = block.lines[0].bbox
    left, top, right, bottom = box
    if not (0 < bottom - top <= .022 * page.height and abs(left + right - page.width) <= .12 * page.width
            and 0 < right - left <= (.28 if explicit else .18 if framed else .11) * page.width):
        return None
    # Bare numbers need a clear band to themselves. A printed page count
    # may have a publisher's address below it.
    gap = (.004 if explicit or framed else .015) * page.height
    band = (.13 if framed else .09) * page.height
    other = (b for b in boxes if b is not box)
    if explicit and top >= .88 * page.height:
        clear = all(b[3] <= top - gap or b[1] >= bottom + gap for b in other)
        return "footer" if clear else None
    if bottom <= band and all(b[1] >= bottom + gap for b in other):
        return "header"
    if top >= page.height - band and all(b[3] <= top - gap for b in other):
        return "footer"
    return None


def mark(doc: Document) -> bool:
    """Return whether any structured role changed, preserving the original plain view."""
    if (len(doc.pages) != 1 or doc.page_count not in (None, 1) or not doc._rtl
            or (doc._ocr_settings or {}).get("capture_type") in PHOTO_CAPTURES):
        return False
    page = doc.pages[0]
    if (page.route != "ocr" or not 0 < page.width < page.height or page.signals.get("ocr_page_turn_degrees")
            or "time_limit_reached" in page.flags or "ocr_call_failed" in doc.flags
            or any(b.half or b.page != page.index for b in doc.blocks)):
        return False
    lines = [line for b in doc.blocks for line in b.lines or () if line.text.strip()]
    # A few display lines or a grid of figures alone give no body to compare with.
    if sum(len(re.findall("[א-ת]", line.text)) >= 12 for line in lines) < 4:
        return False
    boxes = [line.bbox for line in lines]
    boxes.extend(b.bbox for b in doc.blocks if not b.lines and b.bbox)
    found = {}
    previous = None
    for i, block in enumerate(doc.blocks):
        if not (_split_safe(block) and block.source == "ocr" and block.level is None
                and (block.ocr or {}).get("engine") in {"crnn", "tesseract"}):
            previous = None
            continue
        role = _folio(block, page, boxes)
        if not role and _numbered_head(block, page, lines, boxes):
            role = "header"
        if role:
            found[i] = replace(block, role=role, flags=[*block.flags, "page_furniture"])
        elif _subject(block, page) or _byline_title(block, lines, page):
            found[i] = replace(block, kind="heading", level=1)
        path = _clause(block, page)
        if path and previous and path[:-1] == previous[:-1] and path[-1] == previous[-1] + 1:
            a, b = doc.blocks[i - 1], block
            gap = b.lines[0].bbox[1] - a.lines[-1].bbox[3]
            if (abs(a.lines[0].bbox[2] - b.lines[0].bbox[2]) <= .015 * page.width
                    and -.01 * page.height <= gap <= .05 * page.height):
                # Leave the marker inline. It has its own word scores and number boxes.
                for j in (i - 1, i):
                    found[j] = replace(doc.blocks[j], kind="list_item", level=len(path) - 1)
        previous = path
    if not found:
        return False
    if doc._plain_blocks is None:
        doc._plain_blocks = tuple(doc.blocks)
    for i, block in found.items():
        doc.blocks[i] = block
    return True
