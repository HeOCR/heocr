"""Ordering of detached notes in Hebrew OCR. Move whole blocks on one page only."""

from itertools import groupby
import re
from statistics import median

from heocr.contract import Block, Document, Page
from heocr.repairs import _HEBREW_END

_NOTE = re.compile(r"^\s*(?:\[(\d{1,3})\]|(\d{1,3})[.)]?)\s+[א-ת]")
# A note call is attached to prose or bracketed. Exclude decimals, dates and free-standing quantities. Notes are ordered
# after the pointed pass adds marks, so a word may end in its last point rather than its letter.
_CALL = re.compile(rf"\[(\d{{1,3}})\]|(?<=[{_HEBREW_END}])[,.:;!?]?(\d{{1,3}})(?=\s|$|[.,;:!?](?:\s|$))")


def _height(blocks: list[Block]) -> float:
    return median(line.bbox[3] - line.bbox[1] for b in blocks for line in b.lines)


def _footnote(blocks: list[Block], page: Page) -> list[Block] | None:
    """Read a small numbered bottom band at the end of the section containing its unique call."""
    starts = [(i, match) for i, b in enumerate(blocks) if b.bbox[1] >= .75 * page.height
              and (match := _NOTE.match(b.text))]
    if len(starts) != 1:
        return None
    start, match = starts[0]
    body, note = blocks[:start], blocks[start:]
    if len(body) < 3 or sum(len(b.lines) for b in note) < 2:
        return None
    h = _height(body)
    top = note[0].bbox[1]
    if any(_NOTE.match(line.text) for b in note for line in b.lines if line is not note[0].lines[0]):
        return None
    if (top - max(b.bbox[3] for b in body) < 2 * h or _height(note) > .85 * h
            or any(b.bbox[1] < top or b.bbox[3] > top + .15 * page.height for b in note)
            or any(not -h <= b.bbox[1] - a.bbox[3] <= h or not re.search("[א-ת]", b.text)
                   for a, b in zip(note, note[1:]))):
        return None
    number = match[1] or match[2]
    calls = [i for i, b in enumerate(body) for call in _CALL.finditer(b.text)
             if (call[1] or call[2]) == number]
    if len(calls) != 1:
        return None
    # A section break needs both whitespace and display type. Do not pull a note
    # into the middle of a paragraph or across a change of column.
    section = body[calls[0]:]
    if max(b.bbox[0] for b in section) >= min(b.bbox[2] for b in section):
        return None
    for i in range(calls[0] + 1, len(body) - 1):
        prev, title = body[i - 1], body[i]
        if title.bbox[1] < prev.bbox[3] - h:
            return None
        if (title.bbox[1] - prev.bbox[3] >= 2 * h and len(title.lines) <= 3
                and _height([title]) >= 1.2 * h and len(body[i + 1].lines) >= 2):
            return body[:i] + note + body[i:]
    return None


def _sidebar(blocks: list[Block], page: Page) -> list[Block] | None:
    """A detached display column led by its own heading above the start of the article."""
    # A narrow column alone could be the continuation of an ordinary two-column story.
    # Require a heading on the same side and conspicuously larger, top-aligned display type.
    start = min(range(len(blocks)), key=lambda i: blocks[i].bbox[1])
    heading = blocks[start]
    if start == 0 or len(heading.lines) > 2:
        return None
    x0, _, x1, y1 = heading.bbox
    # Keep a stack of short paragraphs together, even when OCR found the margin
    # between two body blocks. A spanning title is not a sidebar heading.
    end = start + 1
    while end < len(blocks):
        left, top, right, _ = blocks[end].bbox
        if (top < blocks[end - 1].bbox[3] or right - left > .30 * page.width
                or min(right, x1) - max(left, x0) < .5 * (right - left)):
            break
        end += 1
    side = blocks[start + 1:end]
    body = blocks[:start] + blocks[end:]
    if sum(len(b.lines) for b in side) < 4 or sum(len(b.lines) for b in body) < 6:
        return None
    h = _height(body)
    first = min(b.bbox[1] for b in body)
    left, right = min(b.bbox[0] for b in side), max(b.bbox[2] for b in side)
    top, bottom = side[0].bbox[1], side[-1].bbox[3]
    if (right - left > .30 * page.width or _height(side) < 1.15 * h
            or y1 + h > first or abs(top - first) > 3 * h or bottom > max(b.bbox[3] for b in body)):
        return None
    # A clear gutter must extend along the sidebar. Accept either outside margin.
    column = [b for b in body if b.bbox[3] > top and b.bbox[1] < bottom]
    if not column or max(b.bbox[2] - b.bbox[0] for b in column) < 2 * (right - left):
        return None
    if (min(b.bbox[0] for b in column) >= max(x1, right + h)
            or max(b.bbox[2] for b in column) <= min(x0, left - h)):
        return [heading, *side, *body]
    return None


def _eligible(block: Block) -> bool:
    return (block.kind == "text" and block.role == "body" and block.source == "ocr"
            and bool(block.lines) and bool(block.bbox) and block.bbox[2] > block.bbox[0]
            and not (block.label or block.note_refs or block.half or "ocr_form_entry" in block.flags)
            and all(line.bbox[3] > line.bbox[1] for line in block.lines))


def apply(doc: Document) -> None:
    """Leave tables, mixed sources, turned pages and separate plain-text views untouched."""
    if not doc._rtl or doc._plain_blocks is not None:
        return
    pages = {p.index: p for p in doc.pages}
    start = 0
    for index, group in groupby(doc.blocks, key=lambda b: b.page):
        blocks = list(group)
        end = start + len(blocks)
        page = pages.get(index)
        if (page and page.route == "ocr" and page.width > 0 and page.height > 0
                and not page.signals.get("ocr_page_turn_degrees") and len(blocks) >= 3
                and all(_eligible(b) for b in blocks)):
            for rule, flag in ((_sidebar, "ocr_sidebar_order"), (_footnote, "ocr_footnote_order")):
                ordered = rule(blocks, page)
                if ordered is not None:
                    doc.blocks[start:end] = ordered
                    page.flags.append(flag)
                    break
        start = end
