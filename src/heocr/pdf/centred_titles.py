"""Underlined titles and isolated display headings above native Hebrew prose.

Word can print the underline as a thin filled rectangle. Keep the evidence from
the table reader's existing rulings, then let lists, frames and margin roles
claim their lines before deciding. An underline inside a sentence, a divider
across a column or a row of links doesn't establish a title.
"""

from bisect import bisect_left
from collections import Counter, defaultdict
import re
from statistics import median

from heocr.contract import Block, Document, Line
from heocr.pdf.document_roles import _split_safe
from heocr.pdf.list_items import _wide_marker
from heocr.pdf.tables import Rule
from heocr.pdf.tagged_headings import _CAPTION, _DATE, _FORMULA, _SIGNED, _split

_LINK = re.compile(r"@|https?:|www\.|\w+\.[a-z]{2,}\b", re.I)
_FIELD = re.compile(r"^(?:טופס|שם|תאריך|כתובת|טלפון|שעה|חתימה)\b|\d\s*:\s*\d")
_CENTRE = .035  # maximum displacement of the midpoint, as a fraction of page width
_TOL = .22  # the rule must reach both ends and follow the bottom, in line heights


def remember(blocks: list[Block], rules: list[Rule], width: float, height: float) -> None:
    """Mark only native lines whose entire width is underlined."""
    rules = sorted(rules, key=lambda r: r.pos)
    positions = [r.pos for r in rules]
    for block in blocks:
        if block.source != "text_layer" or block.kind != "text":
            continue
        for line in block.lines or ():
            x, y, right, bottom = line.bbox
            if not (.075 * height < y < .65 * height and .06 * width < right - x < .84 * width
                    and abs((x + right - width) / 2) <= _CENTRE * width):
                continue
            if not re.search("[א-ת]", line.text):
                continue
            tolerance = _TOL * (bottom - y)
            start = bisect_left(positions, bottom - tolerance)
            for i in range(start, len(rules)):
                rule = rules[i]
                if rule.pos > bottom + tolerance:
                    break
                if abs(rule.start - x) <= tolerance and abs(rule.end - right) <= tolerance:
                    line._pdf_title_rule = True
                    break


def _title(lines: list[Line], others: list[Line], width: float) -> bool:
    text = " ".join(line.text.strip() for line in lines)
    letters = len(re.findall("[א-ת]", text))
    if (not 8 <= letters <= 90 or letters <= 2 * sum(c.isdigit() for c in text)
            or len(text) > 120 or len(text.split()) < 2 or _FIELD.search(text)
            or text.endswith((".", ":", ";", ",")) or "_" in text or _LINK.search(text)
            or _wide_marker(text) or _CAPTION.match(text) or _DATE.fullmatch(text)
            or _SIGNED.match(text) or _FORMULA.fullmatch(text)):
        return False
    top, bottom = lines[0].bbox[1], lines[-1].bbox[3]
    h = lines[0].bbox[3] - top
    if lines[0].bbox[2] - lines[0].bbox[0] < .1 * width:
        return False
    if len(lines) == 2 and not -.25 * h < lines[1].bbox[1] - lines[0].bbox[3] < .55 * h:
        return False
    # No neighbour on the same baseline. A line of prose must follow close by.
    follows = False
    for other in others:
        x, y, right, end = other.bbox
        if y < bottom - .3 * h and end > top + .3 * h:
            return False
        # A close centred line above could be the beginning of this very title.
        if -.3 * h <= top - end < h and abs((x + right - width) / 2) <= _CENTRE * width:
            return False
        if bottom <= y < bottom + 6 * h and right - x >= .35 * width and len(other.text.split()) >= 4:
            follows = True
    return follows


def _sections(rows: list[tuple[Block, Line]], width: float, height: float, counts: Counter):
    """A distinct, larger line separated from what precedes it and aligned with prose below."""
    body = [line.bbox[3] - line.bbox[1] for block, line in rows
            if block.kind == "text" and block.role == "body" and len(line.text.split()) >= 6
            and line.bbox[2] - line.bbox[0] >= .35 * width and line.bbox[3] > line.bbox[1]]
    if len(body) < 4:
        return
    ordinary = median(body)
    ordered = sorted(rows, key=lambda pair: pair[1].bbox[1])
    previous = 0.
    for (block, line), (below, following) in zip(ordered, ordered[1:]):
        x, top, right, bottom = line.bbox
        h = bottom - top
        gap = top - previous
        previous = max(previous, bottom)
        if (h < 1.3 * ordinary or gap <= .5 * h or not .05 * height < top < .85 * height
                or not .09 * width < right - x < .84 * width or len(block.lines) != 1
                or line._pdf_title_rule or not _split_safe(block)):
            continue
        left, y, end, _ = following.bbox
        if (below.kind != "text" or below.role != "body" or not -.3 * h <= y - bottom < 4 * h
                or end - left < .35 * width or len(following.text.split()) < 5
                or min(abs(end - right), abs((x + right - width) / 2)) > .04 * width):
            continue
        text = line.text.strip()
        if (counts[text] != 1 or len(re.findall("[א-ת]", text)) < 7 or len(text.split()) > 13
                or len(text) > 120 or text[0].isdigit() or text.endswith((".", ",", ":", ";", "?", "!"))
                or "_" in text or _wide_marker(text) or _FIELD.search(text) or _LINK.search(text)
                or _CAPTION.match(text) or _DATE.fullmatch(text) or _SIGNED.match(text) or _FORMULA.fullmatch(text)):
            continue
        yield block, line


def mark(doc: Document) -> bool:
    """Allow one underlined title per page and standalone sections, keeping plain text intact."""
    pages = {p.index: p for p in doc.pages}
    rows: dict[int, list[tuple[Block, Line]]] = defaultdict(list)
    for block in doc.blocks:
        if block.page in pages and block.source == "text_layer":
            rows[block.page].extend((block, line) for line in block.lines or ())
    titles: list[tuple[Block, list[Line], str]] = []
    for index, page_lines in rows.items():
        candidates = [(b, line) for b, line in page_lines if line._pdf_title_rule]
        if not 1 <= len(candidates) <= 2:
            continue
        block = candidates[0][0]
        if not _split_safe(block) or any(b is not block for b, _ in candidates):
            continue
        lines = [line for _, line in candidates]
        if len(lines) == 2 and not any(a is lines[0] and b is lines[1] for a, b in zip(block.lines, block.lines[1:])):
            continue
        others = [line for _, line in page_lines if not line._pdf_title_rule]
        if _title(lines, others, pages[index].width):
            titles.append((block, lines, " ".join(line.text for line in lines)))
    counts = Counter(text for _, _, text in titles)
    pieces = {}
    for block, lines, text in titles:
        if counts[text] == 1:
            marks = {id(line): (0, 1) for line in lines}
            pieces[id(block)] = _split(block, marks, {0}, flag="pdf_centred_title")
    occurrences = Counter(line.text.strip() for lines in rows.values() for _, line in lines)
    for index, page_lines in rows.items():
        page = pages[index]
        for block, line in _sections(page_lines, page.width, page.height, occurrences):
            pieces[id(block)] = _split(block, {id(line): (0, 2)}, {0}, flag="pdf_display_section")
    if not pieces:
        return False
    if doc._plain_blocks is None:
        doc._plain_blocks = tuple(doc.blocks)
    doc.blocks[:] = [piece for b in doc.blocks for piece in pieces.get(id(b), [b])]
    return True
