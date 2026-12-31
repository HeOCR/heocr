"""Page furniture: running headers, footers and page numbers get the header/footer roles (D3a).

Furniture is a role, not a deletion. The text stays in the record, in blocks whose role is
``header`` or ``footer``, and only leaves the body flow, as Word's own headers and footers do
in DOCX (DOCX is not detected twice).

A text-layer line is furniture when all three hold:

- it lies wholly inside the top or bottom ``BAND`` of its page;
- the same text pattern repeats in the same band, at about the same horizontal place.
  Digits count as one class, so page numbers and "עמוד 3 מתוך 12" group together;
- it repeats on at least ``MIN_PAGES`` pages, or on a majority (at least 2) of the
  document's pages. A body line that happens to repeat, such as a form heading, is then
  not taken for furniture unless it keeps to the margin band;
- a long line (more than ``LONG_WORDS`` words) varies in at most one of its numbers across
  those pages: a running header changes only its page number. A body sentence of the same
  form on short pages ("הסכום הכולל לא יעלה על 527,000 ₪, עד ליום ...") changes its amount
  and its date, and stays in the body.

Once furniture leaves the body, a page whose side-by-side "columns" were only a header next
to a page number no longer carries ``reading_order_unresolved_columns`` (or, since D3c, the
``reading_order_row_major_unverified`` that such a row gets).
"""

from __future__ import annotations

import re
from collections import defaultdict
from difflib import SequenceMatcher
from statistics import median

from heocr.contract import Block, Document

BAND = 0.1
MIN_PAGES = 3
X_BIN_PT = 36.0
LONG_WORDS = 8

_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"\s+")
_OFFICIAL_NAME = r"(?:קובץ\s+התקנות|ספר\s+החוקים|ילקוט\s+הפרסומים)"
_OFFICIAL_TITLE = re.compile(_OFFICIAL_NAME)
_OFFICIAL_IMPRINT = re.compile(_OFFICIAL_NAME + r"\s+[0-9]")
_FOLIO = re.compile(r"[0-9]{1,6}")
_BARE_FOLIO = re.compile(r"[-\u2013\u2014(\[]? ?# ?[-\u2013\u2014)\]]?")  # "3", "- 3 -", "[3]": a page number alone (digits as #)
SINGLE_PAGE_BODY_LINES = 5  # lines of a one-page document between its margin bands, for its lone page number to be furniture


def _pattern(text: str) -> str:
    return _SPACES.sub(" ", _DIGITS.sub("#", text)).strip()


def _band(bbox, height: float) -> str | None:
    if bbox[3] <= BAND * height:
        return "header"
    if bbox[1] >= (1 - BAND) * height:
        return "footer"
    return None


def _numbers_fit(pattern: str, numbers: list[list[str]]) -> bool:
    """Whether a repeated line's numbers vary as furniture's do: in a long line, at most one of
    them changes across its repeats (a page number)."""
    if len(pattern.split()) <= LONG_WORDS:
        return True
    varying = sum(1 for values in zip(*numbers) if len(set(values)) > 1)
    return varying <= 1


def _visible_folios(doc, keyed, accepted):
    """A covered folio can leave just two visible repeats on one side.

    Require the same printed sequence as an established footer on the other
    side, and a cover at the expected position. Never read the hidden number.
    """
    covers = {p.index: [box["bbox"] for box in p.signals.get("text_under_box", ()) if box["omitted"]]
              for p in doc.pages if "text_under_box" in p.flags}
    if not covers:
        return set()
    groups = defaultdict(list)
    for b, i, key in keyed:
        if key[:2] != ("footer", "#"):
            continue
        block = doc.blocks[b]
        line = block.lines[i]
        if _FOLIO.fullmatch(line.text.strip()):
            groups[key].append((block.page, int(line.text.strip()) - block.page, line.bbox))
    established = set()
    for key, rows in groups.items():
        if key in accepted and len(rows) >= MIN_PAGES and len({offset for _, offset, _ in rows}) == 1:
            established.update((offset, page % 2) for page, offset, _ in rows)
    keep = set()
    for key, rows in groups.items():
        if key in accepted or len(rows) != 2:
            continue
        (p, offset, first), (q, other, second) = rows
        if q != p + 2 or offset != other or (offset, 1 - p % 2) not in established:
            continue
        if any(all(a <= x and b <= y and u <= c and v <= d for x, y, u, v in (first, second))
               for page in (p - 2, q + 2) for a, b, c, d in covers.get(page, ())):
            keep.add(key)
    return keep


def mark_furniture(doc: Document) -> int:
    """Give repeated margin lines the header/footer roles. Returns the number of lines moved."""
    heights = {page.index: page.height for page in doc.pages}
    total = len(doc.pages)
    seen: dict[tuple, set[int]] = defaultdict(set)
    numbers: dict[tuple, list[list[str]]] = defaultdict(list)  # each repeat's numbers, in order
    keyed: list[tuple[int, int, tuple]] = []  # (block index, line index, key)
    for b, block in enumerate(doc.blocks):
        if block.source != "text_layer" or block.role != "body" or block.page is None or not block.lines:
            continue
        for i, line in enumerate(block.lines):
            band = _band(line.bbox, heights.get(block.page, 0.0))
            if band is None or not line.text.strip():
                continue
            key = (band, _pattern(line.text), round((line.bbox[0] + line.bbox[2]) / 2 / X_BIN_PT))
            seen[key].add(block.page)
            numbers[key].append(_DIGITS.findall(line.text))
            keyed.append((b, i, key))
    accepted = {
        key for key, pages in seen.items()
        if (len(pages) >= MIN_PAGES or (len(pages) >= 2 and len(pages) > total / 2)) and _numbers_fit(key[1], numbers[key])
    }
    if accepted:
        accepted.update(_visible_folios(doc, keyed, accepted))
    if total == 1:
        # One page repeats nothing. Its page number still stands alone in a margin band, over or under the body: a
        # lone number of at most four digits there is furniture when the page has running text between the bands.
        body_lines = sum(1 for block in doc.blocks if block.source == "text_layer" and block.role == "body" and block.lines
                         for line in block.lines if _band(line.bbox, heights.get(block.page, 0.0)) is None)
        if body_lines >= SINGLE_PAGE_BODY_LINES:
            accepted |= {key for key in seen if _BARE_FOLIO.fullmatch(key[1]) and all(
                len(found) == 1 and len(found[0]) <= 4 for found in numbers[key])}
    if not accepted:
        return 0
    furniture: dict[int, dict[int, str]] = defaultdict(dict)
    for b, i, key in keyed:
        if key in accepted:
            furniture[b][i] = key[0]
    blocks: list[Block] = []
    moved = 0
    for b, block in enumerate(doc.blocks):
        marks = furniture.get(b)
        if not marks:
            blocks.append(block)
            continue
        body = [line for i, line in enumerate(block.lines) if i not in marks]
        parts = []
        for role in ("header", "footer"):
            lines = [line for i, line in enumerate(block.lines) if marks.get(i) == role]
            if lines:
                moved += len(lines)
                parts.append(_sub_block(block, lines, role))
        if body:
            parts.append(_sub_block(block, body, "body"))
        # The block's repair log and number checks are kept whole, on its body part, or on its
        # only part: lines do not carry their own, and a log split by guess would be wrong.
        keeper = parts[-1] if body else parts[0]
        keeper.repairs = list(block.repairs)
        keeper.checks = block.checks
        blocks.extend(parts)
    doc.blocks[:] = _ordered(blocks)
    _clear_furniture_columns(doc)
    return moved


def _sub_block(block: Block, lines, role: str) -> Block:
    bbox = [min(l.bbox[0] for l in lines), min(l.bbox[1] for l in lines), max(l.bbox[2] for l in lines), max(l.bbox[3] for l in lines)]
    flags = list(block.flags) + (["page_furniture"] if role != "body" else [])
    return Block(
        kind=block.kind,
        text="\n".join(l.text for l in lines),
        role=role,
        source=block.source,
        tool=block.tool,
        page=block.page,
        bbox=bbox,
        direction=block.direction,
        lines=list(lines),
        flags=flags,
        half=block.half,
    )


def _ocr_header_row(anchor: Block, blocks: list[Block], rtl: bool) -> list[Block]:
    """Take the contiguous fragments in the anchor's visual row."""
    _, top, _, bottom = anchor.bbox
    height = bottom - top
    row = sorted((b for b in blocks if min(bottom, b.bbox[3]) - max(top, b.bbox[1])
                  >= 0.5 * min(height, b.bbox[3] - b.bbox[1])), key=lambda b: b.bbox[0])
    left = right = next(i for i, b in enumerate(row) if b is anchor)
    while left > 0 and row[left].bbox[0] - row[left - 1].bbox[2] <= height:
        left -= 1
    while right + 1 < len(row) and row[right + 1].bbox[0] - row[right].bbox[2] <= height:
        right += 1
    return row[left:right + 1][::(-1 if rtl else 1)]


def _ocr_header_text(text: str) -> str:
    if any(ch.isdigit() for ch in text) or len(text.split()) < 2:
        return ""
    normalized = "".join(ch for ch in text.casefold() if ch.isalpha())
    return normalized if 7 <= len(normalized) <= 60 else ""


def mark_ocr_running_headers(doc: Document) -> None:
    """Move a recurring centered scan header and its neighboring OCR fragments out of the body.

    Require textual support on three nearby pages in the same margin position. Never split an
    OCR block: doing so would detach its confidence and second readings from their source.
    """
    pages = {p.index: p for p in doc.pages if p.route == "ocr" and p.width > 0 and p.height > 0}
    candidates: dict[int, list[Block]] = defaultdict(list)
    for block in doc.blocks:
        page = pages.get(block.page)
        if page is None or block.source != "ocr" or block.role != "body" or not block.bbox or not block.lines:
            continue
        x0, y0, x1, y1 = block.bbox
        if (0.32 * page.width <= x0 < x1 <= 0.68 * page.width and y1 <= 0.075 * page.height
                and 0 < y1 - y0 <= 0.022 * page.height):
            candidates[page.index].append(block)

    anchors: dict[int, list[tuple[list[Block], set[str], float, float]]] = {}
    for index, blocks in candidates.items():
        page = pages[index]
        anchors[index] = []
        if len(blocks) > 16:  # Too many fragments to identify a single running title confidently.
            continue
        for block in blocks:
            if any(ch.isdigit() for ch in block.text) or not any(ch.isalpha() for ch in block.text):
                continue
            row = _ocr_header_row(block, blocks, doc._rtl)
            joined = " ".join(b.text for b in row if not any(ch.isdigit() for ch in b.text))
            texts = {_ocr_header_text(block.text), _ocr_header_text(joined)} - {""}
            x0, y0, x1, y1 = block.bbox
            if texts:
                anchors[index].append((row, texts, (x0 + x1) / (2 * page.width), (y0 + y1) / (2 * page.height)))

    headers = []
    for index, items in anchors.items():
        supported = []
        for row, texts, x, y in items:
            repeats = sum(
                any(abs(x - xx) <= 0.10 and abs(y - yy) <= 0.025
                    and any(SequenceMatcher(None, text, other, autojunk=False).ratio() >= 0.75
                            for text in texts for other in other_texts)
                    for _, other_texts, xx, yy in anchors.get(i, ()))
                for i in range(index - 4, index + 5) if i != index
            )
            if repeats >= 2:
                supported.append((repeats, max(map(len, texts)), row))
        if not supported:
            continue
        row = max(supported, key=lambda item: item[:2])[2]
        for block in row:
            block.role = "header"
            block.flags.append("page_furniture")
        headers.extend(row)

    if headers:
        selected = {id(b) for b in headers}
        doc.blocks[:] = _ordered([*headers, *(b for b in doc.blocks if id(b) not in selected)])


def order_isolated_ocr_footer(blocks: list[Block], first: int, width: float, height: float) -> bool:
    """Finish all body columns before a small, vertically detached bottom band."""
    page = blocks[first:]
    if len(page) < 3 or any(b.kind != "text" or b.role != "body" or b.source != "ocr"
                            or not b.bbox or not b.lines or "ocr_form_entry" in b.flags for b in page):
        return False
    line_height = median(line.bbox[3] - line.bbox[1] for block in page for line in block.lines)
    if line_height <= 0:
        return False
    body, footer = [], []
    for block in page:
        x0, y0, x1, y1 = block.bbox
        if (y0 >= 0.84 * height and x1 - x0 < 0.65 * width and y1 - y0 < 4 * line_height
                and len(block.lines) <= 3):
            footer.append(block)
        else:
            body.append(block)
    if not body or not 1 <= len(footer) <= 3:
        return False
    if min(b.bbox[1] for b in footer) - max(b.bbox[3] for b in body) < line_height:
        return False
    ordered = body + sorted(footer, key=lambda b: (b.bbox[1], -b.bbox[2]))
    if ordered == page:
        return False
    blocks[first:] = ordered
    return True


def gazette_title_bottom(lines, page_height: float) -> float | None:
    """Locate an official gazette cover by its separate masthead and title."""
    mastheads, titles = [], []
    for line in lines:
        _, top, _, bottom = line.bbox
        if not 0 <= top < bottom <= page_height / 2:
            continue
        text = line.text.strip()
        if text == "רשומות":
            mastheads.append(bottom)
        elif _OFFICIAL_TITLE.fullmatch(text):
            titles.append((top, bottom))
    if len(mastheads) == len(titles) == 1 and mastheads[0] < titles[0][0]:
        return titles[0][1]
    return None


def order_official_folio(blocks: list[Block], first: int, width: float, height: float) -> bool:
    """Keep a detached page number after the gazette imprint on a scanned page."""
    page = blocks[first:]
    footer = [block for block in page if block.kind == "text" and block.role == "body"
              and block.source == "ocr" and block.bbox and block.bbox[1] >= .88 * height
              and "ocr_form_entry" not in block.flags]
    folios = []
    for folio in footer:
        x0, y0, x1, y1 = folio.bbox
        line_height = y1 - y0
        if (len(folio.lines or ()) != 1 or not _FOLIO.fullmatch(folio.text.strip())
                or not 0 < x1 - x0 <= 2.5 * line_height
                or not (x0 >= .8 * width or x1 <= .2 * width)):
            continue
        for imprint in footer:
            left, top, right, bottom = imprint.bbox
            gap = max(x0 - right, left - x1)
            if (gap >= 2 * line_height and min(y1, bottom) > max(y0, top)
                    and _OFFICIAL_IMPRINT.search(imprint.text)):
                folios.append(folio)
                break
    if len(folios) != 1 or folios[0] is page[-1]:
        return False
    if any(block.kind == "table" for block in page) or _has_aligned_numeric_rows(page, .88 * height):
        return False
    folio = folios[0]
    blocks[first:] = [block for block in page if block is not folio] + [folio]
    return True


def _has_aligned_numeric_rows(blocks: list[Block], footer_top: float) -> bool:
    """Leave table-like runs intact even when OCR returned them as text blocks."""
    boxes = sorted((line.bbox for block in blocks for line in block.lines or ()
                    if line.bbox and line.bbox[3] < footer_top and len(_DIGITS.findall(line.text)) >= 3),
                   key=lambda box: box[1])
    run = 1
    for above, below in zip(boxes, boxes[1:]):
        height = min(above[3] - above[1], below[3] - below[1])
        aligned = max(abs(above[0] - below[0]), abs(above[2] - below[2])) <= height
        run = run + 1 if aligned and 0 <= below[1] - above[3] <= 2 * height else 1
        if run >= 3:
            return True
    return False


def _ordered(blocks: list[Block]) -> list[Block]:
    """Keep each page's blocks together, in reading order, headers first and footers last."""
    rank = {"header": 0, "body": 1, "textbox": 1, "footer": 2}
    order = {id(b): n for n, b in enumerate(blocks)}
    return sorted(blocks, key=lambda b: (b.page if b.page is not None else -1, rank.get(b.role, 1), order[id(b)]))


def _clear_furniture_columns(doc: Document, reason: str = "columns_were_page_furniture") -> None:
    """Drop the side-by-side flags where only furniture (or a site menu, D4g) stood side by side."""
    side_flags = ("reading_order_unresolved_columns", "reading_order_row_major_unverified")
    body_lines = defaultdict(list)
    for block in doc.blocks:
        if block.source == "text_layer" and block.role == "body" and block.page is not None:
            body_lines[block.page].extend(block.lines or [])
    for page in doc.pages:
        if not any(f in page.flags for f in side_flags):
            continue
        lines = body_lines.get(page.index, [])
        side_by_side = any(
            min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1]) > 0.5 * min(a.bbox[3] - a.bbox[1], b.bbox[3] - b.bbox[1])
            for n, a in enumerate(lines)
            for b in lines[n + 1 :]
        )
        if not side_by_side:
            page.flags = [f for f in page.flags if f not in side_flags] + [reason]
            # Only the columns are cleared: a page the reader found incomplete stays unsafe, as it set it.
            if ("reading_order_invalid_geometry" not in page.flags and page.coverage.get("status") == "read"
                    and not (page.coverage.get("image_regions_ocr") or page.coverage.get("chars_repeated_image"))):
                page.coverage["selection_safe"] = True
