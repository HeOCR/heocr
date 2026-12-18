"""Project HeOCR page coordinates into the OCR raster without changing logical text."""

from __future__ import annotations

import math
import re
import unicodedata
from xml.etree import ElementTree as ET

from fpdf.bidi import BidiParagraph
from fpdf.enums import TextDirection


def _band(box, index, count):
    if box is None:
        raise ValueError("HeOCR returned text without a bounding box")
    x0, y0, x1, y1 = box
    step = (y1 - y0) / count
    return x0, y0 + step * index, x1, y0 + step * (index + 1)


def _split(text, box, direction):
    parts = text.splitlines()
    for i, part in enumerate(parts):
        if part.strip():
            yield " ".join(part.split()), _band(box, i, len(parts)), direction or "rtl"


def _lines(block):
    if block.cells:
        for i, row in enumerate(block.cells):
            cells = [cell for cell in row if cell.text.strip()]
            if any(cell.bbox is None for cell in cells):
                # Without cell coordinates use one band per row. Do not
                # superimpose several strings on the entire table.
                box = _band(block.bbox, i, len(block.cells))
                yield (
                    " ".join(" ".join(c.text.split()) for c in cells),
                    box,
                    block.direction or "rtl",
                )
            else:
                for cell in cells:
                    yield from _split(cell.text, cell.bbox, cell.direction)
    elif block.lines:
        for line in block.lines:
            yield from _split(line.text, line.bbox, line.direction)
    else:
        yield from _split(block.text, block.bbox, block.direction)


def _words(text, box, direction):
    # Physical lines have measured boxes. Estimate each word's share in
    # visual space while emitting tokens and characters in logical order.
    left, top, right, bottom = box
    base = TextDirection.RTL if direction == "rtl" else TextDirection.LTR
    visual = BidiParagraph(text, base_direction=base).get_reordered_characters()
    pos = {c.character_index: i for i, c in enumerate(visual)}
    words = list(re.finditer(r"\S+", text))
    anchors = []
    widths = []
    for match in words:
        spacing = [
            i
            for i in range(*match.span())
            if i in pos and unicodedata.category(text[i]) not in {"Mn", "Me", "Cf"}
        ]
        # A bracket can reorder past a neighbouring word. Anchor the whole
        # logical token on its letters/digits and allocate one contiguous box.
        core = [i for i in spacing if text[i].isalnum()] or spacing
        anchors.append(pos[core[len(core) // 2]] if core else match.start())
        widths.append(len(spacing))

    scale = (right - left) / max(1, sum(widths) + len(words) - 1)
    boxes = {}
    cursor = 0
    for i in sorted(range(len(words)), key=anchors.__getitem__):
        x0 = min(right - 1, left + round(scale * cursor))
        cursor += widths[i]
        x1 = max(x0 + 1, left + round(scale * cursor))
        boxes[i] = (x0, top, x1, bottom)
        cursor += 1
    for i, match in enumerate(words):
        yield match.group(), boxes[i]


def _resolution(dpi):
    try:
        x, y = map(round, dpi)
    except (ValueError, TypeError, OverflowError):
        return 300, 300
    return (x, y) if x > 0 and y > 0 else (300, 300)


def _extent(start, end, scale, limit):
    if not (math.isfinite(start) and math.isfinite(end) and start < end):
        raise ValueError("HeOCR returned an invalid bounding box")
    start, end = max(0, start * scale), min(limit, end * scale)
    if end <= start:
        raise ValueError("HeOCR returned an off-page bounding box")
    # A valid subpixel band can collapse on rounding, even at the far edge.
    lo = min(round(start), limit - 1)
    return lo, max(lo + 1, round(end))


def _bbox(box):
    return "bbox " + " ".join(map(str, box))


def render(doc, size, dpi):
    page = doc.pages[0]
    width, height = size
    if not all(
        v and math.isfinite(v) and v > 0
        for v in (page.width, page.height, width, height)
    ):
        raise ValueError("HeOCR expected positive page dimensions")
    dx, dy = _resolution(dpi)
    sx, sy = width / page.width, height / page.height
    root = ET.Element("html", xmlns="http://www.w3.org/1999/xhtml", lang="he")
    head = ET.SubElement(root, "head")
    ET.SubElement(head, "meta", name="ocr-system", content="HeOCR")
    body = ET.SubElement(root, "body")
    title = f"bbox 0 0 {width} {height}; scan_res {dx} {dy}"
    area = ET.SubElement(
        body, "div", {"class": "ocr_page", "id": "page_1", "title": title}
    )
    lines = []
    for block in doc.blocks:
        for text, coords, direction in _lines(block):
            x0, y0, x1, y1 = coords
            left, right = _extent(x0, x1, sx, width)
            top, bottom = _extent(y0, y1, sy, height)
            box = (left, top, right, bottom)
            direction = "ltr" if direction.lower() == "ltr" else "rtl"
            n = len(lines) + 1
            para = ET.SubElement(
                area,
                "p",
                {
                    "class": "ocr_par",
                    "dir": direction,
                    "lang": "heb",
                    "id": f"par_{n}",
                    "title": _bbox(box),
                },
            )
            line = ET.SubElement(
                para,
                "span",
                {
                    "class": "ocr_line",
                    "id": f"line_{n}",
                    "title": _bbox(box) + "; baseline 0 0",
                },
            )
            for j, (word, rect) in enumerate(_words(text, box, direction), 1):
                if len(line):
                    line[-1].tail = " "
                node = ET.SubElement(
                    line,
                    "span",
                    {"class": "ocrx_word", "id": f"word_{n}_{j}", "title": _bbox(rect)},
                )
                node.text = word
            lines.append(text)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True), "\n".join(lines)
