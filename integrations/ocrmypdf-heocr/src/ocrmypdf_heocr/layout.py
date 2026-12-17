"""Project HeOCR page coordinates into the OCR raster without changing logical text."""

from __future__ import annotations

import re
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
    scale = (right - left) / max(1, len(visual))
    for match in re.finditer(r"\S+", text):
        indices = [pos[i] for i in range(*match.span()) if i in pos]
        if indices:
            x0 = left + round(scale * min(indices))
            x1 = left + round(scale * (1 + max(indices)))
            x0 = min(x0, right - 1)
            yield match.group(), (x0, top, max(x0 + 1, x1), bottom)


def _bbox(box):
    return "bbox " + " ".join(map(str, box))


def render(doc, size, dpi):
    page = doc.pages[0]
    width, height = size
    sx, sy = width / page.width, height / page.height
    root = ET.Element("html", xmlns="http://www.w3.org/1999/xhtml", lang="he")
    head = ET.SubElement(root, "head")
    ET.SubElement(head, "meta", name="ocr-system", content="HeOCR")
    body = ET.SubElement(root, "body")
    title = f"bbox 0 0 {width} {height}; scan_res {round(dpi[0])} {round(dpi[1])}"
    area = ET.SubElement(
        body, "div", {"class": "ocr_page", "id": "page_1", "title": title}
    )
    lines = []
    for block in doc.blocks:
        for text, coords, direction in _lines(block):
            x0, y0, x1, y1 = coords
            box = (
                max(0, round(x0 * sx)),
                max(0, round(y0 * sy)),
                min(width, round(x1 * sx)),
                min(height, round(y1 * sy)),
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError("HeOCR returned an empty or off-page bounding box")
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
                node = ET.SubElement(
                    line,
                    "span",
                    {"class": "ocrx_word", "id": f"word_{n}_{j}", "title": _bbox(rect)},
                )
                node.text = word
            lines.append(text)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True), "\n".join(lines)
