"""Word layout hints for empty, static choices alongside Hebrew form text."""

import re
from contextlib import closing

from heocr.contract import time_up
from heocr.pdf.pagesize import render_scale


def _static(page):
    import pypdfium2.raw as raw

    # Printing a widget without its appearance can make a checked choice look empty.
    count = raw.FPDFPage_GetAnnotCount(page)
    if not 0 <= count <= 128:
        return False
    for i in range(count):
        annotation = raw.FPDFPage_GetAnnot(page, i)
        if not annotation:
            return False
        try:
            if raw.FPDFAnnot_GetSubtype(annotation) != raw.FPDF_ANNOT_LINK:
                return False
        finally:
            raw.FPDFPage_CloseAnnot(annotation)
    return True


def _empty(image, box, scale):
    """Confirm four straight sides and a clean white interior, even for a symbol font."""
    x, y, r, b = (round(c * scale) for c in box)
    pad = round(scale)
    if min(x, y, image.width - r, image.height - b) < pad:
        return False
    tile = image.crop((x - pad, y - pad, r + pad, b + pad))
    bounds = tile.point(lambda p: 255 if p < 210 else 0).getbbox()
    if not bounds:
        return False
    ink = tile.crop(bounds)
    w, h = ink.size
    if min(w, h) < 5 * scale or not .72 <= w / h <= 1.35:
        return False
    rim = max(2, round(min(w, h) * .15))
    if ink.crop((rim, rim, w - rim, h - rim)).getextrema()[0] < 248:
        return False

    # A ring, dash or broken outline cannot stand for a square.
    def solid(rect):
        return ink.crop(rect).getextrema()[1] < 210

    return (all(any(solid((1, y, w - 1, y + 1)) for y in rows) for rows in (range(rim), range(h - rim, h)))
            and all(any(solid((x, 1, x + 1, h - 1)) for x in cols) for cols in (range(rim), range(w - rim, w))))


def _pair(box, symbol, lines):
    x, y, right, bottom = box
    mid = (y + bottom) / 2
    choices = []
    for line in lines:
        left, top, end, low = line.bbox
        height = low - top
        if not .45 * height <= bottom - y <= 1.65 * height or abs(mid - (top + low) / 2) > .45 * max(height, bottom - y):
            continue
        if symbol:
            if abs(end - right) <= 2 and line.text.startswith("• "):
                choices.append((line, "bullet"))
        elif not line.text.startswith("•"):
            if 1 <= x - end <= 2 * (bottom - y):
                choices.append((line, "right"))
            if 1 <= left - right <= 2 * (bottom - y):
                choices.append((line, "left"))
    return choices[0] if len(choices) == 1 else None


def locate(doc, page, blocks, boxes, text):
    """Use isolated rectangles or symbol glyphs, never split a grid into choices."""
    candidates = [(b, False) for b in boxes if 7 <= b[2] - b[0] <= 20 and 7 <= b[3] - b[1] <= 20]
    if text.symbol_pua:
        candidates.extend(((a.x0, a.y0, a.x1, a.y1), True) for a in text.atoms
                          if a.text in text.symbol_pua and 5 <= a.x1 - a.x0 <= 20 and 6 <= a.y1 - a.y0 <= 22)
    if not candidates or len(candidates) > 100:
        return
    words = "\n".join(b.text for b in blocks)
    if "___" not in words or not re.search(r"טופס|בקשה|תצהיר|שאלון|לסמן|סמנו", words):
        return
    lines = [line for block in blocks if block.kind == "text" and block.source == "text_layer"
             for line in block.lines or () if line.direction == "rtl" and re.search("[א-ת]", line.text)
             and not re.search("[□☐☑☒✓✔]", line.text)]
    if not lines or len(lines) > 500 or time_up(doc):
        return
    matches = []
    for box, symbol in candidates:
        mid = (box[1] + box[3]) / 2
        if any(other is not box and other[1] <= mid <= other[3] for other, _ in candidates):
            continue  # a row of boxes or several labels on one line
        pair = _pair(box, symbol, lines)
        if pair:
            matches.append((box, *pair))
    if not matches or time_up(doc) or not _static(page):
        return
    from pypdfium2 import PdfiumError

    scale = render_scale(page, 4)
    if scale < 3:
        return
    try:
        bitmap = page.render(scale=scale, grayscale=True)
    except (PdfiumError, MemoryError):
        return  # Optional layout evidence must not displace a valid text reading.
    with closing(bitmap):
        image = bitmap.to_pil()
        for box, line, side in matches:
            if sum(candidate is line for _, candidate, _ in matches) != 1:
                continue
            # A lone square next to a heading or list is not enough evidence.
            repeated = any(other is not line and other_side == side and abs(box[0] - b[0]) <= 3
                           and abs(box[2] - b[2]) <= 3 for b, other, other_side in matches)
            if not repeated and (side == "bullet" or not re.match(r"(?:אני מתחייב|הנני |ידוע לי |מאשר/ת )", line.text)):
                continue
            if _empty(image, box, scale):
                line._pdf_choice = side
