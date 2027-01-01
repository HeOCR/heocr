"""Read a missing symbol from the shape actually printed, never its font slot."""

from contextlib import closing

from heocr import repairs

MAX_CHECKS = 32  # cap the extra renders even on a page of broken type
SCALE = 6  # enough samples across a small bullet
PAD = 2  # points of surrounding paper


def restore(page, frame, atoms, indices):
    """Work only on the native route, after the page's OCR decision."""
    from pypdfium2 import PdfiumError

    checked = resolved = 0
    with closing(page.get_textpage()) as layer:
        for atom in atoms:
            if atom.text != "\ufffd" or atom.index not in indices:
                continue
            if checked >= MAX_CHECKS:
                break
            checked += 1
            try:
                box = layer.get_charbox(atom.index)
            except PdfiumError:
                continue
            symbol = printed_symbol(page, frame, box)
            if symbol:
                atom.text = symbol
                atom.repaired = repairs.PDF_SYMBOL_SHAPE.rule_id
                resolved += 1
    return resolved


def printed_symbol(page, frame, box):
    """Require an isolated dark mark in the missing glyph's tight box."""
    from pypdfium2 import PdfiumError

    x, y, u, v = frame.box(*box)
    w, h = u - x, v - y
    if not (2 <= min(w, h) and max(w, h) <= 20 and abs(w - h) <= 0.1 * max(w, h)):
        return None
    crop = (x - PAD, frame.height - v - PAD, frame.width - u - PAD, y - PAD)
    if min(crop) < 0:
        return None
    try:
        rotation = (frame.rotation - frame.page_rotate) % 360
        with closing(page.render(scale=SCALE, rotation=rotation, crop=crop)) as bitmap:
            gray = bitmap.to_pil().convert("L")
    except (PdfiumError, ValueError, OverflowError, MemoryError):
        return None
    ink = gray.point(lambda a: 255 if a < 128 else 0)
    bounds = ink.getbbox()
    if not bounds or gray.getextrema()[0] > 80:
        return None
    left, top, right, bottom = bounds
    # All four edges must belong to this glyph. Reject neighbours and rules.
    edges = (left, top, ink.width - right, ink.height - bottom)
    if any(abs(edge - SCALE * PAD) > 3 for edge in edges):
        return None
    return _shape(ink.crop(bounds))


def _shape(mask):
    w, h = mask.size
    if min(w, h) < 10 or abs(w - h) > 2:
        return None
    if mask.getextrema() == (255, 255):
        return "▪"
    # Every scan line of a solid diamond is a single centred run whose
    # ends follow the two diagonals. Allow a pixel of raster rounding.
    pixels = mask.load()
    for y in range(h):
        inset = w * abs(2 * y + 1 - h) / (2 * h)
        row = [x for x in range(w) if pixels[x, y]]
        if (not row or len(row) != row[-1] - row[0] + 1
                or abs(row[0] - inset) > 1.5 or abs(w - 1 - row[-1] - inset) > 1.5):
            return None
    return "◆"
