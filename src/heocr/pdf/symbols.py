"""Read a missing symbol from the shape actually printed, never its font slot."""

from collections import Counter, defaultdict
from contextlib import closing

from heocr import repairs
from heocr.contract import Unread

MAX_CHECKS = 32  # cap the extra renders even on a page of broken type
SCALE = 6  # enough samples across a small bullet
PAD = 2  # points of surrounding paper


def _confirmed(page, frame, atoms, indices):
    """Inspect the printed glyphs only after the page's route is decided."""
    from pypdfium2 import PdfiumError

    checked = 0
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
                yield atom, symbol, frame.box(*box)


def restore(page, frame, atoms, indices):
    """Restore the original atoms only when the layer is kept."""
    resolved = 0
    for atom, symbol, _ in _confirmed(page, frame, atoms, indices):
        atom.text = symbol
        atom.repaired = repairs.PDF_SYMBOL_SHAPE.rule_id
        resolved += 1
    return resolved


def _same_box(a, b):
    # Require the OCR word to cover the mark and little else in both axes.
    return all(0 < .75 * max(a[i + 2] - a[i], b[i + 2] - b[i]) <= min(a[i + 2], b[i + 2]) - max(a[i], b[i])
               for i in (0, 1))


def _slots(blocks):
    for block in blocks:
        if not block.lines or block.text != "\n".join(line.text for line in block.lines):
            continue
        for line in block.lines:
            words = line._symbol_words
            if not words or "".join(w for w, _ in words) != "".join(line.text.split()):
                continue
            offset = 0
            for word, box in words:
                while offset < len(line.text) and line.text[offset].isspace():
                    offset += 1
                if len(word) == 1:
                    yield block, line, offset, box
                offset += len(word)


def retain(doc, record, blocks, page, frame, text):
    """Match printed marks to single OCR words, never to a nearby amount or an inferred gap."""
    marks = [(symbol, box) for _, symbol, box in _confirmed(page, frame, text.atoms, text.unmapped_symbols)]
    slots = list(_slots(blocks)) if marks else []
    for block in blocks:
        for line in block.lines or ():
            line._symbol_words = ()
    if not marks:
        return
    hits = [[i for i, slot in enumerate(slots) if _same_box(box, slot[3])] for _, box in marks]
    claims = Counter(i for group in hits for i in group)
    changes = defaultdict(Counter)
    evidence = []
    for (symbol, box), group in zip(marks, hits):
        settled = len(group) == 1 and claims[group[0]] == 1
        evidence.append(dict(symbol=symbol, bbox=[round(v, 2) for v in box], matched=settled))
        if not settled:
            doc.unread.append(Unread(scope="block", page=record.index, bbox=list(box), reason="ocr_symbol_unconfirmed",
                                     detail="A printed symbol has no unique OCR position. Check the mark against the page."))
            if record.coverage.get("status") == "ocr":
                record.coverage["status"] = "partial"
            continue
        block, line, at, _ = slots[group[0]]
        old = line.text[at]
        if old != symbol:
            line.text = line.text[:at] + symbol + line.text[at + 1:]
            if line.number_boxes:
                line.number_boxes = [n for n in line.number_boxes if not n["start"] <= at < n["end"]]
            changes[id(block)][old, symbol] += 1
    for block in blocks:
        if edits := changes.get(id(block)):
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.PDF_SYMBOL_SHAPE, edits))
    record.signals["printed_symbols"] = evidence
    remaining = text.unmapped - len(marks)
    if remaining:
        record.signals["text_layer_unmapped_glyphs"] = remaining
    else:
        record.signals.pop("text_layer_unmapped_glyphs", None)
        record.flags = [f for f in record.flags if f != "text_layer_unmapped_glyphs"]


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
