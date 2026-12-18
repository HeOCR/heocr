"""Retry a very small, horizontally stretched Hebrew heading on two smoothed crops."""

from collections import Counter
import re

from heocr import repairs


def _bands(gray, source):
    """Find word-sized gaps in the ink independently of the weak page boxes."""
    x, y, right, bottom = map(round, source.bbox)
    if not (0 <= x < right <= gray.width and 0 <= y < bottom <= .2 * gray.height
            and bottom - y <= 64 and right - x <= 1024):
        return None
    crop = gray.crop((x, y, right, bottom))
    dark, paper = crop.getextrema()
    if paper < 200 or paper - dark < 120:
        return None
    mask = crop.point(lambda v: 255 if v < dark + (paper - dark) * 2 / 3 else 0)
    box = mask.getbbox()
    if not box:
        return None
    mask = mask.crop(box)
    h = mask.height
    if not (12 <= h <= 28 and h <= .7 * crop.height and mask.width >= 10 * h):
        return None
    runs = [m.span() for m in re.finditer(b"\x01+", bytes(mask.getprojection()[0]))]
    groups = []
    for a, b in runs:
        if groups and a - groups[-1][1] < .4 * h:
            groups[-1] = (groups[-1][0], b)
        else:
            groups.append((a, b))
    if not 2 <= len(groups) <= len(source.words) - 2 or any(b - a < 2 * h for a, b in groups):
        return None
    # Never reinterpret a standalone number. A short numeric guess must
    # be internal to a much wider ink group, with ink on both sides.
    for word in source.words:
        if word.text.isdecimal():
            a, b = word.bbox[0] - x - box[0], word.bbox[2] - x - box[0]
            if word.confidence >= 50 or not any(left + .2 * h <= a < b <= end - .2 * h for left, end in groups):
                return None
    return crop.crop(box), list(reversed(groups))


def _views(crop):
    from PIL import Image, ImageFilter, ImageOps

    # Smooth the raster pattern before narrowing the unusually wide type.
    for pad, blur, width in ((.2, .075, .35), (.25, .1, .375)):
        tile = ImageOps.expand(crop, round(pad * crop.height), fill=255)
        tile = ImageOps.autocontrast(tile.filter(ImageFilter.GaussianBlur(blur * crop.height)), cutoff=2)
        tile = tile.resize((round(tile.width * width), tile.height), Image.Resampling.LANCZOS)
        yield ImageOps.expand(tile, (6, 0), fill=255)


def _candidate(gray, source):
    if not 4 <= len(source.words) <= 12 or any(
            w.inserted or w.unconfirmed or not 0 <= w.confidence < 60
            or not re.fullmatch(r"[א-ת]{1,8},?|[0-9]{1,2}", w.text) for w in source.words):
        return None
    first = source.words[0].text
    if (not re.fullmatch("[א-ת]{3,},?", first) or sum(w.text.isdecimal() for w in source.words) > 1
            or any(a.bbox[0] < b.bbox[2] for a, b in zip(source.words, source.words[1:]))):
        return None
    if any("," in w.text for w in source.words[1:]):
        return None
    return _bands(gray, source)


def _retry(reader, crop, groups, first):
    # Keep the page reader's opening fragment, allowing a missed initial
    # letter. The independent word gaps must support the entire new line.
    a, b = reader.read_many(list(_views(crop)))
    if not a or not b or a.text != b.text or min(a.confidence or 0, b.confidence or 0) < .94:
        return None
    tokens = a.text.split()
    if (len(tokens) != len(groups) or not tokens[0].endswith(first) or len(tokens[0]) > len(first) + 1
            or a.text.count(",") != first.count(",") or a.text != " ".join(tokens)):
        return None
    for token, (left, end) in zip(tokens, groups, strict=True):
        if not re.fullmatch("[א-ת]{2,},?", token) or not .7 <= (end - left) / (len(token) * crop.height) <= 2:
            return None
    return a.text


def review(gray, blocks, sources, reader):
    """At most one retry batch, confined to the opening two blocks."""
    for block in blocks[:2]:
        if (block.kind != "text" or (block.ocr or {}).get("engine") != "tesseract"
                or "crnn_low_confidence" not in block.flags or len(block.lines or ()) != 1
                or block.checks or block.repairs):
            continue
        line, = block.lines
        source = sources.get(id(line))
        if (not source or source.number_readings or source.numbers_replaced or line.direction != "rtl"
                or line._inserted or line._scan_verified or line.number_boxes or line.words
                or block.text != line.text or line.text != " ".join(w.text for w in source.words)):
            continue
        candidate = _candidate(gray, source)
        if not candidate:
            continue
        crop, groups = candidate
        value = _retry(reader, crop, groups, source.words[0].text)
        if not value:
            return None
        old = line.text
        line.text = block.text = value
        line._scan_digits = ()
        line._words = ()
        block.repairs.extend(repairs.record(repairs.OCR_SMALL_HEADING, Counter({(old, value): 1})))
        return len(value.replace(" ", "")) - len(old.replace(" ", ""))
    return None
