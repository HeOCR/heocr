"""Warn about an apparent extra digit where the last glyph looks like a dollar sign."""

from collections import Counter
import re

from heocr.contract import Unread, time_up
from heocr.ocr.tesseract import OcrUnavailable

FLAG = "ocr_currency_sign_unsure"
# A properly grouped amount, followed by one digit that can resemble a dollar sign.
_EXTRA = re.compile(r"([1-9][0-9]{0,2}(?:,[0-9]{3})+)[58][,.]?")


def _dollar(mark):
    """A central stroke protrudes at both ends of an S-shaped body."""
    height, width = mark.shape
    if height < 16 or not .35 * height <= width <= .85 * height:
        return False
    third = width // 3
    for end in (mark[0], mark[-1]):
        if not end[third:-third].any() or end[:width // 4].any() or end[-(width // 4):].any():
            return False
    upper, lower = mark[height // 5:2 * height // 5], mark[3 * height // 5:4 * height // 5]
    return (upper[:, :third].mean() > .15 and upper[:, -third:].mean() < .15
            and lower[:, :third].mean() < .15 and lower[:, -third:].mean() > .15)


def _crops(gray, box, amount):
    """Isolate the number before the last glyph, requiring separated digits and low commas."""
    import numpy as np
    from PIL import ImageOps

    x, y, right, bottom = map(round, box)
    if not (0 <= x < right <= gray.width and 0 <= y < bottom <= gray.height
            and 16 <= bottom - y <= 220 and right - x <= 20 * (bottom - y)):
        return None
    crop = gray.crop((x, y, right, bottom))
    dark, paper = crop.getextrema()
    if paper - dark < 100:
        return None
    ink = np.asarray(crop) < (dark + paper) / 2
    spans = [m.span() for m in re.finditer(b"\x01+", bytes(ink.any(axis=0)))]
    # In RTL prose a comma after the token can be on its physical left.
    if len(spans) == len(amount) + 2 and not ink[:crop.height // 2, :spans[0][1]].any():
        spans.pop(0)
    if len(spans) != len(amount) + 1:
        return None
    for char, (a, b) in zip(amount, spans[:-1]):
        above = ink[:crop.height // 2, a:b].any()
        if above != (char != ","):
            return None
    a, b = spans[-1]
    tail = ink[:, a:b]
    rows = np.flatnonzero(tail.any(axis=1))
    if not _dollar(tail[rows[0]:rows[-1] + 1]):
        return None

    def padded(left, right):
        return ImageOps.expand(crop.crop((left, 0, right, crop.height)), border=8, fill=255)

    return padded(spans[0][0], a), padded(a, b)


def _read(numbers, crop, scale, psm):
    result = numbers.recognize(crop, dpi=round(scale * 72), psm=psm)
    if len(result.lines) == 1:
        return result.lines[0].text.strip()


def check(doc, blocks, sources, gray, scale, numbers):
    """Only flag a located word. Never substitute the shorter reading."""
    for block in blocks:
        if block.kind != "text" or "," not in block.text or not block.lines:
            continue
        for line in block.lines:
            row = sources.get(id(line))
            if not row:
                continue
            tokens = Counter(m[1] for token in line.text.split() if (m := _EXTRA.fullmatch(token)))
            if not tokens:
                continue
            # The line reader can change the final digit. Match the prefix
            # only when it identifies one word in both readings.
            raw = Counter(m[1] for w in row.words if (m := _EXTRA.fullmatch(w.text)))
            for word in row.words:
                match = _EXTRA.fullmatch(word.text)
                if not match or tokens[match[1]] != 1 or raw[match[1]] != 1 or word.inserted:
                    continue
                crops = _crops(gray, word.bbox, match[1])
                if crops is None or time_up(doc):
                    continue
                try:
                    amount, glyph = crops
                    if _read(numbers, amount, scale, 7) != match[1]:
                        continue
                    if time_up(doc) or _read(numbers, glyph, scale, 8) != "$":
                        continue
                except OcrUnavailable:
                    continue
                if FLAG not in block.flags:
                    block.flags.append(FLAG)
                doc.unread.append(Unread(scope="part_line", reason=FLAG, page=block.page,
                                         bbox=[v / scale for v in word.bbox],
                                         detail="Check this amount against the scan. Its last digit may be a dollar sign."))
