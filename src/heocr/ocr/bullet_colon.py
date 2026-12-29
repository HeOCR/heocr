"""Check a Hebrew list introduction against the printed dots and word reading."""

from collections import Counter
import re

from heocr import repairs
from heocr.ocr.boundary_punctuation import MAX_WORD_HEIGHT

_BULLET = re.compile(r"[•▪●*]\s+[א-ת]")


def _two_dots(gray, word):
    x, y, right, bottom = map(round, word.bbox)
    h = bottom - y
    if not (14 <= h <= MAX_WORD_HEIGHT and right - x >= h
            and 0 <= x < right <= gray.width and 0 <= y < bottom <= gray.height):
        return False
    tile = gray.crop((x, y, x + h, bottom))
    dark, paper = tile.getextrema()
    if paper - dark < 100:
        return False
    mask = tile.point(lambda v: 255 if v < (dark + paper) / 2 else 0)
    bands = re.finditer(b"\x01+", bytes(mask.getprojection()[0]))
    mark, letter = next(bands, None), next(bands, None)
    if not letter or mark.start() > .1 * h or not .06 * h <= letter.start() - mark.end() <= .45 * h:
        return False
    part = mask.crop((mark.start(), 0, mark.end(), h))
    dots = list(re.finditer(b"\x01+", bytes(part.getprojection()[1])))
    if len(dots) != 2 or not .08 * h <= part.width <= .32 * h:
        return False
    upper, lower = dots
    if not (upper.start() <= .35 * h and lower.end() >= .7 * h and lower.start() - upper.end() >= .2 * h):
        return False
    for dot in dots:
        left, _, right, _ = part.crop((0, dot.start(), part.width, dot.end())).getbbox()
        if right - left < .75 * part.width or not .65 * part.width <= len(dot[0]) <= 1.4 * part.width:
            return False
    return True


def _list_follows(line, following, sources):
    h = line.bbox[3] - line.bbox[1]
    if h <= 0 or not following or following.direction != "rtl":
        return False
    if not (0 < following.bbox[1] - line.bbox[3] <= 2.5 * h
            and .4 * h <= line.bbox[2] - following.bbox[2] <= 5 * h):
        return False
    if _BULLET.match(following.text.lstrip()):
        return True
    # The line reader can drop the bullet. Check that same row's word
    # reading without inserting a marker or changing any list text.
    row = sources.get(id(following))
    return bool(row and _BULLET.match(row.text.lstrip()))


def review(gray, blocks, sources):
    """Require the next indented line to start with a bullet, even across blocks."""
    following = None
    changed = 0
    for block in reversed(blocks):
        if (block.kind != "text" or (block.ocr or {}).get("engine") != "crnn" or not block.lines
                or block.text != "\n".join(line.text for line in block.lines)):
            following = None
            continue
        count = 0
        for line in reversed(block.lines):
            after, following = following, line
            if (line.direction != "rtl" or line._inserted or line._scan_verified or line.words
                    or not re.search(r"(?:^|\s)[א-ת]{2,}\.$", line.text) or not _list_follows(line, after, sources)
                    or any(box["end"] == len(line.text) for box in line.number_boxes or ())):
                continue
            source = sources.get(id(line))
            if not source or not source.words:
                continue
            word = source.words[-1]
            if (word.inserted or word.unconfirmed or word.confidence < 85
                    or word.text != line.text.split()[-1][:-1] + ":" or not _two_dots(gray, word)):
                continue
            line.text = line.text[:-1] + ":"
            count += 1
        if count:
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.OCR_BULLET_COLON, Counter({(".", ":"): count})))
            changed += count
    return changed
