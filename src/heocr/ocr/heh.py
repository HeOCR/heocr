"""Check disputed printed ה against the detached left leg in the original scan."""

from collections import Counter
import re

from heocr import repairs
from heocr.ocr.boundary_punctuation import MAX_WORD_HEIGHT, _components


_WORD = re.compile("[א-ת]{2,}")


def _detached(mask, clear_rows):
    """Require a roof joined to the right stem and a shorter, separate left stem."""
    width, height = mask.size
    pixels = ((i % width, i // width) for i, value in enumerate(mask.tobytes()) if value)
    groups = list(_components(pixels))
    if len(groups) != 2:
        return False
    roof, leg = sorted(groups, key=lambda g: min(y for _, y in g))
    xs, ys = zip(*roof)
    left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
    w, h = right - left + 1, bottom - top + 1
    if not (h >= .7 * height and .55 * h <= w <= 1.3 * h and w >= .85 * width):
        return False
    lx, ly = zip(*leg)
    if not (min(lx) <= left + .2 * w and max(lx) < left + .4 * w
            and .08 * w <= max(lx) - min(lx) + 1 <= .32 * w
            and .3 * h <= min(ly) - top <= .65 * h and abs(max(ly) - bottom) <= .15 * h):
        return False
    # A break in the middle of a ח is insufficient: the lower left of
    # the main component must be clear all the way up to the gap.
    ceiling = max(y for x, y in roof if x < left + .5 * w)
    return min(ly) - ceiling - 1 >= clear_rows


def _printed_heh(gray, word, index):
    x, y, right, bottom = map(round, word.bbox)
    height = bottom - y
    if not (12 <= height <= MAX_WORD_HEIGHT and 0 < right - x <= 2 * height * len(word.text)):
        return False
    crop = gray.crop((x, y, right, bottom))
    dark, paper = crop.getextrema()
    if paper - dark < 90:
        return False
    # Only a fully separated word gives an unambiguous RTL letter index.
    ink = crop.point(lambda v: 255 if v < (dark + paper) / 2 else 0)
    runs = list(re.finditer(b"\x01+", bytes(ink.getprojection()[0])))
    if len(runs) != len(word.text):
        return False
    start, end = runs[-1 - index].span()
    box = (start, 0, end, height)
    if end - start > 1.5 * height or not _detached(ink.crop(box), clear_rows=2):
        return False
    # A faint connecting stroke can disappear at the first threshold.
    pale = crop.crop(box).point(lambda v: 255 if v < dark + .65 * (paper - dark) else 0)
    return _detached(pale, clear_rows=1)


def _position(gray, source, text):
    words = source.words
    tokens = list(re.finditer(r"\S+", text))
    if len(tokens) != len(words):
        return None
    candidates = []
    for i, (token, word) in enumerate(zip(tokens, words)):
        value = token[0]
        if ("ח" not in value or "ה" not in word.text or len(value) != len(word.text)
                or word.confidence < 90 or word.inserted or word.unconfirmed
                or not _WORD.fullmatch(value) or not _WORD.fullmatch(word.text)):
            continue
        changes = [k for k, (a, b) in enumerate(zip(value, word.text)) if a != b]
        if len(changes) != 1 or (value[changes[0]], word.text[changes[0]]) != ("ח", "ה"):
            continue
        if any(0 <= j < len(words) and tokens[j][0] == words[j].text and _WORD.fullmatch(words[j].text)
               and not words[j].inserted and not words[j].unconfirmed for j in (i - 1, i + 1)):
            candidates.append((token.start(), word, changes[0]))
    if len(candidates) == 1:
        start, word, index = candidates[0]
        if _printed_heh(gray, word, index):
            return start + index
    return None


def review(gray, blocks, sources):
    """Only replace ח where high-confidence page OCR and the printed strokes agree on ה."""
    changed = 0
    for block in blocks:
        if (block.ocr or {}).get("engine") != "crnn":
            continue
        count = 0
        for line in block.lines or ():
            if line._inserted or "ח" not in line.text or line.direction != "rtl":
                continue
            source = sources.get(id(line))
            if not source or not source.words or (line.words and line._word_source is None):
                continue
            pos = _position(gray, source, line.text)
            if pos is None or any(b["start"] <= pos < b["end"] for b in line.number_boxes or ()):
                continue
            line.text = line.text[:pos] + "ה" + line.text[pos + 1:]
            line._align_words()
            count += 1
        if count:
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.OCR_DETACHED_HEH, Counter({("ח", "ה"): count})))
            changed += count
    return changed
