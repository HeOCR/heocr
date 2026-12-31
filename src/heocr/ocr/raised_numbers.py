"""Check suspected note numbers against the ink in a positioned scan word."""

import re
from collections import Counter

import numpy as np

from heocr import repairs
from heocr.ocr.boundary_punctuation import MAX_WORD_HEIGHT
from heocr.raised_numbers import FIGURE, UNCERTAIN, beside_currency, boundary

_TOKEN = re.compile(r"\S+")
_PREFIX = re.compile(r"(?:[א-ת'״׳\"]+[-־–])?[.(]*")
_DASH = "-־–"


def _groups(gray, box):
    """Vertical extents of separated glyphs. A short mid-line dash ends a group."""
    x, y, right, bottom = map(round, box)
    h = bottom - y
    if not (0 <= x < right <= gray.width and 0 <= y < bottom <= gray.height
            and 12 <= h <= MAX_WORD_HEIGHT and h * .5 <= right - x <= 18 * h):
        return []
    pixels = np.asarray(gray.crop((x, y, right, bottom)))
    ink = pixels < (int(pixels.min()) + int(pixels.max())) / 2
    edges = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=0), False]))
    groups = [[]]
    for a, b in edges.reshape(-1, 2):
        rows = np.flatnonzero(ink[:, a:b].any(axis=1))
        top, end = rows[0], rows[-1] + 1
        if end - top <= .28 * h and b - a >= .23 * h and end < .85 * h:
            groups.append([])
        elif end - top >= .32 * h and b - a >= .1 * h and (end - top >= .52 * h or top < .45 * h):
            groups[-1].append((top, end, b - a))
    return groups


def _check(text, group, *, currency=False):
    symbols = [ch for ch in text if ch not in ".,"]
    if not group:
        return None
    height = max(b - a for a, b, _ in group)
    if height < 10:
        return None
    if len(group) != len(symbols):
        # The reader may have missed the mark entirely. Do not supply its value.
        top = min(t for t, _, _ in group)
        if (.4 * height <= group[0][1] - group[0][0] <= .76 * height and group[0][1] <= top + .78 * height
                or (text.endswith("%") or len(text) >= 5) and .4 * height <= group[-1][1] - group[-1][0] <= .76 * height
                and group[-1][1] <= top + .78 * height):
            return UNCERTAIN
        return None
    shapes = iter(group)
    boxes = [(0, 0) if ch in ".," else next(shapes)[:2] for ch in text]
    found = boundary(text, boxes, currency=currency)
    if not found:
        return None
    cut, sure = found
    if not sure or any(w > .95 * height for ch, (_, _, w) in zip(symbols, group) if ch != "%"):
        return UNCERTAIN
    first, last = text[:cut], text[cut:]
    if group[0][1] - group[0][0] < .8 * height:
        # A stop at the physical left closes the RTL sentence after the note.
        return last.lstrip(".,"), first + last[:len(last) - len(last.lstrip(".,"))], True
    return first, last, False


def _review_word(gray, word, token, *, currency=False):
    if len(token) > 32:
        return None
    parts = list(FIGURE.finditer(token))
    if not 1 <= len(parts) <= 2 or not _PREFIX.fullmatch(token[:parts[0].start()]):
        return None
    if token[parts[-1].end():].strip(".,:;)"):
        return None
    if len(parts) == 2 and token[parts[0].end():parts[1].start()] not in _DASH:
        return None
    groups = _groups(gray, word.bbox)
    if len(groups) < len(parts):
        return None
    if len(parts) == 2 and all("%" in m.group() for m in parts):
        # RTL percentage ranges are often transcribed in reverse visual order.
        if len(groups[0]) != len(parts[0].group()) and len(groups[0]) == len(parts[1].group()):
            parts.reverse()
    for match, group in zip(parts, groups):
        fixed = _check(match.group(), group, currency=currency and len(parts) == 1)
        if fixed == UNCERTAIN:
            # A bracket or one low digit can make its neighbours look raised.
            # When even a two-digit note leaves two body glyphs, require both
            # to support the lift. Ignore a pixel or two of baseline noise.
            bottoms = sorted(end for _, end, _ in group)
            baseline = bottoms[-2] if len(group) >= 4 else bottoms[-1]
            lift = baseline - min(group[0][1], group[-1][1])
            if lift < max(3, .14 * max(end - top for top, end, _ in group)):
                return None
            return fixed
        if fixed:
            body, note, left = fixed
            # Keep the whole range and the Hebrew prefix attached to the figure.
            figure = token[:match.start()] + body + token[match.end():]
            if left:
                stem = figure.rstrip(".,:;")
                return stem + " " + note + figure[len(stem):]
            return note + " " + figure
    return None


def _located(tokens, words):
    if len(words) == len(tokens):
        return list(zip(tokens, words))
    # A bullet or a split Hebrew word can change the word count. In that
    # case only a unique matching number can identify the crop.
    by_digits = {}
    for word in words:
        digits = re.sub(r"\D", "", word.text)
        by_digits[digits] = word if digits not in by_digits else None
    counts = Counter(re.sub(r"\D", "", m.group()) for m in tokens)
    pairs = []
    for token in tokens:
        digits = re.sub(r"\D", "", token.group())
        if len(digits) >= 2 and counts[digits] == 1 and (word := by_digits.get(digits)):
            pairs.append((token, word))
    return pairs


def review(gray, blocks, sources):
    """Only change words we can locate. Preserve all digits and both readers' evidence."""
    changed = 0
    for block in blocks:
        if (block.kind != "text" or (block.ocr or {}).get("engine") != "crnn" or not block.lines
                or block.text != "\n".join(line.text for line in block.lines)):
            continue
        edits = Counter()
        for line in block.lines:
            if (line.direction != "rtl" or line._inserted or line._scan_verified
                    or not re.search(r"[0-9].*[0-9]", line.text) or not re.search("[א-ת]", line.text)):
                continue
            row = sources.get(id(line))
            tokens = list(_TOKEN.finditer(line.text))
            if not row:
                continue
            for match, word in reversed(_located(tokens, row.words)):
                token = match.group()
                if word.inserted or not re.search(r"[0-9].*[0-9]", token):
                    continue
                fixed = _review_word(gray, word, token, currency=beside_currency(line.text, *match.span()))
                if not fixed:
                    continue
                if fixed == UNCERTAIN or line.words or line.number_boxes:
                    if UNCERTAIN not in line.flags:
                        line.flags.append(UNCERTAIN)
                    if UNCERTAIN not in block.flags:
                        block.flags.append(UNCERTAIN)
                    continue
                line.text = line.text[:match.start()] + fixed + line.text[match.end():]
                line._align_words()
                edits[token, fixed] += 1
                changed += 1
        if edits:
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.OCR_RAISED_NUMBER, edits))
    return changed
