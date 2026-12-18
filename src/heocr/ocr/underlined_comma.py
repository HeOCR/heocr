"""Distinguish a comma from a full stop above a printed underline."""

from collections import Counter
import re

from heocr import repairs
from heocr.ocr.boundary_punctuation import MAX_WORD_HEIGHT, _components

_COMMA = re.compile(r"""[א-ת][א-ת״"׳']*,""")


def _profile(gray, word):
    """Measure an isolated, tall stop above a continuous horizontal rule."""
    x, y, right, bottom = map(round, word.bbox)
    h = bottom - y
    if not (16 <= h <= MAX_WORD_HEIGHT and h <= right - x and 0 <= x < right <= gray.width
            and 0 <= y and bottom + h // 2 <= gray.height):
        return None
    tile = gray.crop((x, y, x + h, bottom + h // 2))
    dark, paper = tile.getextrema()
    if paper - dark < 100:
        return None
    mask = tile.point(lambda v: 255 if v < (dark + paper) / 2 else 0)
    # Underlining joins all columns. Locate its top before splitting the
    # punctuation from the final letter, and require white space below.
    ink = mask.tobytes()
    rows = bytes(all(ink[i:i + h]) for i in range(0, len(ink), h))
    rules = list(re.finditer(b"\x01+", rows))
    if len(rules) != 1:
        return None
    top, end = rules[0].span()
    if not (.9 * h <= top <= 1.2 * h and 2 <= end - top <= .25 * h and end < mask.height):
        return None
    above = mask.crop((0, 0, h, top))
    bands = re.finditer(b"\x01+", bytes(above.getprojection()[0]))
    mark, letter = next(bands, None), next(bands, None)
    if not letter or mark.start() > .08 * h or not .06 * h <= letter.start() - mark.end() <= .35 * h:
        return None
    part = above.crop((mark.start(), 0, mark.end(), top))
    _, start, width, stop = part.getbbox()
    tall = stop - start
    if not (.5 * h <= start and top - stop <= .12 * h and .25 * h <= tall <= .5 * h
            and 3 <= width <= .3 * h and 1.5 * width <= tall <= 2.6 * width):
        return None
    # Require one continuous stroke. A pair of dots or an underline
    # fragment can otherwise have the same bounding rectangle.
    stroke = part.crop((0, start, width, stop))
    pixels = {divmod(i, width) for i, value in enumerate(stroke.tobytes()) if value}
    if not .4 <= len(pixels) / (width * tall) <= .85 or len(next(_components(pixels))) != len(pixels):
        return None
    return width, tall, y + top


def _position(gray, words, text):
    tokens = list(re.finditer(r"\S+", text))
    if len(tokens) != len(words):
        return None
    candidates, commas = [], []
    for i, (token, word) in enumerate(zip(tokens, words, strict=True)):
        if word.inserted or word.unconfirmed:
            continue
        if (0 < i < len(words) - 1 and token[0] == word.text and re.fullmatch(r"[א-ת]{2,}\.", word.text)
                and 0 <= word.confidence < 80 and words[i - 1].text == tokens[i - 1][0]
                and words[i + 1].bbox[2] < word.bbox[0] < word.bbox[2] < words[i - 1].bbox[0]):
            candidates.append((token.end() - 1, word))
        if word.confidence >= 85 and _COMMA.fullmatch(word.text) and _COMMA.fullmatch(token[0]):
            commas.append(word)
    if len(candidates) != 1 or not commas:
        return None
    pos, word = candidates[0]
    profile = _profile(gray, word)
    if not profile:
        return None
    width, tall, rule = profile
    for peer in commas:
        if peer.bbox[0] < word.bbox[2] and word.bbox[0] < peer.bbox[2]:
            continue
        other = _profile(gray, peer)
        if (other and abs(width - other[0]) <= .25 * width and abs(tall - other[1]) <= .2 * tall
                and abs(rule - other[2]) <= .5 * tall):
            return pos
    return None


def review(gray, blocks, sources):
    """Use a comma on the same underlined line as a visual control."""
    changed = 0
    for block in blocks:
        if ((block.ocr or {}).get("engine") != "crnn" or not block.lines or "," not in block.text
                or block.text != "\n".join(line.text for line in block.lines)):
            continue
        count = 0
        for line in block.lines:
            if ("." not in line.text or "," not in line.text or line.direction != "rtl"
                    or line._inserted or line._scan_verified or line.words):
                continue
            source = sources.get(id(line))
            if not source:
                continue
            pos = _position(gray, source.words, line.text)
            if pos is None or any(box["start"] <= pos < box["end"] for box in line.number_boxes or ()):
                continue
            line.text = line.text[:pos] + "," + line.text[pos + 1:]
            count += 1
        if count:
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.OCR_UNDERLINED_COMMA, Counter({(".", ","): count})))
            changed += count
    return changed
