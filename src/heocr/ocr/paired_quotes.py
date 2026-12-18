"""Check a missing closing quote against both ends of a parenthesized Hebrew phrase."""

from collections import Counter
import re

from PIL import ImageOps

from heocr import repairs
from heocr.ocr.boundary_punctuation import MAX_WORD_HEIGHT


_PHRASE = re.compile(r'(?<!\S)\((?P<quote>["״])[א-ת]{2,}(?: [א-ת]{2,}){0,5}(?P<close>\))(?P<stop>[.,]?)(?!\S)')


def _edge(gray, word, *, opening, stop):
    """Measure the two raised strokes just inside a tall parenthesis, from the outside in."""
    x, y, right, bottom = map(round, word.bbox)
    h = bottom - y
    if not (12 <= h <= MAX_WORD_HEIGHT and right - x >= 2 * h):
        return None
    # The opening parenthesis is at the right in a Hebrew run. Inspect
    # at most two word heights from that end, even for an oversized box.
    crop = gray.crop((right - 2 * h, y, right, bottom) if opening else (x, y, x + 2 * h, bottom))
    if opening:
        crop = ImageOps.mirror(crop)
    dark, paper = crop.getextrema()
    if paper - dark < 90:
        return None
    ink = crop.point(lambda v: 255 if v < (dark + paper) / 2 else 0)
    columns, _ = ink.getprojection()
    parts = []
    for run in re.finditer(b"\x01+", bytes(columns)):
        a, b = run.span()
        _, top, _, end = ink.crop((a, 0, b, h)).getbbox()
        parts.append((a, top, b, end))
        if len(parts) == 4 + int(stop):
            break
    if stop:
        if not parts or parts[0][1] < .6 * h or parts[0][2] > .35 * h:
            return None
        parts.pop(0)
    if len(parts) < 4:
        return None
    bracket, first, second, letter = parts[:4]
    height = bracket[3] - bracket[1]
    if not (.7 * h <= height and .1 * height <= bracket[2] - bracket[0] <= .45 * height
            and letter[3] >= bracket[1] + .65 * height):
        return None
    # Compare the bracket height and position, total quote width and
    # each raised stroke. Ignore descenders in the rest of the word.
    profile = [height, y + bracket[1], second[2] - first[0]]
    for left, top, right, end in (first, second):
        if not (.06 * height <= right - left <= .26 * height and .22 * height <= end - top <= .55 * height
                and bracket[1] <= top < end <= bracket[1] + .65 * height):
            return None
        profile.extend((right - left, top - bracket[1], end - top))
    if second[2] - bracket[2] > .8 * height or abs(first[1] - second[1]) + abs(first[3] - second[3]) > .2 * height:
        return None
    return profile


def _missing(text, words, gray):
    if text.count("(") != 1 or text.count(")") != 1:
        return None
    match = _PHRASE.search(text)
    if not match or text.count('"') + text.count("״") != 1:
        return None
    # Both page boxes must delimit the very same run of words.
    start = len(text[:match.start()].split())
    end = start + len(match[0].split())
    if len(words) != len(text.split()) or not words[start].text.startswith("("):
        return None
    span = words[start:end]
    if not span[-1].text.endswith(")" + match["stop"]) or any(w.inserted or w.unconfirmed for w in span):
        return None
    if any(a.bbox[0] <= b.bbox[2] for a, b in zip(span, span[1:])):
        return None
    a = _edge(gray, span[0], opening=True, stop=False)
    b = _edge(gray, span[-1], opening=False, stop=bool(match["stop"]))
    if a and b and all(abs(x - y) <= .15 * min(a[0], b[0]) for x, y in zip(a, b)):
        return match.start("close"), match["quote"]
    return None


def review(blocks, sources, gray):
    """Restore only the missing partner of a visually matched pair."""
    changed = 0
    for block in blocks:
        if (block.ocr or {}).get("engine") != "crnn":
            continue
        counts = Counter()
        for line in block.lines or ():
            source = sources.get(id(line))
            if (source is None or not source.words or line._inserted or line.direction != "rtl"
                    or (line.words and line._word_source is None)):
                continue
            edit = _missing(line.text, source.words, gray)
            if not edit:
                continue
            pos, mark = edit
            if any(box["start"] < pos < box["end"] for box in line.number_boxes or ()):
                continue
            line.text = line.text[:pos] + mark + line.text[pos:]
            line._align_words()
            if line.number_boxes:
                line.number_boxes = [
                    {**box, "start": box["start"] + 1, "end": box["end"] + 1}
                    if box["start"] >= pos else box for box in line.number_boxes
                ]
            counts[")", mark + ")"] += 1
            changed += 1
        if counts:
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.OCR_PAIRED_QUOTES, counts))
    return changed
