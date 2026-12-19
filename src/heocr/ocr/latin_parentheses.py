"""Check the edges of Latin parentheticals in modern Hebrew scans."""

from collections import Counter
import re

from heocr import repairs
from heocr.ocr.boundary_punctuation import MAX_WORD_HEIGHT
from heocr.ocr.regions import INK_LEVEL
from heocr.ocr.signs import Symbol, shown


_END = re.compile(r"(?<!\S)\([A-Za-z]{2,}\)\u200f$")
_OPEN = re.compile(r"(?<!\S)\( ([A-Za-z]{2,})$")
_CLOSE = re.compile(r"^\(([A-Za-z]{2,})\u200f(?= [א-ת]{2,})")


def _bands(gray, word):
    """Isolated columns of ink, left to right in a bounded word crop."""
    x, y, right, bottom = map(round, word.bbox)
    if not (12 <= bottom - y <= MAX_WORD_HEIGHT and 1 <= right - x <= 2048):
        return []
    crop = gray.crop((x, y, right, bottom))
    dark, paper = crop.getextrema()
    if paper - dark < 90:
        return []
    mask = crop.point(lambda pixel: 255 if pixel < (dark + paper) / 2 else 0)
    bands = []
    for run in re.finditer(b"\x01+", bytes(mask.getprojection()[0])):
        a, b = run.span()
        _, top, _, end = mask.crop((a, 0, b, mask.height)).getbbox()
        bands.append((x + a, y + top, x + b, y + end))
    return bands


def _bracket(gray, box, mark, height):
    x, y, r, b = box
    return (b - y >= .8 * height and 2 <= r - x <= .4 * height
            and shown(gray, Symbol(mark, box)) == mark)


def _stop(gray, word):
    # In RTL prose the sentence stop is physically left of the Latin
    # opening parenthesis. Reject a comma, a speck or a touching mark.
    bands = _bands(gray, word)
    if len(bands) < 4:
        return False
    dot, opening, closing = bands[0], bands[1], bands[-1]
    h = opening[3] - opening[1]
    w, d = dot[2] - dot[0], dot[3] - dot[1]
    if not (2 <= w <= .2 * h and .75 * w <= d <= 1.25 * w
            and .6 * h <= dot[3] - opening[1] <= .85 * h and 0 < opening[0] - dot[2] <= .25 * h):
        return False
    return (sum(gray.crop(dot).histogram()[:INK_LEVEL]) >= .5 * w * d
            and _bracket(gray, opening, "(", word.bbox[3] - word.bbox[1])
            and _bracket(gray, closing, ")", h))


def _reliable(word):
    return word.confidence >= 80 and not word.inserted and not word.unconfirmed


def _wrapped(gray, first, second, upper, lower):
    """The two ends on separate Hebrew lines have mirrored physical shapes."""
    a, b = _OPEN.search(first.text), _CLOSE.match(second.text)
    if not a or not b or len(upper.words) < 2:
        return None
    mark, start = upper.words[-2:]
    end = lower.words[0]
    if ([mark.text, start.text] != ["(", a[1]] or end.text != b[0]
            or not all(_reliable(w) for w in (mark, start, end))):
        return None
    x, y, r, bottom = map(round, mark.bbox)
    h = bottom - y
    if not (12 <= h <= MAX_WORD_HEIGHT and 0 < x - start.bbox[2] <= h
            and min(upper.bbox[2], lower.bbox[2]) - max(upper.bbox[0], lower.bbox[0]) >= h
            and .75 * h <= end.bbox[3] - end.bbox[1] <= 1.25 * h
            and min(bottom, start.bbox[3]) - max(y, start.bbox[1]) >= .75 * h
            and 0 < end.bbox[1] - bottom <= h):
        return None
    bands = _bands(gray, end)
    if (len(bands) < 3 or not _bracket(gray, (x, y, r, bottom), ")", h)
            or not _bracket(gray, bands[0], "(", h)):
        return None
    return a, b


_TAIL = re.compile(r"\([א-ת]+(?: [א-ת]+)+ (?P<dash>[–—])(?P<name>[A-Za-z]{2,})\)\.$")


def _latin_tail(gray, source, line):
    """Keep the RTL separator and sentence ending outside a final LTR name."""
    text = line.text
    if (line.words or line._scan_verified or text.count("(") != 1 or text.count(")") != 1
            or not (match := _TAIL.search(text))):
        return None
    words = source.words
    dash, name = match["dash"], match["name"]
    if (len(words) < 4 or [w.text.rstrip("\u200f") for w in words[:-2]] != text.split()[:-1]
            or words[-2].text not in ("–", "—") or words[-1].text != ".(" + name + "\u200f"):
        return None
    label, bar, term = words[-3:]
    if (not _reliable(label) or not _reliable(bar) or term.confidence < 70
            or term.inserted or term.unconfirmed):
        return None
    x, y, r, bottom = term.bbox
    h = bottom - y
    a, top, b, end = bar.bbox
    if not (0 <= x < r < a < b <= gray.width and 0 <= y < bottom <= gray.height
            and 16 <= h <= MAX_WORD_HEIGHT and .35 * h <= b - a <= h and 0 < end - top <= .15 * h
            and y + .3 * h <= top < end <= y + .7 * h and .15 * h <= a - r <= .6 * h
            and .15 * h <= label.bbox[0] - b <= .6 * h and label.bbox[1] < top < label.bbox[3]):
        return None
    # A detached box alone can also be a speck or an OCR artifact.
    stroke = gray.crop(bar.bbox).convert("L").point(lambda v: 255 if v < INK_LEVEL else 0)
    if not stroke.width or not stroke.height or sum(stroke.getprojection()[0]) < .85 * stroke.width:
        return None
    bands = _bands(gray, term)
    if len(bands) < 4:
        return None
    dot, bracket, letter = bands[:3]
    width, height = dot[2] - dot[0], dot[3] - dot[1]
    if not (2 <= width <= .2 * h and .75 * width <= height <= 1.25 * width
            and .6 * h <= dot[3] - y <= .85 * h and 0 < bracket[0] - dot[2] <= .25 * h
            and 0 < letter[0] - bracket[2] <= .3 * h and _bracket(gray, bracket, "(", h)):
        return None
    # Group the dash with the Hebrew clause and isolate the Latin word.
    # Preserve the line reader's dash even if the page reader differs.
    return " " + dash + name + ").", dash + " " + name + " )."


def review(blocks, sources, gray):
    """Keep the Latin letters on their original lines. Account for removed bidi marks."""
    changed = removed = 0
    for block in blocks:
        if (block.ocr or {}).get("engine") != "crnn" or not ("\u200f" in block.text or ")." in block.text):
            continue
        edits = Counter()
        previous = None
        for line in block.lines or ():
            source = sources.get(id(line))
            if (not source or not source.words or line._inserted or line.direction != "rtl"
                    or line.number_boxes or (line.words and line._word_source is None)
                    or not re.search("[א-ת]{2,}", line.text)):
                previous = None
                continue
            if line.text.endswith(").") and (tail := _latin_tail(gray, source, line)):
                before, after = tail
                line.text = line.text[:-len(before)] + after
                edits[before, after] += 1
                changed += 1
            if previous and (pair := _wrapped(gray, previous, line, sources[id(previous)], source)):
                a, b = pair
                opening, closing = "(" + a[1], b[1] + ")"
                previous.text = previous.text[:a.start()] + opening
                line.text = closing + line.text[b.end():]
                previous._align_words()
                line._align_words()
                edits[a[0] + "\n" + b[0], opening + "\n" + closing] += 1
                removed += 1
                changed += 1
            word = source.words[-1]
            if ((match := _END.search(line.text)) and word.text == match[0]
                    and _reliable(word) and _stop(gray, word)):
                line.text = line.text[:-1] + "."
                line._align_words()
                edits[match[0], match[0][:-1] + "."] += 1
                changed += 1
            previous = line
        if edits:
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.OCR_LATIN_PARENTHESES, edits))
    return changed, -removed
