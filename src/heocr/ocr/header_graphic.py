"""Keep graphic marks near headings out of the text."""

from collections import Counter
import re

from heocr import repairs
from heocr.ocr.boundary_punctuation import _components


def _ornament(crop):
    """Require a dense, connected figure with more than four large holes."""
    from PIL import Image

    # Bound the flood fills and disregard pinholes and threshold artefacts.
    size = 64
    pixels = crop.resize((size, size), Image.Resampling.BOX).tobytes()
    grid = {divmod(i, size) for i in range(len(pixels))}
    for cutoff in (110, 160):
        ink = {p for p in grid if pixels[p[0] * size + p[1]] < cutoff}
        if not .3 <= len(ink) / len(grid) <= .8:
            return False
        # Touching eights can make a fifth hole between them. Reject a
        # narrow join on either axis, even when it survives both cutoffs.
        for coords in zip(*ink):
            counts = Counter(coords)
            if min(counts[i] for i in range(size // 4, 3 * size // 4)) < size / 4:
                return False
        largest = max(_components(ink), key=len)
        if len(largest) < .98 * len(ink):
            return False
        holes = [part for part in _components(grid.difference(largest))
                 if len(part) >= .02 * len(grid)
                 and all(0 < x < size - 1 and 0 < y < size - 1 for x, y in part)]
        if len(holes) <= 4:
            return False
    return True


def _row(block, sources):
    if block.kind != "text" or len(block.lines or ()) != 1 or block.checks or block.repairs:
        return None
    line, = block.lines
    source = sources.get(id(line))
    if (not source or line.direction != "rtl" or line._inserted or line._scan_verified or line.number_boxes
            or line.words or source.number_readings or source.numbers_replaced
            or line.text != block.text or line.text != " ".join(w.text for w in source.words)
            or any(w.inserted or w.unconfirmed for w in source.words)):
        return None
    return source.words


def review(gray, blocks, sources):
    """Only a weak page-reader fallback beside two aligned, intact rows."""
    if len(blocks) < 2:
        return 0
    upper, lower = blocks[:2]
    if ((upper.ocr or {}).get("engine") != "crnn" or (lower.ocr or {}).get("engine") != "tesseract"
            or "crnn_low_confidence" not in lower.flags):
        return 0
    first, second = _row(upper, sources), _row(lower, sources)
    if not first or not second or len(first) < 2 or len(second) < 3:
        return 0
    mark, *rest = second
    if not re.fullmatch("[0-9]{2}", mark.text) or not 0 <= mark.confidence <= 50:
        return 0
    left, top, right, bottom = map(round, mark.bbox)
    width, height = right - left, bottom - top
    if not (0 <= left < right <= gray.width and 0 <= top < bottom <= .15 * gray.height
            and 64 <= height <= 384 and .8 * height <= width <= 1.25 * height):
        return 0
    # The mark spans both rows and sits apart from their shared right edge.
    edges = [max(w.bbox[2] for w in row) for row in (first, rest)]
    if abs(edges[0] - edges[1]) > .1 * width or not all(.1 * width <= left - x <= .6 * width for x in edges):
        return 0
    for row in (first, rest):
        for word in row:
            _, y, _, end = word.bbox
            if (word.confidence < 85 or not re.fullmatch("[א-ת]+", word.text)
                    or not top <= y < end <= bottom or end - y > height / 3):
                return 0
    if (max(w.bbox[3] for w in first) >= min(w.bbox[1] for w in rest)
            or not _ornament(gray.crop((left, top, right, bottom)))):
        return 0
    line, = lower.lines
    line.text = lower.text = " ".join(w.text for w in rest)
    line._scan_digits = ()
    line._words = tuple((w.text, w.confidence) for w in rest)
    lower.repairs.extend(repairs.record(repairs.OCR_HEADER_GRAPHIC, Counter({(mark.text + " ", ""): 1})))
    return len(mark.text)


def above_heading(image, lines):
    """A wide, branching emblem over two centred rows in a letterhead image."""
    if len(lines) != 3:
        return False
    mark, upper, lower = lines
    if (len(mark.words) != 1 or not re.fullmatch("[0-9]", mark.text)
            or mark.paragraph != upper.paragraph or mark.number_readings or mark.numbers_replaced):
        return False
    word = mark.words[0]
    if (word.inserted or word.text != mark.text or word.bbox != mark.bbox
            or not 0 <= word.confidence <= 35):
        return False
    x, y, right, bottom = map(round, word.bbox)
    w, h = right - x, bottom - y
    if not (0 <= x < right <= image.width and 0 <= y < bottom <= image.height
            and 40 <= h <= 320 and 1.6 * h <= w <= 2.6 * h):
        return False
    last = bottom
    for row, alphabet in ((upper, "[א-ת]+"), (lower, "[A-Za-z]+")):
        a, b, c, d = row.bbox
        if (len(row.words) < 2 or len(row.confidences) != len(row.words) or min(row.confidences) < 85
                or not 0 < b - last <= h or c - a < 1.5 * w
                or not .2 * h <= d - b <= .45 * h or abs(a + c - x - right) > .2 * w
                or any(t.confidence < 85 or t.inserted or not re.fullmatch(alphabet, t.text) for t in row.words)):
            return False
        last = d

    # A broad solid band branches into several separate feet, even at
    # two ink thresholds. A large weak digit alone is never sufficient.
    crop = image.crop((x, y, right, bottom)).convert("L")
    for cutoff in (175, 205):
        for level in (.55, .6, .8, .85):
            at = int(level * h)
            row = crop.crop((0, at, w, at + 1)).tobytes()
            runs = re.findall("1+", "".join("1" if p < cutoff else "0" for p in row))
            if level < .7:
                if not any(len(run) >= .7 * w for run in runs):
                    return False
            elif sum(len(run) >= .08 * w for run in runs) < 3:
                return False
    return True
