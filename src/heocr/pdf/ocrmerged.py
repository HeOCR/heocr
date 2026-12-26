"""Two rows of a scan that Tesseract's page layout ran together into one line, read apart.

On a page that leans a little, the end of a short row can stand level with the far end of the next one. Tesseract then takes both
for one line. Where they lie over each other its words are twice as high as the print and read as nonsense, and the line's box
covers both rows, so no later step sees that anything is missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from statistics import mean, median

from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable

LINE_PSM = 7
MIN_PAGE_WORDS = 20  # fewer Hebrew words don't tell the height of the page's print
TALL = 1.6  # times the height of the page's words: a word over two rows ...
MIN_RUN = 2  # ... stands beside another, ...
MIN_RUN_WIDTH = 4.0  # ... together at least this many word heights wide, ...
MAX_CONFIDENCE = 60.0  # ... and they are read as nonsense. Large or pointed print is as high, but it is read
SPREAD = 50.0  # the words beside the run that are read worse than this belong to it
NEAR = 4.0  # word heights: words farther apart than this are not in one run, whatever line they were put in
READ = .7  # a row is read in another line if that line's words cover this share of it
INK = 70  # so much darker than the paper is ink
SEARCH = (-.02, -.015, -.01, -.005, 0.0, .005, .01, .015, .02)  # slopes tried around the neighbouring lines' own
BODY = .35  # a row's letters are where the ink is over this share of its densest rows of pixels
ROW_HEIGHT = (.35, 1.2)  # times the word height: the body of one row
ROW_WITHIN = .6  # so much of a row's body lies inside the tall words
CLEAR = .8  # the paper between the rows has this much less ink than the rows; pointed letters and their points don't come apart so
EDGE = 4.0  # word heights that the cut may grow by at each side, to end between two words
SURE = 60.0  # mean confidence of a row that takes the place of the nonsense
MIN_LETTERS = 3


@dataclass
class Separated:
    result: OcrResult
    lines: int = 0  # lines read apart
    unread: list[list[float]] = field(default_factory=list)  # two rows in one line, not read surely


@dataclass
class _Rows:
    slope: float
    middle: float
    bodies: list[tuple[int, int]]  # top and bottom of each row's letters, at ``middle``


def _letters(text) -> int:
    return sum("\u05d0" <= c <= "\u05ea" for c in text)


def _height(box) -> float:
    return box[3] - box[1]


def _center(word) -> float:
    return (word.bbox[0] + word.bbox[2]) / 2


def _overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _runs(line, height) -> list[list]:
    """The groups of neighbouring words that are too high for one row and read as nonsense."""
    if _height(line.bbox) < TALL * height:
        return []
    words = sorted(line.words, key=lambda word: word.bbox[0])

    def near(i) -> bool:
        return words[i].bbox[0] - words[i - 1].bbox[2] <= NEAR * height

    runs, start = [], None
    for i in range(len(words) + 1):
        high = i < len(words) and _height(words[i].bbox) >= TALL * height
        if high and (start is None or near(i)):
            start = i if start is None else start
            continue
        if start is not None:
            run = words[start:i]
            if (len(run) >= MIN_RUN and run[-1].bbox[2] - run[0].bbox[0] >= MIN_RUN_WIDTH * height
                    and mean(word.confidence for word in run) < MAX_CONFIDENCE):
                runs.append((start, i))
        start = i if high else None
    grown = []
    for a, b in runs:
        while a and near(a) and words[a - 1].confidence < SPREAD and (not grown or a > grown[-1][1]):
            a -= 1
        while b < len(words) and near(b) and words[b].confidence < SPREAD:
            b += 1
        if grown and a <= grown[-1][1]:
            a = grown.pop()[0]
        grown.append((a, b))
    return [words[a:b] for a, b in grown]


def _slope(lines, box, height) -> float:
    """How much the lines around ``box`` lean, from the feet of their words."""
    found = []
    for line in lines:
        if (len(line.words) < 4 or not _overlap(line.bbox[0], line.bbox[2], box[0], box[2])
                or line.bbox[1] > box[3] + 6 * height or line.bbox[3] < box[1] - 6 * height):
            continue
        feet = [(_center(word), word.bbox[3]) for word in line.words if _height(word.bbox) < TALL * height][:32]
        slopes = [(q - y) / (b - x) for i, (x, y) in enumerate(feet) for b, q in feet[i + 1:] if abs(b - x) > 6 * height]
        if slopes:
            found.append(median(slopes))
    return median(found) if found else 0.0


def _level(pixels, x0, x1, y0, y1, slope, middle, paper):
    """The pixels of a leaning strip, set level; paper where it leaves the page."""
    import numpy as np

    across = np.arange(x0, x1)
    down = np.arange(y0, y1)[:, None] + np.round(slope * (across - middle)).astype(int)[None, :]
    inside = (down >= 0) & (down < pixels.shape[0])
    return np.where(inside, pixels[np.clip(down, 0, pixels.shape[0] - 1), across[None, :]], paper).astype(np.uint8)


def _spans(mask) -> list[tuple[int, int]]:
    import numpy as np

    edges = np.flatnonzero(np.diff(np.concatenate(([0], np.asarray(mask, np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _two_rows(pixels, paper, run, lean, height) -> _Rows | None:
    """The two rows of letters under the words of ``run``, if the paper shows clearly between them."""
    import numpy as np

    tall = [word.bbox for word in run if _height(word.bbox) >= TALL * height]
    x0, x1 = int(min(box[0] for box in tall)), int(max(box[2] for box in tall))
    upper, lower = median(box[1] for box in tall), median(box[3] for box in tall)
    y0, y1 = int(upper - .6 * height), int(lower + .6 * height)
    middle, best = (x0 + x1) / 2, None
    for step in SEARCH:
        ink = (_level(pixels, x0, x1, y0, y1, lean + step, middle, paper) < paper - INK).mean(axis=1)
        dense = float(np.sort(ink)[-max(3, int(.8 * height)):].mean())
        bodies = [(a + y0, b + y0) for a, b in _spans(ink > max(.03, BODY * dense))
                  if ROW_HEIGHT[0] * height <= b - a <= ROW_HEIGHT[1] * height]
        bodies = [(a, b) for a, b in bodies if _overlap(a, b, upper, lower) >= ROW_WITHIN * (b - a)]
        if len(bodies) != 2:
            continue
        clear = 1 - float(ink[bodies[0][1] - y0:bodies[1][0] - y0].mean()) / dense
        if clear >= CLEAR and (best is None or clear > best[0]):
            best = clear, _Rows(lean + step, middle, bodies)
    return best and best[1]


def _read_row(engine, pixels, paper, rows, which, run, height, dpi) -> list | None:
    """The words of one of the two rows, in the page's own pixels; ``None`` when they are not read surely."""
    import numpy as np
    from PIL import Image, ImageOps

    split = (rows.bodies[0][1] + rows.bodies[1][0]) // 2
    margin = round(.45 * height)
    top, bottom = ((rows.bodies[0][0] - margin, split) if which == 0 else (split, rows.bodies[1][1] + margin))
    # A lamed of the lower row reaches above the middle of the gap.
    top -= round(.25 * height) if which else 0
    left, right = min(word.bbox[0] for word in run), max(word.bbox[2] for word in run)
    reach = round(EDGE * height)
    x0, x1 = max(0, int(left) - reach), min(pixels.shape[1], int(right) + reach)
    strip = _level(pixels, x0, x1, top, bottom, rows.slope, rows.middle, paper)
    body = slice(rows.bodies[which][0] - top, rows.bodies[which][1] - top)
    blank = _spans(~(strip[body] < paper - INK).any(axis=0))
    gaps = [(a, b) for a, b in blank if b - a >= .2 * height]
    # The cut ends in the first gap between words outside the run at each side.
    a = max((max(g[0], g[1] - round(.4 * height)) for g in gaps if g[1] <= left - x0 + .3 * height), default=0)
    b = min((min(g[1], g[0] + round(.4 * height)) for g in gaps if g[0] >= right - x0 - .3 * height), default=strip.shape[1])
    if b - a < height:
        return None
    border = max(10, margin)
    image = ImageOps.expand(Image.fromarray(np.ascontiguousarray(strip[:, a:b])), border=border, fill=int(paper))
    try:
        read = engine.recognize(image, dpi=dpi, psm=LINE_PSM).lines
    except OcrUnavailable:
        return None
    words = []
    for word in (word for line in read for word in line.words):
        l, t, r, d = word.bbox
        l, r = max(x0 + a, l - border + x0 + a), min(x0 + b, r - border + x0 + a)
        shift = rows.slope * ((l + r) / 2 - rows.middle)
        t, d = max(0.0, t - border + top + shift), min(float(pixels.shape[0]), d - border + top + shift)
        if l < r and t < d:
            words.append(replace(word, bbox=[float(l), float(t), float(r), float(d)]))
    return words


def _share_out(words, found, two) -> None:
    """Give the words that were read well to their rows, from the run outwards: each to the row it stands level with."""
    seen = [[(_center(word), (word.bbox[1] + word.bbox[3]) / 2) for word in row] for row in two]
    ends = [rows.middle for _, rows in found]
    lean = median(rows.slope for _, rows in found)
    for word in sorted(words, key=lambda word: min(abs(_center(word) - end) for end in ends)):
        x, y = _center(word), (word.bbox[1] + word.bbox[3]) / 2
        off = [min((abs(x - a), abs(y - b - lean * (x - a))) for a, b in row)[1] for row in seen]
        which = off[1] <= off[0]
        two[which].append(word)
        seen[which].append((x, y))


def _covered(word, others) -> bool:
    x0, y0, x1, y1 = word.bbox
    return any(_overlap(x0, x1, box[0], box[2]) >= .4 * min(x1 - x0, box[2] - box[0])
               and _overlap(y0, y1, box[1], box[3]) >= .4 * min(y1 - y0, _height(box)) for box in others)


def _read_elsewhere(run, rows, others) -> bool:
    """Whether another line holds one of the two rows: then nothing is lost, however high the words of this one are."""
    left, right = min(word.bbox[0] for word in run), max(word.bbox[2] for word in run)
    for top, bottom in rows.bodies:
        wide = 0.0
        for x0, y0, x1, y1 in others:
            shift = rows.slope * ((x0 + x1) / 2 - rows.middle)
            if _overlap(y0 - shift, y1 - shift, top, bottom) >= READ * (bottom - top):
                wide += _overlap(x0, x1, left, right)
        if wide >= READ * (right - left):
            return True
    return False


def _line(like, words) -> OcrLine:
    words = sorted(words, key=lambda word: -word.bbox[2])
    box = [f(word.bbox[k] for word in words) for f, k in ((min, 0), (min, 1), (max, 2), (max, 3))]
    return replace(like, text=" ".join(word.text for word in words), bbox=box, words=words,
                   confidences=[word.confidence for word in words], number_readings=[], marks_turned=type(like.marks_turned)())


def separate(engine, image, result: OcrResult, dpi, stop=lambda: False) -> Separated:
    """The lines of ``result``, those that hold two rows of the page as two lines.

    The words that were read well stay as they are, each in its own row. If the rest of either row can't be read surely, the line
    stays as it was and its place is given in ``unread``.
    """
    import numpy as np

    heights = [_height(word.bbox) for line in result.lines for word in line.words if _letters(word.text) >= 2]
    if len(heights) < MIN_PAGE_WORDS:
        return Separated(result)
    height = median(heights)
    suspects = [(i, runs) for i, line in enumerate(result.lines) if (runs := _runs(line, height))]
    if not suspects:
        return Separated(result)
    pixels = np.asarray(image.convert("L"))
    paper = int(np.median(pixels))
    placed, unread, split = {}, [], 0
    for i, runs in suspects:
        line = result.lines[i]
        lean = _slope(result.lines, line.bbox, height)
        found = [(run, rows) for run in runs if (rows := _two_rows(pixels, paper, run, lean, height))]
        if not found:
            continue
        nonsense = {id(word) for run, _ in found for word in run}
        # A word over two rows that was read as nonsense, in a line beside this one, doesn't tell that either row was read.
        others = [word.bbox for other in result.lines for word in other.words if id(word) not in nonsense
                  and (_height(word.bbox) < TALL * height or word.confidence >= MAX_CONFIDENCE)]
        two = ([], [])
        sure = True
        for run, rows in found:
            for which in (0, 1):
                words = None if stop() else _read_row(engine, pixels, paper, rows, which, run, height, dpi)
                new = [word for word in words or [] if not _covered(word, others)]
                # The whole row has to be read well, not only the words that are new.
                if (sum(_letters(word.text) for word in new) < MIN_LETTERS
                        or min(mean(word.confidence for word in part) for part in (words, new)) < SURE):
                    sure = False
                    break
                two[which].extend(new)
            if not sure:
                break
        if not sure:
            unread.extend([f(word.bbox[k] for word in run) for f, k in ((min, 0), (min, 1), (max, 2), (max, 3))]
                          for run, rows in found if not _read_elsewhere(run, rows, others))
            continue
        _share_out([word for word in line.words if id(word) not in nonsense], found, two)
        placed[i] = [_line(line, words) for words in two]
        split += 1
    if not split:
        return Separated(result, 0, unread)
    lines = [new for i, line in enumerate(result.lines) for new in placed.get(i, [line])]
    return Separated(OcrResult(lines, result.line_model_sha256), split, unread)
