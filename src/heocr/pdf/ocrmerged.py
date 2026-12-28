"""Two rows of a scan that Tesseract's page layout ran together into one line, read apart.

On a page that leans a little, the end of a short row can stand level with the far end of the next one. Tesseract then takes both
for one line. Where they lie over each other its words are twice as high as the print and read as nonsense, and the line's box
covers both rows, so no later step sees that anything is missing.

``find`` looks for such places in the page's reading and changes nothing. ``separate`` runs after every other step, on the finished
lines, and puts new words only where the two rows lie over each other: all else on the page stays as it was read.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from statistics import mean, median

from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord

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
RHYTHM = 5  # rows looked at above and below the two, for how evenly the page's rows follow each other
EVEN, UNEVEN = .3, .6  # the ink is this much alike one row on, at least, or else only farther on: then the two are halves of one row
RIM = .3  # word heights above and below a row's body, for its ascenders and tails
SAME_ROW = .6  # how like a row's own reading the words of the run have to be, to be that row
DIFFERENT = 5  # a reading with fewer different letters, "בבבה" for example, is like any nonsense: it doesn't show that a row was read
UNBROKEN = .98  # ink without a gap over this share of the run is a rule or a stroke of a pen, unless letters were read in it
SAME_PLACE = .8  # a place that lies so far inside another is the same one: two lines can hold the same rows
SURE = 60.0  # mean confidence of a row that takes the place of the nonsense
MIN_LETTERS = 3


SAME_WORD, SAME_WORDS = .5, .6  # how like the page's first reading the finished line has to be, beside the run and in all


@dataclass
class _Rows:
    slope: float
    middle: float
    bodies: list[tuple[int, int]]  # top and bottom of each row's letters, at ``middle``


@dataclass
class Merged:
    """Two rows in one line."""

    line: OcrLine  # as it was read first
    run: list[OcrWord]  # the words where they lie over each other, from left to right
    rows: _Rows
    others: list[list[float]]  # the words read beside them
    height: float

    @property
    def box(self) -> list[float]:
        return _around(self.run)


@dataclass
class Separated:
    lines: int = 0  # lines read apart
    characters: int = 0  # how many more the text has now
    words: list[list[float]] = field(default_factory=list)  # the boxes of the words put in
    unread: list[list[float]] = field(default_factory=list)  # rows run together into one line that the text lacks


def _letters(text) -> int:
    return sum("\u05d0" <= c <= "\u05ea" for c in text)


def _height(box) -> float:
    return box[3] - box[1]


def _around(words) -> list[float]:
    return [f(word.bbox[k] for word in words) for f, k in ((min, 0), (min, 1), (max, 2), (max, 3))]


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


def _halves(pixels, paper, box, rows) -> bool:
    """Whether the two rows are the tops and the feet of one row of letters, whose thin uprights the scan has lost. The page's rows
    then follow each other unevenly: a half stands near the other half and far from the next row."""
    import numpy as np

    (top, _), (_, bottom) = rows.bodies
    apart = (sum(rows.bodies[1]) - sum(rows.bodies[0])) / 2
    middle, reach = (top + bottom) / 2, (RHYTHM + .5) * apart
    strip = _level(pixels, int(box[0]), int(box[2]), int(middle - reach), int(middle + reach), rows.slope, rows.middle, paper)
    ink = np.clip(paper - strip.astype(float) - 20, 0, None).mean(axis=1)
    smooth = max(1, int(apart / 8))
    ink = np.convolve(ink, np.ones(smooth) / smooth, "same")
    ink -= ink.mean()

    def alike(lag) -> float:
        a, b = ink[:-lag], ink[lag:]
        return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))

    first, last = max(1, int(.8 * apart)), int(4 * apart)
    if last >= len(ink):
        return False
    return (max(alike(lag) for lag in range(first, int(1.2 * apart) + 1)) < EVEN
            and max(alike(lag) for lag in range(int(1.5 * apart), last)) >= UNEVEN)


def _paired(words, texts) -> list[str | None]:
    """For each of the ``words`` the one of ``texts`` that stands in its place: the two are readings of the same row."""
    if len(words) == len(texts):
        return list(texts)
    best = [[(0.0, [])] * (len(texts) + 1) for _ in range(len(words) + 1)]
    for i in range(1, len(words) + 1):
        best[i][0] = 0.0, [None] * i
        for j in range(1, len(texts) + 1):
            alike = _alike(words[i - 1].text, texts[j - 1])
            score, pairs = best[i - 1][j - 1]
            choices = [(best[i - 1][j][0], [*best[i - 1][j][1], None]), best[i][j - 1]]
            if alike >= SAME_WORD:
                choices.append((score + alike, [*pairs, texts[j - 1]]))
            best[i][j] = max(choices, key=lambda choice: choice[0])
    return best[-1][-1][1]


def _read_row(engine, reader, pixels, paper, rows, which, run, height, dpi) -> list | None:
    """The words of one of the two rows, in the page's own pixels; ``None`` when nothing could be read. The line model ``reader``
    gives their letters, Tesseract their places."""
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
    words.sort(key=lambda word: -_center(word))
    if reader is not None and words:
        slack = border - 6
        (again,) = reader.read_many([image.crop((slack, slack, image.width - slack, image.height - slack))])
        texts = again.text.split() if again is not None else []
        words = [replace(word, text=text) if text else word for word, text in zip(words, _paired(words, texts))]
    return words


def _row_of(words, merged, two) -> int | None:
    """The row that the words at one side of the run stand in; ``None`` when they are not all in one."""
    if not words:
        return None
    lean = merged.rows.slope
    seen = [[(_center(word), (word.bbox[1] + word.bbox[3]) / 2) for word in row] for row in two]
    found = set()
    middle = merged.rows.middle
    for word in sorted(words, key=lambda word: abs(_center(word) - middle)):
        x, y = _center(word), (word.bbox[1] + word.bbox[3]) / 2
        off = [min((abs(x - a), abs(y - b - lean * (x - a))) for a, b in row)[1] for row in seen]
        which = int(off[1] <= off[0])
        found.add(which)
        seen[which].append((x, y))
    return found.pop() if len(found) == 1 else None


def _covered(word, others) -> bool:
    x0, y0, x1, y1 = word.bbox
    return any(_overlap(x0, x1, box[0], box[2]) >= .4 * min(x1 - x0, box[2] - box[0])
               and _overlap(y0, y1, box[1], box[3]) >= .4 * min(y1 - y0, _height(box)) for box in others)


def _reach(pixels, paper, merged, which) -> tuple[float, float]:
    """From where to where the ink of one of the two rows goes, within the run."""
    import numpy as np

    left, _, right, _ = merged.box
    top, bottom = merged.rows.bodies[which]
    strip = _level(pixels, int(left), int(right), top, bottom, merged.rows.slope, merged.rows.middle, paper)
    inked = np.flatnonzero((strip < paper - INK).any(axis=0))
    return (int(left) + float(inked[0]), int(left) + float(inked[-1]) + 1) if len(inked) else (left, right)


def _unbroken(pixels, paper, merged, which) -> bool:
    """Whether the ink of one of the two rows is a rule or a stroke of a pen: words have gaps between them."""
    left, right = _reach(pixels, paper, merged, which)
    top, bottom = merged.rows.bodies[which]
    strip = _level(pixels, int(left), int(right), top, bottom, merged.rows.slope, merged.rows.middle, paper)
    return max((b - a for a, b in _spans((strip < paper - INK).any(axis=0))), default=0) >= UNBROKEN * (right - left)


def _says(text, row) -> bool:
    """Whether ``row``, the reading of one row without its spaces, stands somewhere in ``text``."""
    text = "".join(text.split())
    starts = {max(0, block.b - block.a) for block in SequenceMatcher(None, row, text, autojunk=False).get_matching_blocks() if block.size > 1}
    return any(_alike(row, text[start:start + len(row)]) >= SAME_ROW for start in starts)


def _missing(pixels, paper, merged, readings, finished) -> list[int]:
    """Which of the two rows the page's text lacks: no other line's words cover it, and no ``finished`` line there says what it says.
    The line itself can: a later step may have read it again and found one of the rows."""
    missing = []
    for which, (top, bottom) in enumerate(merged.rows.bodies):
        left, right = _reach(pixels, paper, merged, which)
        wide = 0.0
        for x0, y0, x1, y1 in merged.others:
            shift = merged.rows.slope * ((x0 + x1) / 2 - merged.rows.middle)
            if _overlap(y0 - shift, y1 - shift, top, bottom) >= READ * (bottom - top):
                wide += _overlap(x0, x1, left, right)
        if wide >= READ * (right - left):
            continue
        row = "".join(word.text for word in readings[which] if merged.box[0] <= _center(word) <= merged.box[2])
        if _letters(row) < MIN_LETTERS and _unbroken(pixels, paper, merged, which):
            continue
        run = " ".join(word.text for word in sorted(merged.run, key=lambda word: -_center(word)))
        there = [text for text, box in finished if _overlap(box[1], box[3], top, bottom) >= READ * (bottom - top)
                 and _overlap(box[0], box[2], left, right)]
        if len({c for c in row if _letters(c)}) < DIFFERENT or not any(_says(text, row) for text in (run, *there)):
            missing.append(which)
    return missing


def _place(pixels, paper, merged, missing) -> list[float]:
    """The box of the rows that are ``missing``, on the leaning page."""
    boxes = []
    for which in missing:
        left, right = _reach(pixels, paper, merged, which)
        top, bottom = merged.rows.bodies[which]
        shifts = [merged.rows.slope * (x - merged.rows.middle) for x in (left, right)]
        boxes.append((left, max(0.0, top + min(shifts) - RIM * merged.height), right,
                      min(float(pixels.shape[0]), bottom + max(shifts) + RIM * merged.height)))
    return [f(box[k] for box in boxes) for f, k in ((min, 0), (min, 1), (max, 2), (max, 3))]


def _report(places, box) -> None:
    """Add ``box`` to ``places``, of two boxes of the same place only the larger one."""
    def within(one, two) -> bool:
        shared = _overlap(one[0], one[2], two[0], two[2]) * _overlap(one[1], one[3], two[1], two[3])
        return shared >= SAME_PLACE * (one[2] - one[0]) * (one[3] - one[1])

    if not any(within(box, other) for other in places):
        places[:] = [other for other in places if not within(other, box)] + [box]


def _alike(one, two) -> float:
    return SequenceMatcher(None, one, two, autojunk=False).ratio()


def _side(texts, words, nearest) -> bool:
    """Whether the finished ``texts`` are the ``words`` at one side of the run, ``nearest`` to it first or last."""
    alike = [_alike(text, word.text) for text, word in zip(texts, words)]
    return not words or alike[nearest] >= SAME_WORD and mean(alike) >= SAME_WORDS


def find(image, result: OcrResult) -> list[Merged]:
    """The places where a line of ``result`` holds two rows of the page."""
    import numpy as np

    heights = [_height(word.bbox) for line in result.lines for word in line.words if _letters(word.text) >= 2]
    if len(heights) < MIN_PAGE_WORDS:
        return []
    height = median(heights)
    suspects = [(line, runs) for line in result.lines if (runs := _runs(line, height))]
    if not suspects:
        return []
    pixels = np.asarray(image.convert("L"))
    paper = int(np.median(pixels))
    found = []
    for line, runs in suspects:
        lean = _slope(result.lines, line.bbox, height)
        places = [(run, rows) for run in runs if (rows := _two_rows(pixels, paper, run, lean, height))
                  and not _halves(pixels, paper, _around(run), rows)]
        nonsense = [word for run, _ in places for word in run]
        others = _well_read(result.lines, nonsense, height) if places else []
        found += [Merged(line, run, rows, others, height) for run, rows in places]
    return found


def _holds(reading, merged) -> bool:
    """Whether the run is in this line. Other steps give a line and its words new objects, but leave the boxes of the words."""
    boxes = {tuple(word.bbox) for word in reading.words}
    return all(tuple(word.bbox) in boxes for word in merged.run)


def _well_read(lines, nonsense, height) -> list[list[float]]:
    """The boxes of the words that hold their place on the page. A word over two rows that was read as nonsense, in a line beside
    this one, doesn't tell that either row was read."""
    leave = {tuple(word.bbox) for word in nonsense}
    return [list(word.bbox) for line in lines for word in line.words if tuple(word.bbox) not in leave
            and (_height(word.bbox) < TALL * height or word.confidence >= MAX_CONFIDENCE)]


def _surely(readings, merged) -> tuple[list, list] | None:
    """The new words of each row, if both rows were read surely."""
    two = []
    for words in readings:
        new = [word for word in words if not _covered(word, merged.others)]
        # The whole row has to be read well, not only the words that are new.
        if (sum(_letters(word.text) for word in new) < MIN_LETTERS
                or min(mean(word.confidence for word in part) for part in (words, new)) < SURE):
            return None
        two.append(new)
    return two[0], two[1]


def _put_apart(block, line, reading, merged, two, records, scale) -> bool:
    """Make the finished ``line`` of ``block`` two lines. The words beside the run keep the text they have there."""
    left, _, right, _ = merged.box
    run = {tuple(word.bbox) for word in merged.run}
    beside = sorted((word for word in reading.words if tuple(word.bbox) not in run), key=lambda word: -word.bbox[2])
    before = [word for word in beside if _center(word) > (left + right) / 2]
    after = beside[len(before):]
    texts = line.text.split()
    if len(texts) < len(beside) or block.text != "\n".join(other.text for other in block.lines):
        return False
    head, tail = texts[:len(before)], texts[len(texts) - len(after):]
    if not (_side(head, before, -1) and _side(tail, after, 0)):
        return False
    sides = [(words, said, _row_of(words, merged, two)) for words, said in ((before, head), (after, tail))]
    if any(words and row is None for words, _, row in sides):
        return False
    rows = []
    for which, new in enumerate(two):
        first, last = (side if side[2] == which else ([], [], None) for side in sides)
        words = [*first[0], *new, *last[0]]
        rows.append((" ".join([*first[1], *(word.text for word in new), *last[1]]), words))
    kept = next((row for _, _, row in sides if row is not None), 0)
    made = [None, None]
    for which, (text, words) in enumerate(rows):
        box = _around(words)
        if which == kept:  # the line that stays keeps what other steps have noted on it
            made[which] = line
            if line.words is not None and line._word_source is None:
                line._word_source = line.text
        else:
            made[which] = replace(line, words=None, _word_source=None, _scan_digits=(), flags=list(line.flags))
        new = made[which]
        new.text, new.bbox = text, [v / scale for v in box]
        new._words = tuple((word.text, word.confidence) for word in words) if line._words else ()
        new._align_words()
        records[id(new)] = replace(reading, text=text, bbox=box, words=words, confidences=[word.confidence for word in words])
    k = next(i for i, other in enumerate(block.lines) if other is line)
    block.lines[k:k + 1] = made
    return True


def separate(engine, image, places, blocks, records, dpi, *, reader=None, stop=lambda: False) -> Separated:
    """Read apart the rows of ``places`` (``find``) in the finished ``blocks`` of the page.

    If either row can't be read surely, or the words beside the run are not where they should be in the finished line, the line
    stays as it was, and what the text lacks, both rows or one, is given in ``unread``. ``records`` holds Tesseract's reading of each
    line, by its ``id``.
    """
    import numpy as np

    from heocr.textflags import text_flags

    done = Separated()
    if not places:
        return done
    pixels = np.asarray(image.convert("L"))
    paper = int(np.median(pixels))
    scale = dpi / 72
    for merged in places:
        at = next(((block, line, reading) for block in blocks if block.kind == "text" for line in block.lines or ()
                   if (reading := records.get(id(line))) is not None and _holds(reading, merged)), None)
        # Other steps may have read a part of the rows since.
        merged.others += _well_read([reading for block in blocks for line in block.lines or ()
                                     if (reading := records.get(id(line))) is not None], merged.run, merged.height)
        alone = sum(other.line is merged.line for other in places) == 1
        readings = [[] if stop() else _read_row(engine, reader, pixels, paper, merged.rows, which, merged.run, merged.height, dpi) or []
                    for which in (0, 1)]
        two = _surely(readings, merged) if at and alone else None
        original = at[0].text if at else ""
        if two is None or not _put_apart(*at, merged, two, records, scale):
            finished = [(line.text, [v * scale for v in line.bbox]) for block in blocks for line in block.lines or () if line.bbox]
            if missing := _missing(pixels, paper, merged, readings, finished):
                _report(done.unread, _place(pixels, paper, merged, missing))
            continue
        block = at[0]
        block.text = "\n".join(line.text for line in block.lines)
        stale = set(text_flags(original))
        block.flags[:] = [flag for flag in block.flags if flag not in stale] + text_flags(block.text)
        done.characters += sum(not c.isspace() for c in block.text) - sum(not c.isspace() for c in original)
        done.lines += 1
        done.words += [word.bbox for row in two for word in row]
    return done
