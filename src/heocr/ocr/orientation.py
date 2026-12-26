"""Reading of pages that stand on their side or on their head (``ocr_try_turns``, on by default).

Tesseract, as ``heocr`` runs it, does not detect a page's orientation. A half turn reads as noise. On its side, a
page reads either as noise or, in one of the two directions, with its lines standing upright (tall, narrow line
boxes), which ``heocr`` cannot lay out. So a reading counts only when its lines lie flat. A page that reads well and flat
as it stands is left as it is, at no cost. One that does not is read at the other three quarter turns, and one of them is
taken only if it reads far better. Pointed print, and print in letters the model knows less well, reads far better on its feet and
still not surely: such a turn is taken when the shapes of its lines also say that they stand (``heocr.ocr.wayup``).
"""
from __future__ import annotations

from heocr.ocr.tesseract import OcrUnavailable

TURNS = (90, 180, 270)  # degrees counter-clockwise
SURE_WORD = 70.0  # a word at least this confident counts as read
STANDS = 70.0  # a page whose words average this much, with MIN_STANDING sure words, is left as it is
MIN_STANDING = 5
TAKEN = 70.0  # a turned reading is taken only when its words average this much, or its lines are seen to stand (``_seen_to_stand``) ...
MIN_TAKEN = 10  # ... it has at least this many sure words ...
TIMES = 3  # ... and at least this many times as many as the page had as it stood
SEEN_LINES = 15  # the longest lines of a reading are looked at, this many at most ...
SEEN_HEIGHT = 8  # ... and none lower than this, in pixels
UPRIGHT_LINE = 1.5  # a line of two words or more this many times taller than wide is standing on end
LOOK_EDGE = 800  # ``lines_run_across`` looks at the page scaled down to this long edge ...
LOOK_CONTRAST = 32  # ... where a pixel this much darker than the paper around it is ink, ...
LOOK_TILES = 6  # ... in this many tiles by as many, ...
LOOK_INK = 0.02  # ... leaving out the tiles with less ink than this, ...
LOOK_TILTS = range(-15, 16, 3)  # ... at these tilts, in degrees: a photo is seldom taken straight
LOOK_GAP, LOOK_RUN = 12, 60  # ink closer together than the first, in pixels, is one run; one this long is a line's
LOOK_MARGIN = 30  # the outer 1/30 of each side is left out: scanner borders and book edges
LOOK_RULE = 30  # ink unbroken for this many pixels, along or across, is a drawn line (ruling, table, form), not writing
LOOK_SHARP = 0.3  # the sharpness of the rows, as a logarithm, has to pass this by itself, and ...
LOOK_SURE = 1.0  # ... together with the runs this; anything less is left to the full check
STRIP = 0.1  # an image whose short side is less than this share of its long one is a line or two cut out: too little to look at,
STRIP_TILES = 12  # ... and so is one with ink in fewer of the LOOK_TILES x LOOK_TILES tiles than this: such a line, tilted on a wider background


def _on_end(line) -> bool:
    x0, y0, x1, y1 = line.bbox
    return len(line.confidences) > 1 and y1 - y0 > UPRIGHT_LINE * (x1 - x0)


def lies_flat(result) -> bool:
    """Whether most words of a reading are in lines that lie flat."""
    return 2 * sum(len(line.confidences) for line in result.lines if _on_end(line)) < result.words


def sure_words(result) -> int:
    """The confident words of a reading's flat lines: a line read standing on end counts for nothing."""
    return sum(c >= SURE_WORD for line in result.lines if not _on_end(line) for c in line.confidences)


def stands(result) -> bool:
    return lies_flat(result) and (result.mean_confidence or 0) >= STANDS and sure_words(result) >= MIN_STANDING


def page_stands(blocks, mostly_unread: bool) -> bool:
    """``stands`` for a page's finished blocks, its table cells among them: whether it needs no look at its other turns. A
    page with little on it is left as it is unless much of its ink is unread."""
    words = flat = on_end = weight = 0
    for block in blocks:
        seen = block.ocr or {}
        read, confidence = seen.get("words", seen.get("layout_words", 0)), seen.get("mean_confidence", seen.get("layout_confidence"))
        if confidence is not None:
            words += read
            weight += read * confidence
        for line in block.lines or ():
            x0, y0, x1, y1 = line.bbox
            count = len(line.text.split())
            on_end += count if count > 1 and y1 - y0 > UPRIGHT_LINE * (x1 - x0) else 0
            flat += count
    if words < MIN_STANDING:
        return not mostly_unread
    return 2 * on_end < max(flat, 1) and weight >= STANDS * words


def turned(image, degrees: int):
    """The image turned by a quarter, half or three-quarter turn counter-clockwise, without resampling."""
    from PIL import Image

    return image.transpose({90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180,
                            270: Image.Transpose.ROTATE_270}[degrees])


def _spread(ink, axis: int):
    """The ink and the pixels next to it along one axis."""
    import numpy as np

    out = np.array(ink)
    rows, wide = (out, ink) if axis == 0 else (out.T, ink.T)
    rows[1:] |= wide[:-1]
    rows[:-1] |= wide[1:]
    return out


def _unbroken(ink):
    """The pixels of the runs along the rows that are ``LOOK_RULE`` long or longer without a gap."""
    import numpy as np

    height, width = ink.shape
    edges = np.zeros((height, width + 1), dtype=np.int8)
    edges[:, :-1] = ink
    edges[:, 1:] -= ink.astype(np.int8)
    (row, start), (_, end) = np.nonzero(edges == 1), np.nonzero(edges == -1)
    long = end - start >= LOOK_RULE
    held = np.zeros((height, width + 1), dtype=np.int32)
    held[row[long], start[long]] = 1
    held[row[long], end[long]] -= 1
    return np.cumsum(held, axis=1)[:, :-1] > 0


def _look(gray):
    """The page's writing at ``LOOK_EDGE``: ink by its contrast with the paper around it, so that shade counts for nothing,
    without the outer margin and without drawn lines. On a page on its side the borders between a table's columns, or the
    ruling a note was written across, run across it and would outweigh the writing."""
    import numpy as np
    from PIL import Image, ImageFilter

    scale = min(1, LOOK_EDGE / max(gray.size))
    view = gray.resize(tuple(max(1, round(side * scale)) for side in gray.size), Image.Resampling.BOX)
    paper = np.asarray(view.filter(ImageFilter.MaxFilter(7)), dtype=np.int16)
    ink = paper - np.asarray(view) >= LOOK_CONTRAST
    top, left = (side // LOOK_MARGIN + 1 for side in ink.shape)
    ink[:top] = ink[-top:] = ink[:, :left] = ink[:, -left:] = False
    # A drawn line is seldom quite level: it may step to the next row, which the spreading bridges.
    level, upright = _unbroken(_spread(ink, 0)), _unbroken(_spread(ink, 1).T).T
    return ink & ~_spread(level, 0) & ~_spread(upright, 1)


def _sharpest(along, across, length: int, width: int, slopes) -> float:
    """How sharply a tile's ink rises and falls from line to line, at the tilt where it does so most."""
    import numpy as np

    return max(float(np.square(np.diff(np.bincount(np.rint(along + (across - width / 2) * slope).astype(int) + width,
                                                   minlength=length + 2 * width) / width)).sum()) for slope in slopes) / length


def _in_runs(ink) -> float:
    """The share of the ink that lies in long runs along the rows, its short gaps closed."""
    import numpy as np

    held = 0
    for row in ink:
        at = np.flatnonzero(row)
        if at.size:
            cuts = np.flatnonzero(np.diff(at) > LOOK_GAP)
            first, last = np.r_[0, cuts + 1], np.r_[cuts, at.size - 1]
            held += int((last - first + 1)[at[last] - at[first] >= LOOK_RUN - 1].sum())
    return held / max(int(ink.sum()), 1)


def lines_run_across(gray) -> bool:
    """Whether the page's lines, written or printed, clearly run across it rather than up and down it, by a cheap look at
    its ink (a fraction of a second). Two signs are weighed together: how much sharper its rows of ink are than its columns,
    and how much more of its ink lies in long runs along the rows than along the columns. The first has to hold by itself too:
    the words of a list start at one edge, which on a page on its side is a long run along the rows. False when it cannot
    tell. A page and the same page on its side never both pass. It does not tell a page from one on its head, nor one
    quarter turn from the other."""
    import numpy as np

    ink = _look(gray)
    if not ink.any():
        return False
    height, width = ink.shape[0] // LOOK_TILES, ink.shape[1] // LOOK_TILES
    slopes, seen = np.tan(np.radians(LOOK_TILTS)), []
    for top in range(0, LOOK_TILES * height, max(height, 1)):
        for left in range(0, LOOK_TILES * width, max(width, 1)):
            ys, xs = np.nonzero(ink[top:top + height, left:left + width])
            if ys.size and ys.size >= LOOK_INK * height * width:
                seen.append(np.log((_sharpest(ys, xs, height, width, slopes) + 1e-9)
                                   / (_sharpest(xs, ys, width, height, slopes) + 1e-9)))
    runs = np.log((_in_runs(ink) + .01) / (_in_runs(ink.T) + .01))
    rows = np.median(seen) if seen else 0
    return bool(rows > LOOK_SHARP and rows + runs > LOOK_SURE)


def sides_ruled_out(image) -> bool:
    """Whether the page is surely not on its side, so that its two quarter turns need not be read. Never of a line or two cut out
    of a page: on its side, the letters themselves can look like lines."""
    if min(image.size) < STRIP * max(image.size):
        return False
    gray = image.convert("L")
    return _inked_tiles(gray) >= STRIP_TILES and lines_run_across(gray)


def _inked_tiles(gray) -> int:
    """How many of the tiles that ``lines_run_across`` looks at have enough ink to be looked at."""
    ink = _look(gray)
    height, width = ink.shape[0] // LOOK_TILES, ink.shape[1] // LOOK_TILES
    tiles = ink[:LOOK_TILES * height, :LOOK_TILES * width].reshape(LOOK_TILES, height, LOOK_TILES, width).sum(axis=(1, 3))
    return int((tiles >= max(LOOK_INK * height * width, 1)).sum())


def _seen_to_stand(image, result, components: dict[str, str] | None) -> bool:
    """Whether the longest flat lines of a reading stand on their feet by their shapes, whatever their words read as."""
    from heocr.ocr import wayup

    boxes = [line.bbox for line in result.lines if len(line.confidences) > 1 and not _on_end(line)
             and line.bbox[3] - line.bbox[1] >= SEEN_HEIGHT]
    longest = sorted(boxes, key=lambda box: box[0] - box[2])[:SEEN_LINES]
    return wayup.vote([image.crop(tuple(round(v) for v in box)) for box in longest], components=components) == 1


def best_turn(engine, image, dpi: int, stop=lambda: False, first=None, *, components: dict[str, str] | None = None,
              skip_sides: bool = False):
    """``(degrees, image, result)``: the reading the page should be taken in. ``degrees`` is 0, with the page's own
    image and reading, unless a turn reads far better. ``first`` is the page's reading as it stands, when there is one
    already. None when the page cannot be read as it stands. ``components`` takes the name of the classifier, when it is asked.
    ``skip_sides``: only the half turn is tried on a page whose lines are seen to run across it (``sides_ruled_out``)."""
    if first is None:
        engine.hebrew_page = None
        try:
            first = engine.recognize(image, dpi=dpi)
        except OcrUnavailable:
            return None
    if stands(first):
        return 0, image, first
    best = None
    for degrees in (180,) if skip_sides and sides_ruled_out(image) else TURNS:
        if stop():
            break
        candidate = turned(image, degrees)
        engine.hebrew_page = None  # each reading says for itself whether the page is Hebrew
        try:
            result = engine.recognize(candidate, dpi=dpi)
        except OcrUnavailable:
            continue
        if best is None or sure_words(result) > sure_words(best[2]):
            best = degrees, candidate, result
    if (best is not None and lies_flat(best[2]) and sure_words(best[2]) >= MIN_TAKEN
            and sure_words(best[2]) >= TIMES * max(sure_words(first), 1)
            and ((best[2].mean_confidence or 0) >= TAKEN or _seen_to_stand(best[1], best[2], components))):
        return best
    return 0, image, first


def box_before_turn(box, degrees: int, size: tuple[float, float]) -> list[float]:
    """A box read on the turned image, in the coordinates of the image before it was turned, whose ``size`` is
    ``(width, height)`` in the same units."""
    x0, y0, x1, y1 = box
    width, height = size
    if degrees == 90:
        return [width - y1, x0, width - y0, x1]
    if degrees == 180:
        return [width - x1, height - y1, width - x0, height - y0]
    return [y0, height - x1, y1, height - x0]
