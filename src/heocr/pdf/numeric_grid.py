"""One dense printed numerical table. Abstain unless rows and columns agree."""

from __future__ import annotations

from dataclasses import replace
from math import ceil, floor
import re
from statistics import median

from heocr.pdf.ocrrows import Piece, TableRows

MIN_NUMBERS = 24
MIN_COLUMNS = 3
MIN_ROWS = 6
MAX_WORDS = 6000
MAX_COLUMNS = 48
MAX_ROWS = 170


def _rule_runs(strip, length):
    """Mark pixels in horizontal runs at least length pixels wide."""
    import numpy as np

    # A pixel belongs to a rule if any solid window covers it.
    counts = np.zeros((len(strip), strip.shape[1] + 1), np.int32)
    np.cumsum(strip, axis=1, out=counts[:, 1:])
    solid = counts[:, length:] - counts[:, :-length] == length
    counts.fill(0)
    counts[:, :-length] += solid
    counts[:, length:] -= solid
    np.cumsum(counts, axis=1, out=counts)
    return counts[:, :-1] > 0


def _unrule(image, dpi):
    """Lift long thin rules from an OCR copy only. Limit temporary arrays to strips."""
    import numpy as np
    from PIL import Image, ImageFilter

    gray = np.asarray(image)
    ink = gray < 170
    rules = np.zeros_like(ink)
    length = max(40, round(dpi * .42))
    for source, target in ((ink, rules), (ink.T, rules.T)):
        if source.shape[1] < length:
            continue
        for i in range(0, len(source), 128):
            strip = source[i:i + 128]
            target[i:i + 128] |= _rule_runs(strip, length)
    mask = Image.fromarray(rules.astype("uint8") * 255).filter(ImageFilter.MaxFilter(3))
    clean = image.copy()
    clean.paste(255, mask=mask)
    return clean


def prepare(image, dpi):
    from PIL import Image
    from heocr.ocr.table_turns import projection

    gray = image.convert("L")
    bands = projection(gray)
    angle = bands[0] if bands else 0.
    if abs(angle) < .05:
        angle = 0.
    if angle:
        gray = gray.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
    return gray, _unrule(gray, dpi), angle


def _peaks(values, radius, minimum, limit):
    """Pick the densest supported interval, removing that band before picking the next."""
    import numpy as np

    values = np.sort(values)
    centers = []
    while len(values) >= minimum:
        left = np.searchsorted(values, values - radius)
        right = np.searchsorted(values, values + radius, side="right")
        i = int(np.argmax(right - left))
        if right[i] - left[i] < minimum:
            break
        center = float(np.median(values[left[i]:right[i]]))
        centers.append(center)
        if len(centers) > limit:
            return []
        values = values[np.abs(values - center) > 1.55 * radius]
    return sorted(centers)


def _number(text):
    return bool(text) and sum(c.isdigit() for c in text) >= .48 * len(text)


def _entries(result) -> int:
    """The printed entries: words of text that stand together in a line count once, so long names do not outvote the figures."""
    heights = [word.bbox[3] - word.bbox[1] for line in result.lines for word in line.words if _number(word.text)]
    if not heights:
        return sum(len(line.words) for line in result.lines)
    height, count = median(heights), 0
    for line in result.lines:
        end = None
        for word in sorted(line.words, key=lambda word: word.bbox[0]):
            text = not _number(word.text)
            if not text or end is None or word.bbox[0] - end >= height:
                count += 1
            end = word.bbox[2] if text else None
    return count


def _edges(centers, low, high):
    return [low, *((a + b) / 2 for a, b in zip(centers, centers[1:])), high]


def reconstruct(result, width, *, default_rtl, wordy=False):
    """Return a TableRows and its reading direction. Consume only complete OCR lines. ``wordy`` is for a page known to hold
    a number table: its names may have many words."""
    from bisect import bisect_right

    if any(line.text.strip() and not line.words for line in result.lines):
        return None
    if not MIN_NUMBERS <= sum(len(line.words) for line in result.lines) <= MAX_WORDS:
        return None
    words = [(word, (a + c) / 2, (b + d) / 2, d - b)
             for line in result.lines for word in line.words for a, b, c, d in [word.bbox]]
    numbers = [(x, y, h) for w, x, y, h in words if _number(w.text) and 4 < h < 80
               and w.bbox[2] - w.bbox[0] < width * .3]
    if len(numbers) < max(MIN_NUMBERS, .25 * (_entries(result) if wordy else len(words))):
        return None
    height = median(h for _, _, h in numbers)
    points = [(x, y) for x, y, h in numbers if .4 * height <= h <= 1.9 * height]
    xs = _peaks([x for x, _ in points], 1.35 * height, max(3, round(len(points) ** .5 * .28)), MAX_COLUMNS)
    ys = _peaks([y for _, y in points], .52 * height, 2, MAX_ROWS)
    if len(xs) < MIN_COLUMNS or len(ys) < MIN_ROWS:
        return None

    # A page of dates or a pair of unrelated lists should not replace the layout reader.
    occupied = set()
    for x, y in points:
        col = min(range(len(xs)), key=lambda j: abs(xs[j] - x))
        row = min(range(len(ys)), key=lambda i: abs(ys[i] - y))
        if abs(xs[col] - x) <= 1.65 * height and abs(ys[row] - y) <= .75 * height:
            occupied.add((row, col))
    if len(occupied) < max(.35 * len(xs) * len(ys), .5 * len(points)):
        return None
    if sum(sum((i, j) in occupied for j in range(len(xs))) >= 3 for i in range(len(ys))) < MIN_ROWS:
        return None

    sides = []
    for sign, edge in ((-1, xs[0]), (1, xs[-1])):
        side = [x for w, x, y, _ in words if sign * (x - edge) > 2.2 * height
                and ys[0] - height <= y <= ys[-1] + height and any(c.isalpha() for c in w.text)]
        sides.append(len(side))
        if len(side) >= max(3, .16 * len(ys)):
            xs.append(median(side))
    xs.sort()
    if len(xs) > MAX_COLUMNS:
        return None
    rtl = default_rtl if sides[0] == sides[1] else sides[1] > sides[0]
    # Keep nearby header and subtotal lines. Leave distant titles and notes outside.
    candidates = [y for w, _, y, h in words if ys[0] - 10 * height <= y <= ys[-1] + 5 * height
                  and .4 * height <= h <= 2.1 * height and any(c.isalnum() for c in w.text)]
    rows = [y for y in _peaks(candidates, .51 * height, 1, MAX_ROWS)
            if min(abs(y - v) for v in ys) <= .6 * height
            or sum(len(w.text) for w, _, v, _ in words if abs(v - y) < .56 * height) >= 3]
    if len(rows) < MIN_ROWS:
        return None
    lines = [line for line in result.lines if line.words and
             rows[0] - height <= (line.bbox[1] + line.bbox[3]) / 2 <= rows[-1] + height]
    if not lines:
        return None
    boxes = [word.bbox for line in lines for word in line.words]
    left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
    right, bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
    if not (left <= xs[0] < xs[-1] <= right and top <= rows[0] < rows[-1] <= bottom):
        return None
    xx, yy = _edges(xs, left, right), _edges(rows, top, bottom)
    cell_boxes = [[[a, b, c, d] for a, c in zip(xx, xx[1:])] for b, d in zip(yy, yy[1:])]
    grid = [[[] for _ in xs] for _ in rows]
    xcuts, ycuts = xx[1:-1], yy[1:-1]
    for line in lines:
        for word in line.words:
            a, b, c, d = word.bbox
            row = bisect_right(ycuts, (b + d) / 2)
            col = bisect_right(xcuts, (a + c) / 2)
            cell = grid[row][col]
            if not cell or cell[-1].line is not line:
                cell.append(Piece(line, []))
            cell[-1].words.append(word)
    if rtl:
        for row, bounds in zip(grid, cell_boxes):
            row.reverse()
            bounds.reverse()
    return TableRows(grid, lines, cell_boxes=cell_boxes), rtl


THIN = 0.06  # figure heights: print that is read as a sign is never this thin (a dash can come near it)
NEAR = 0.25  # figure heights around a thin box where the ink is looked at
STROKE = 0.1, 2.5  # figure heights: a dot, a dash or a letter is longer than the first and not the second; a ruling line is longer


def _ruling(text):
    """Whether ``text`` can be what OCR makes of a bit of ruling or dirt: a character or two, or signs only. Not a dash."""
    text = "".join(c for c in text if c.isprintable() and not c.isspace())
    return (len(text) <= 2 or not any(c.isalnum() for c in text)) and bool(text.strip("-\u2010\u2011\u2012\u2013\u2014\u2212_"))


def _on_print(gray, box, height):
    """Whether a stroke of its own, such as a dash or a letter, lies at a thin ``box`` in ``gray``. What OCR read there does
    not tell: it can take a dash for another sign, and give a real word such a box."""
    import numpy as np

    from heocr.handwriting_geometry import _label8

    left, top, right, bottom = floor(box[0]), floor(box[1]), ceil(box[2]), ceil(box[3])
    around, reach = round(3 * height), round(NEAR * height)
    x, y = max(0, left - around), max(0, top - around)
    patch = np.asarray(gray.crop((x, y, min(gray.width, right + around), min(gray.height, bottom + around)))).astype(float)
    at = slice(max(0, top - reach - y), bottom + reach - y), slice(max(0, left - reach - x), right + reach - x)
    if not patch[at].size:
        return True
    paper = np.median(patch)
    for limit in (.7 * paper, (paper + patch[at].min()) / 2):  # the second one for faint print
        labels, _ = _label8(patch < limit)
        near = labels[at]
        for label in np.unique(near[near > 0]):
            ys, xs = np.nonzero(labels == label)
            if STROKE[0] * height < max(np.ptp(xs), np.ptp(ys)) + 1 <= STROKE[1] * height:
                return True
    return False


def without_thin_words(table, gray):
    """The table without the words OCR read in what is left of its ruling lines, and how many those are. The box around such
    a word is as thin as the line. A piece goes only when all its words are like that: beside a real word they stay, for the
    line reader reads the piece as a whole. Rows, columns and lines stay as they are."""
    heights = [w.bbox[3] - w.bbox[1] for row in table.rows for cell in row for piece in cell for w in piece.words if _number(w.text)]
    if not heights:
        return table, 0
    height, dropped, rows = median(heights), 0, []

    def ruling(word):
        x0, y0, x1, y1 = word.bbox
        return min(x1 - x0, y1 - y0) < THIN * height and _ruling(word.text) and not _on_print(gray, word.bbox, height)

    for row in table.rows:
        cells = []
        for cell in row:
            pieces = [piece for piece in cell if not all(map(ruling, piece.words))]
            dropped += sum(len(piece.words) for piece in cell) - sum(len(piece.words) for piece in pieces)
            cells.append(pieces)
        rows.append(cells)
    return (replace(table, rows=rows), dropped) if dropped else (table, 0)


WIDE_COLUMNS = 3  # a printed line in this many columns is a row of the table, or a sentence that crosses them ...
WIDE_WORDS = 6  # ... which has this many words at least
WIDE_GAP = 1.5  # figure heights between two words: wider than a space in a sentence
COUNTED = .4  # of the cells of a list's number column, at least, go on counting from the number above
_ITEM = re.compile(r"\W{0,2}(\d{1,2})\W{0,2}")
TEXT_SHARE = .5  # of such lines with one wide gap at most: two columns of text, not a table


def text_columns(table):
    """Whether a grid was laid over two columns of text with many figures in them, such as lists of parcels.

    Each printed line has one wide gap there, between the columns. A row of a table has more."""
    lines, columns = {}, {}
    for row in table.rows:
        for j, cell in enumerate(row):
            for piece in cell:
                lines[id(piece.line)] = piece.line
                columns.setdefault(id(piece.line), set()).add(j)
    heights = [word.bbox[3] - word.bbox[1] for line in lines.values() for word in line.words if _number(word.text)]
    if not heights:
        return False
    gap, wide, text = WIDE_GAP * median(heights), 0, 0
    for key, line in lines.items():
        if len(columns[key]) < WIDE_COLUMNS:
            continue
        wide += 1
        words = sorted(line.words, key=lambda word: word.bbox[0])
        end, gaps = words[0].bbox[2], 0
        for word in words[1:]:
            gaps += word.bbox[0] - end >= gap
            end = max(end, word.bbox[2])
        text += len(words) >= WIDE_WORDS and gaps <= 1
    return wide >= MIN_ROWS and text >= TEXT_SHARE * wide


def _item_numbers(table, column):
    """The numbers of a list's items in this column, by row; none where the column does not count its rows."""
    texts = [" ".join(piece.text for piece in row[column]) for row in table.rows]
    items = {r: int(found[1]) for r, text in enumerate(texts) if (found := _ITEM.fullmatch(text.strip()))}
    numbers = list(items.values())
    steps = sum(after == before + 1 for before, after in zip(numbers, numbers[1:]))
    return items if steps >= max(MIN_ROWS, COUNTED * sum(any(ch.isalnum() for ch in text) for text in texts)) else {}


def _half(table, first, last):
    """The table's columns from ``first`` up to ``last``, with their own share of its lines, and no empty rows."""
    held = {id(word) for row in table.rows for cell in row[first:last] for piece in cell for word in piece.words}
    lines = {}
    for line in table.lines:
        words = [word for word in line.words if id(word) in held]
        if not words:
            continue
        lines[id(line)] = line
        if len(words) < len(line.words):
            text = {part for word in words for part in word.text.split()}
            readings = [r for r in line.number_readings if text & set(f"{r.get('first')} {r.get('second')}".split())]
            lines[id(line)] = replace(
                line, text=" ".join(word.text for word in words), words=words, confidences=[word.confidence for word in words],
                bbox=[side(word.bbox[k] for word in words) for k, side in enumerate((min, min, max, max))],
                number_readings=readings, numbers_replaced=min(line.numbers_replaced, sum(r.get("used") is not False for r in readings)))
    keep = [r for r, row in enumerate(table.rows) if any(row[first:last])]
    rows = [[[replace(piece, line=lines.get(id(piece.line), piece.line)) for piece in cell] for cell in table.rows[r][first:last]] for r in keep]
    return replace(table, rows=rows, lines=list(lines.values()), cell_boxes=table.cell_boxes and [table.cell_boxes[r][first:last] for r in keep])


def two_lists(table):
    """The two halves of a grid laid over two lists that stand side by side, the first list's first; or the table alone.

    The items of each list are counted (1, 2, 3 ...) in a column of their own. A table can count its rows once, or twice
    with the same numbers."""
    if table.spans or table.rowspans or len({len(row) for row in table.rows}) != 1:
        return [table]  # not a plain grid
    counted = {c: items for c in range(len(table.rows[0])) if (items := _item_numbers(table, c))}
    if len(counted) != 2:
        return [table]
    (first, one), (second, other) = sorted(counted.items())
    both = one.keys() & other.keys()
    if first or second < 2 or 2 * sum(one[r] == other[r] for r in both) > min(len(one), len(other)):
        return [table]
    return [_half(table, 0, second), _half(table, second, len(table.rows[0]))]


def candidate(image):
    """Look for repeated, separated ink tracks before spending OCR calls on a scan.

    Inspect both axes so a sideways sheet can qualify. The check only requests a
    probe. The numeric word, occupancy and ink-coverage guards still decide.
    """
    import numpy as np
    from PIL import Image

    if min(image.size) < 160:
        return False
    gray = image.convert("L")
    gray.thumbnail((1400, 1400), Image.Resampling.BOX)
    ink = np.asarray(gray) < 188
    # Long rulings, stamps and solid fill can also produce regular tracks.
    # Require repeated glyph strokes in both directions before probing OCR.
    for view in (ink, ink.T):
        runs = (view[:, 1:] & ~view[:, :-1]).sum(axis=1)
        if np.count_nonzero(runs >= 12) < 12:
            return False
    step = max(4, round(max(ink.shape) / 180))
    for view in (ink, ink.T):
        h, w = view.shape
        strips = view[:h // step * step].reshape(-1, step, w).sum(axis=1)
        peaks = np.zeros(w, dtype=int)
        count = 0
        for strip in strips:
            x = np.flatnonzero(strip)
            if len(x) < max(16, .025 * w):
                continue
            gaps = np.diff(x) > 10
            start, end = np.r_[x[0], x[1:][gaps]], np.r_[x[:-1][gaps], x[-1]]
            lengths = end - start
            short = (lengths >= 9) & (lengths <= max(.12 * w, 40))
            if short.sum() < 4 or lengths.sum() > .69 * w:
                continue
            peaks[(start[short] + end[short]) // 2] += 1
            count += 1
        if count < 12:
            continue
        # A few isolated marks or a picket of narrow prose lines do not suffice.
        support = np.convolve(peaks, np.ones(21, dtype=int), "same")
        tracks = 0
        while support.max() >= max(4, .27 * count):
            x = support.argmax()
            support[max(0, x - 20):x + 21] = 0
            tracks += 1
        if 4 <= tracks <= 24:
            return True
    return False
