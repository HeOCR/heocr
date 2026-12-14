"""Tables on scanned pages found by a small page detector (optional: ``ocr_scan_tables``).

The detector (``models_data/scan_tables.onnx``, heocr-scan-table-detector v0.1) sees the whole upright page,
grey and scaled down to 384 × 512, and gives a box for each physical table on it. Its frame may be open and its
rules partial or missing, which the ruling-based searches need. The grid inside a box is made from the words the
page OCR already read: columns from the vertical rules in the box or else from the gaps no word crosses, rows from
the horizontal rules in the box or else from the gaps between the bands of text. Nothing is read twice.
"""

from __future__ import annotations

import hashlib
import os
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import median

from heocr.pdf.ocrrows import Piece, TableRows

SHA256 = "9e618729432661749d0e1d951317108903818cc25bc32eaab389d1866db517cd"  # scan_tables.onnx, v0.1
PATH = os.environ.get("HEOCR_SCAN_TABLES", str(Path(__file__).resolve().parent.parent / "models_data" / "scan_tables.onnx"))
NAME = "heocr-scan-table-detector-v0.1"

WIDTH, HEIGHT, STRIDE = 384, 512, 16  # the model's page, and the step of its grid of centres
SCORE = 0.25  # a centre of a table at least this sure
NMS = 0.45  # boxes overlapping more than this (IoU) are one table
MOST = 12  # tables on a page
SMALLEST = (0.05, 0.03)  # shares of the page's width and height a table box has at least
MARGIN = 0.6  # word heights: a word this close outside a box still counts as in it
LINE_INSIDE = 0.5  # share of a line's words in the box for the line to be the table's
RULE_ACROSS = 0.6  # share of the box's width (height) a horizontal (vertical) rule covers to divide rows (columns)
COLUMN_GAP = 1.0  # word heights: a gap no word crosses, this wide at least, is between two columns
COLUMN_GAP_PT = 6.0  # ... and at least this wide in points
ROW_GAP = 0.8  # word heights: an empty band this tall between texts is between two rows (no horizontal rules)
MOST_COLUMNS = 8
MISSING_RULE = 1.7  # a stretch between rules this many usual rows tall is missing a rule
FILLED = 0.4  # share of the cells that hold text, at least
REPLACES = 0.5  # an unruled table found by the word rows, this share of it inside a box, gives way to the box's table


@lru_cache(maxsize=2)
def _session(path: str):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def available() -> bool:
    path = Path(PATH)
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256


@dataclass(frozen=True)
class Letterbox:
    """Where the page sits on the model's white 384 × 512 canvas."""

    width: int
    height: int
    new_width: int
    new_height: int
    x: int
    y: int

    def to_page(self, box):
        sx, sy = self.width / self.new_width, self.height / self.new_height
        x0, y0, x1, y1 = (box[0] * WIDTH - self.x) * sx, (box[1] * HEIGHT - self.y) * sy, \
            (box[2] * WIDTH - self.x) * sx, (box[3] * HEIGHT - self.y) * sy
        return [min(max(x0, 0), self.width), min(max(y0, 0), self.height),
                min(max(x1, 0), self.width), min(max(y1, 0), self.height)]


def page_tensor(image):
    """The page as the model takes it: ink in [0, 1] on a white canvas, and where it was put."""
    import numpy as np
    from PIL import Image

    gray = image.convert("L")
    w, h = gray.size
    scale = min(WIDTH / w, HEIGHT / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (WIDTH - nw) // 2, (HEIGHT - nh) // 2
    canvas = np.zeros((1, 1, HEIGHT, WIDTH), dtype=np.float32)
    canvas[0, 0, y:y + nh, x:x + nw] = (255 - np.asarray(gray.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32)) / 255
    return canvas, Letterbox(w, h, nw, nh, x, y)


def _iou(a, b) -> float:
    i = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def detect(image) -> list[tuple[float, list[float]]]:
    """The tables on an upright page image: (score, box in its pixels), surest first."""
    import numpy as np

    ink, place = page_tensor(image)
    heat, ltrb = _session(PATH).run(["center_logits", "box_ltrb"],
                                    {"page_ink": ink, "pair_features": np.zeros((1, 84), dtype=np.float32)})
    rows, cols = HEIGHT // STRIDE, WIDTH // STRIDE
    scores = 1 / (1 + np.exp(-np.clip(heat[0].reshape(rows, cols), -40, 40)))
    padded = np.pad(scores, 1, constant_values=-1)
    peak = scores >= np.maximum.reduce([padded[dy:dy + rows, dx:dx + cols] for dy in range(3) for dx in range(3)])
    ys, xs = np.nonzero(peak & (scores >= SCORE))
    order = np.argsort(-scores[ys, xs], kind="stable")[:128]
    kept: list[tuple[float, list[float]]] = []
    for y, x in zip(ys[order], xs[order]):
        cx, cy = (x + 0.5) / cols, (y + 0.5) / rows
        left, top, right, bottom = ltrb[0][:, y, x]
        box = place.to_page([cx - left, cy - top, cx + right, cy + bottom])
        if box[2] - box[0] < SMALLEST[0] * place.width or box[3] - box[1] < SMALLEST[1] * place.height:
            continue
        if all(_iou(box, other) <= NMS for _, other in kept):
            kept.append((float(scores[y, x]), box))
            if len(kept) == MOST:
                break
    return kept


def _gaps(spans, least):
    """Middles of the gaps no span crosses, at least ``least`` wide."""
    spans = sorted(spans)
    cuts, reach = [], spans[0][1]
    for start, end in spans[1:]:
        if start - reach >= least:
            cuts.append((reach + start) / 2)
        reach = max(reach, end)
    return cuts




def _merge(cuts, closer):
    """Sorted cuts, those closer than ``closer`` to the one before them dropped."""
    out = []
    for cut in sorted(cuts):
        if not out or cut - out[-1] > closer:
            out.append(cut)
    return out


def _open_columns(spans, least, box):
    """Middles of the vertical strips at least ``least`` wide that no word crosses."""
    import numpy as np

    left, right = int(box[0]), int(box[2]) + 1
    if right - left < 2 or not spans:
        return []
    cover = np.zeros(right - left, dtype=np.int32)
    for x0, x1 in spans:
        cover[max(int(x0) - left, 0):max(int(x1) - left + 1, 0)] += 1
    first, last = min(int(x0) for x0, _ in spans) - left, max(int(x1) for _, x1 in spans) - left
    open_ = cover == 0
    cuts, start = [], None
    for x in range(max(first, 0), min(last, len(cover) - 1) + 1):
        if open_[x] and start is None:
            start = x
        elif not open_[x] and start is not None:
            if x - start >= least:
                cuts.append(left + (start + x) / 2)
            start = None
    return cuts


PROSE_FILL = 0.75  # share of its column's width a line of running text spans ...
PROSE_WORDS = 4  # ... with at least this many words
PROSE_SHARE = 0.6  # two columns whose cells are mostly such lines are text in two columns, not a table


def _prose(grid, lefts, rights) -> bool:
    """Two columns of running text: in each, most cells hold long lines that nearly fill the column."""
    for c in range(2):
        width = rights[c] - lefts[c]
        cells = [row[c] for row in grid if row[c]]
        long = sum(1 for cell in cells
                   if max(p.bbox[2] for p in cell) - min(p.bbox[0] for p in cell) >= PROSE_FILL * width
                   and sum(len(p.words) for p in cell) >= PROSE_WORDS)
        if not cells or long < PROSE_SHARE * len(cells):
            return False
    return True


def build(lines, box, scale: float, rtl: bool, rulings=((), ())) -> TableRows | None:
    """The table in ``box`` (pixels) made of the OCR ``lines`` in it, or None."""
    words = [w for line in lines for w in line.words]
    if not words:
        return None
    height = median(w.bbox[3] - w.bbox[1] for w in words)
    margin = MARGIN * height
    x0, y0, x1, y1 = box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin

    def inside(word):
        cx, cy = (word.bbox[0] + word.bbox[2]) / 2, (word.bbox[1] + word.bbox[3]) / 2
        return x0 <= cx <= x1 and y0 <= cy <= y1

    taken = [line for line in lines if line.words and sum(map(inside, line.words)) >= LINE_INSIDE * len(line.words)]
    words = [w for line in taken for w in line.words]
    if len(words) < 4:
        return None
    height = median(w.bbox[3] - w.bbox[1] for w in words)
    horizontal, vertical = rulings
    width_px, height_px = box[2] - box[0], box[3] - box[1]

    least = max(COLUMN_GAP * height, COLUMN_GAP_PT * scale)
    ruled = [r.pos * scale for r in vertical
             if box[0] + height < r.pos * scale < box[2] - height and (r.end - r.start) * scale >= RULE_ACROSS * height_px]
    top_band = min(w.bbox[3] for w in words)
    body = [w for w in words if (w.bbox[1] + w.bbox[3]) / 2 > top_band] or words
    seams = _merge(ruled + _open_columns([(w.bbox[0], w.bbox[2]) for w in body], least, box), 3 * height)
    if not 1 <= len(seams) <= MOST_COLUMNS - 1:
        return None

    rules = [r.pos * scale for r in horizontal
             if box[1] + height < r.pos * scale < box[3] - height and (r.end - r.start) * scale >= RULE_ACROSS * width_px]
    gaps = _gaps([(w.bbox[1], w.bbox[3]) for w in words], ROW_GAP * height)
    # Rules divide rows where they are; where a rule is broken or missing (a stretch between rules much taller than
    # the usual row), the text's own gaps still do. Within a ruled row, a gap is between two lines of one cell.
    if len(rules) >= 2:
        stops = [y0] + sorted(rules) + [y1]
        usual = median(b - a for a, b in zip(stops, stops[1:]))
        gaps = [g for g in gaps if any(a < g < b and b - a > MISSING_RULE * usual for a, b in zip(stops, stops[1:]))]
    bounds = _merge(rules + gaps, height)
    edges = [y0] + bounds + [y1]

    grid: list[list[dict]] = [[{} for _ in range(len(seams) + 1)] for _ in range(len(edges) - 1)]
    for line in taken:
        for word in line.words:
            cx, cy = (word.bbox[0] + word.bbox[2]) / 2, (word.bbox[1] + word.bbox[3]) / 2
            r = min(max(bisect_right(edges, cy) - 1, 0), len(grid) - 1)
            grid[r][bisect_right(seams, cx)].setdefault(id(line), Piece(line, [])).words.append(word)
    grid = [[sorted(cell.values(), key=lambda p: p.bbox[1]) for cell in row] for row in grid]
    grid = [row for row in grid if any(row)]
    if len(grid) < 2:
        return None
    filled = sum(bool(cell) for row in grid for cell in row)
    if filled < FILLED * len(grid) * len(grid[0]):
        return None
    lefts = [box[0]] + seams
    rights = seams + [box[2]]
    if len(seams) == 1 and _prose(grid, lefts, rights):
        return None
    boxes = []
    row_edges = [min(p.bbox[1] for cell in row for p in cell) for row in grid] + [box[3]]
    for r, row in enumerate(grid):
        top, bottom = max(box[1], row_edges[r] - margin / 2), row_edges[r + 1] - margin / 2 if r + 1 < len(grid) else box[3]
        boxes.append([[lefts[c], top, rights[c], bottom] for c in range(len(row))])
    if rtl:
        grid = [row[::-1] for row in grid]
        boxes = [row[::-1] for row in boxes]
    return TableRows(grid, taken, horizontal_rules=len(rules) >= 2, cell_boxes=boxes)


def turned_box(box, size, degrees: float) -> list[float]:
    """The box of a page image, ``size`` (w, h), after the image is turned ``degrees`` (``Image.rotate``: about its
    centre, anticlockwise, same size): the upright box around its turned corners."""
    import math

    cx, cy = size[0] / 2, size[1] / 2
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    corners = [(cx + (x - cx) * c + (y - cy) * s, cy - (x - cx) * s + (y - cy) * c)
               for x in (box[0], box[2]) for y in (box[1], box[3])]
    xs, ys = [p[0] for p in corners], [p[1] for p in corners]
    return [max(min(xs), 0), max(min(ys), 0), min(max(xs), size[0]), min(max(ys), size[1])]


def page_boxes(image, unturned=None, degrees: float = 0.0) -> list[tuple[float, list[float]]]:
    """The detector's tables on the upright page ``image`` (score, box in its pixels). A page the reader straightened
    by ``degrees`` is shown to the detector as it was scanned (``unturned``): it learned on scans as they come."""
    if unturned is not None and degrees:
        return [(s, turned_box(b, unturned.size, degrees)) for s, b in detect(unturned)]
    return detect(image)


PART = 0.9  # share of a ruled grid inside a table box ...
NARROWER = 0.75  # ... that is at most this share of the box's width: the grid is the inner part of an open-framed table


def part_of(grid_box, boxes, scale: float) -> bool:
    """A ruled grid (points) that is only the inner part of a table box: its frame is open, so the closed grid holds
    only some of the table's columns."""
    g = [v * scale for v in grid_box]
    area = (g[2] - g[0]) * (g[3] - g[1])
    for _, b in boxes:
        i = max(0.0, min(g[2], b[2]) - max(g[0], b[0])) * max(0.0, min(g[3], b[3]) - max(g[1], b[1]))
        if area > 0 and i >= PART * area and g[2] - g[0] <= NARROWER * (b[2] - b[0]):
            return True
    return False


def find(image, lines, scale: float, rtl: bool, unruled: list[TableRows], ruled_boxes, boxes) -> tuple[list[TableRows], list[float]] | None:
    """The page's unruled tables with the detector's tables (``boxes``, from ``page_boxes``) put in: those it finds in
    place of the unruled ones they cover. ``ruled_boxes`` (points) are the ruled grids kept; a box on one is left to
    it. Returns the tables and the scores of those found, or None when it found none."""
    from heocr.pdf.ocrtables import image_rulings

    found = [(s, b) for s, b in boxes
             if not any(_iou(b, [v * scale for v in g]) > 0.3 or _covers([v * scale for v in g], b) for g in ruled_boxes)]
    if not found:
        return None
    rulings = image_rulings(image, scale)
    kept, scores = [], []
    used: set[int] = set()
    for score, box in found:
        table = build([line for line in lines if id(line) not in used], box, scale, rtl, rulings)
        if table is None:
            continue
        table.detector_score = round(score, 3)
        table.detector_box = list(box)
        used.update(id(line) for line in table.lines)
        kept.append(table)
        scores.append(score)
    if not kept:
        return None
    rest = [table for table in unruled if not any(id(line) in used for line in table.lines)]
    return rest + kept, scores


BINS = 24  # columns of a table's ink profile, for the link head


def _profile(ink, box, tail: bool):
    """The ink of a band of a table box (the model's canvas, box in its shares), across in ``BINS`` columns: the
    bottom of the box (``tail``) or its top."""
    import numpy as np

    x0, y0, x1, y1 = box[0] * WIDTH, box[1] * HEIGHT, box[2] * WIDTH, box[3] * HEIGHT
    x0, x1 = max(0, int(x0)), min(WIDTH, int(np.ceil(x1)))
    y0, y1 = max(0, int(y0)), min(HEIGHT, int(np.ceil(y1)))
    if x1 - x0 < BINS or y1 - y0 < 8:
        return np.zeros(BINS, dtype=np.float32)
    band = y1 - y0
    a, b = (0.63, 0.96) if tail else (0.04, 0.37)
    column = ink[0, 0, y0 + int(a * band):y0 + int(b * band), x0:x1].mean(axis=0)
    return np.asarray([part.mean() for part in np.array_split(column, BINS)], dtype=np.float32)


def _on_canvas(place: Letterbox, box):
    sx, sy = place.new_width / place.width, place.new_height / place.height
    return [(box[0] * sx + place.x) / WIDTH, (box[1] * sy + place.y) / HEIGHT,
            (box[2] * sx + place.x) / WIDTH, (box[3] * sy + place.y) / HEIGHT]


def link_features(before, after):
    """The link head's input for a table at the foot of one page and one at the head of the next: each is
    (ink, place, box in the upright page's pixels), as ``page_tensor`` gives ink and place."""
    import numpy as np

    (ink_a, place_a, box_a), (ink_b, place_b, box_b) = before, after
    a = np.asarray(box_a, dtype=np.float32) / ([place_a.width, place_a.height] * 2)
    b = np.asarray(box_b, dtype=np.float32) / ([place_b.width, place_b.height] * 2)
    x, y = _profile(ink_a, _on_canvas(place_a, box_a), True), _profile(ink_b, _on_canvas(place_b, box_b), False)
    differences = [abs(a[0] - b[0]), abs(a[2] - b[2]), abs((a[2] - a[0]) - (b[2] - b[0])),
                   abs(place_a.width / place_a.height - place_b.width / place_b.height)]
    return np.concatenate((a, b, np.asarray(differences, dtype=np.float32), x, y, abs(x - y))).astype(np.float32)


def continues(before, after) -> float:
    """The detector's probability that the table ``after`` (head of a page) goes on from ``before`` (foot of the page
    before): a hint, recorded only."""
    import numpy as np

    features = link_features(before, after)[None, :]
    (logit,) = _session(PATH).run(["continuation_logit"], {"page_ink": np.zeros((1, 1, HEIGHT, WIDTH), dtype=np.float32),
                                                          "pair_features": features})
    return float(1 / (1 + np.exp(-np.clip(logit[0, 0], -40, 40))))


def link_hint(doc_last, index: int, image, tables: list[TableRows]):
    """Score the page's top scan table against the last one of the page before (``doc_last``: what this returned for
    it), and return what the next page needs: (index, ink, place, box of the page's lowest scan table) or None."""
    found = [t for t in tables if t.detector_box is not None]
    if not found:
        return None
    ink, place = page_tensor(image)
    if doc_last is not None and doc_last[0] == index - 1:
        top = min(found, key=lambda t: t.detector_box[1])
        top.continues_score = round(continues(doc_last[1:], (ink, place, top.detector_box)), 3)
    bottom = max(found, key=lambda t: t.detector_box[3])
    return index, ink, place, bottom.detector_box


def _covers(outer, inner) -> bool:
    i = max(0.0, min(outer[2], inner[2]) - max(outer[0], inner[0])) * max(0.0, min(outer[3], inner[3]) - max(outer[1], inner[1]))
    return i >= REPLACES * (inner[2] - inner[0]) * (inner[3] - inner[1])
