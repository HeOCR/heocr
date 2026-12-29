"""Tables on scanned pages found by a small page detector (optional: ``ocr_scan_tables``).

The detector (``models_data/scan_tables.onnx``, heocr-scan-table-detector v1.3) sees the whole upright page,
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
from heocr.pdf.scanlinks import LINK_DIM
from heocr.pdf.tall_rows import FIGURES, _is_figure, split_tall_rows, widen_figure_columns

SHA256 = "18c081c0cfd0834b3e9a709f0eccd6e722bb6626fa74e1ea569b4a9b2e16dfaa"  # scan_tables.onnx, v1.3
PATH = os.environ.get("HEOCR_SCAN_TABLES", str(Path(__file__).resolve().parent.parent / "models_data" / "scan_tables.onnx"))
NAME = "heocr-scan-table-detector-v1.3"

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
STRIP = 0.1  # share of a box's height: a ruled grid of one row that is lower than this is only the table's header
TALL_LINES = 6  # a ruled row with this many lines, as many in most of its cells, is a whole body with no rules in it
REPLACES = 0.5  # an unruled table found by the word rows, this share of it inside a box, gives way to the box's table


@lru_cache(maxsize=2)
def _session(path: str):
    from heocr._onnx import runtime

    ort = runtime()
    options = ort.SessionOptions()
    options.log_severity_level = 3  # errors only: its warnings are about the model file, not the document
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
                                    {"page_ink": ink, "pair_features": np.zeros((1, LINK_DIM), dtype=np.float32)})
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


def _dense_columns(grid, lefts, rights):
    """Tight leading can collapse dozens of prose lines into one apparent row.

    Count the individual lines in that case. Only independent lines on both
    sides qualify, never a table row that OCR read across the gutter.
    """
    for c in range(2):
        width = rights[c] - lefts[c]
        lines = [piece for row in grid for piece in row[c]]
        long = sum(len(p.words) == len(p.line.words) and len(p.words) >= PROSE_WORDS
                   and p.bbox[2] - p.bbox[0] >= PROSE_FILL * width for p in lines)
        if long < max(8, PROSE_SHARE * len(lines)):
            return False
    return True


SIDE_BY_SIDE = 3.0  # lines that stand beside other lines in a row without rules, on average: this many are text in columns ...
SIDE_LINES = 12  # ... when the box holds at least this many of them


def _line_count(cell) -> int:
    """How many printed lines a cell holds: pieces at one height are one line."""
    middles = sorted(((p.bbox[1] + p.bbox[3]) / 2, p.bbox[3] - p.bbox[1]) for p in cell)
    return sum(i == 0 or y - middles[i - 1][0] > 0.5 * high for i, (y, high) in enumerate(middles))


def _text_columns(grid) -> bool:
    """Columns of text side by side, whatever the length of their lines: the rows hold many lines in two cells at once.

    A row of a table without rules has one line in each cell, or a name of a few lines beside one figure. So the
    second fullest cell of each row counts.
    """
    beside = [sorted(map(_line_count, row))[-2] for row in grid]
    return sum(beside) >= max(SIDE_LINES, SIDE_BY_SIDE * len(beside))


def _row_place(top: float, bottom: float, low: float, box) -> tuple[float, float]:
    """A row's upper and lower edge, inside the table's box. Words a little outside the box are the table's too
    (``MARGIN``): a row that stands wholly there keeps its own edges, down to ``low``, the foot of its words."""
    inner = max(box[1], top)
    return (inner, bottom) if inner < bottom else (top, max(bottom, low))


def build(lines, box, scale: float, rtl: bool, rulings=((), ()), text_columns: list | None = None) -> TableRows | None:
    """The table in ``box`` (pixels) made of the OCR ``lines`` in it, or None. A box that holds columns of text is
    refused and added to ``text_columns``; without that list it is not looked for."""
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
    if len(seams) == 1 and (_prose(grid, lefts, rights)
                            or (not ruled and not rules and _dense_columns(grid, lefts, rights))):
        return None
    if text_columns is not None and not ruled and len(rules) < 2 and _text_columns(grid):
        text_columns.append(list(box))
        return None
    boxes = []
    row_edges = [min(p.bbox[1] for cell in row for p in cell) for row in grid] + [box[3]]
    for r, row in enumerate(grid):
        low = max(p.bbox[3] for cell in row for p in cell)
        top, bottom = _row_place(row_edges[r] - margin / 2, row_edges[r + 1] - margin / 2 if r + 1 < len(grid) else box[3], low, box)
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


def _enclosed(g, b) -> bool:
    """The proposal encloses a ruled grid. Both boxes are in pixels."""
    return g[2] > g[0] and g[3] > g[1] and _covers(b, g, PART)


def compatible_boxes(boxes, ruled_boxes, scale: float):
    """Keep an independent field grid out of a larger table proposal.

    An open frame can leave just the inner columns closed. Their sides must still span enough
    of the proposed table to count as column rules in build(). If any short field conflicts,
    never remove an inner grid from the OCR mask. Wide grids keep their masks regardless:
    find() can judge the remaining words after OCR without risking the grid's own cells.
    """
    grids = [[v * scale for v in g] for g in ruled_boxes]

    def compatible(b):
        enclosed = [g for g in grids if _enclosed(g, b)]
        if not any(g[2] - g[0] <= NARROWER * (b[2] - b[0]) for g in enclosed):
            return True
        return all(min(g[3], b[3]) - max(g[1], b[1]) >= RULE_ACROSS * (b[3] - b[1]) for g in enclosed)

    return [(score, b) for score, b in boxes if compatible(b)]


def part_of(grid_box, boxes, scale: float) -> bool:
    """A ruled grid (points) that holds only the inner columns of a compatible table box."""
    g = [v * scale for v in grid_box]
    return any(g[2] - g[0] <= NARROWER * (b[2] - b[0]) and _enclosed(g, b) for _, b in boxes)


def around(grid_box, boxes, scale: float) -> bool:
    """Whether one of ``boxes`` encloses a ruled grid (points)."""
    return any(_enclosed([v * scale for v in grid_box], b) for _, b in boxes)


def tall_row(grid, image, scale: float) -> bool:
    """Whether a row of a ruled grid holds the table's body: at least three cells, and half of them, with as many lines."""
    from heocr.pdf.ocrtables import cell_crop, cell_has_ink, cell_lines

    for row in grid.rows:
        cells = [cell for cell in row if not cell["placeholder"]]
        if len(cells) < 3 or max(cell["box"][3] - cell["box"][1] for cell in cells) * scale < TALL_LINES * 2:
            continue
        crops = [cell_crop(image, cell["box"], scale) for cell in cells]
        counts = [cell_lines(crop) for crop in crops if cell_has_ink(crop)]
        if any(sum(abs(n - other) <= max(1, 0.1 * n) for other in counts) >= max(3, len(counts) / 2)
               for n in counts if n >= TALL_LINES):
            return True
    return False


def without_rows(grids, boxes, image, scale: float) -> list:
    """The ruled grids that show no rows of a table the detector found around them: its header alone, or its body as one
    row. Cell by cell they would give a few huge cells, or a header with its figures loose below."""
    found = []
    for grid in grids:
        g = [v * scale for v in grid.bbox]
        around = [b for _, b in boxes if _enclosed(g, b)]
        if around and (len(grid.rows) == 1 and all(g[3] - g[1] < STRIP * (b[3] - b[1]) for b in around)
                       or tall_row(grid, image, scale)):
            found.append(grid)
    return found


def _split(table: TableRows, box, rtl: bool) -> None:
    """Give the lines of a body that came out as one tall row their own rows, and its figures their own columns."""
    rows = [[list(cell) for cell in row] for row in table.rows]
    made = split_tall_rows(rows)

    def figures(first, count, column):
        lines = [[w.text for piece in row[column] for w in piece.words] for row in rows[first : first + count] if column < len(row)]
        words = [text for line in lines for text in line]
        return sum(map(bool, lines)) >= count / 2 and sum(map(_is_figure, words)) >= FIGURES * len(words)

    if not made or not all(any(figures(at, n, c) for c in range(len(rows[at]))) for at, n in made):
        return  # a tall row with no column of figures is a row of paragraphs
    spans, ragged = widen_figure_columns(rows, made, rtl)
    if ragged:
        return
    # The columns' edges lie between the text of neighbours; the rows' at the top of each one's text, as in build().
    width = max(sum(spans.get((r, c), 1) for c in range(len(row))) for r, row in enumerate(rows))
    sides: list[list[float]] = [[] for _ in range(width)]
    for r, row in enumerate(rows):
        at = 0
        for c, cell in enumerate(row):
            if spans.get((r, c), 1) == 1:
                sides[at].extend(x for piece in cell for word in piece.words for x in (word.bbox[0], word.bbox[2]))
            at += spans.get((r, c), 1)
    if not all(sides):
        return
    order = sides[::-1] if rtl else sides
    edges = [box[0], *((max(a) + min(b)) / 2 for a, b in zip(order, order[1:])), box[2]]
    if sorted(edges) != edges:
        return
    rows_top = [min(word.bbox[1] for cell in row for piece in cell for word in piece.words) for row in rows] + [box[3]]
    boxes = []
    for r, row in enumerate(rows):
        at, places = 0, []
        low = max(word.bbox[3] for cell in row for piece in cell for word in piece.words)
        top, bottom = _row_place(rows_top[r], max(rows_top[r], rows_top[r + 1]), low, box)
        for c in range(len(row)):
            k = spans.get((r, c), 1)
            left, right = (width - at - k, width - at) if rtl else (at, at + k)
            places.append([edges[left], top, edges[right], bottom])
            at += k
        boxes.append(places)
    table.rows, table.spans, table.cell_boxes = rows, spans, boxes


def _table_body(table: TableRows) -> bool:
    """Require repeated populated columns outside a closed header or footer.

    A paragraph with item numbers can look like two columns. For two columns
    require multiple words on both sides, so the number alone cannot qualify.
    """
    def record(row):
        cells = [cell for cell in row if cell]
        return len(cells) >= 3 or (len(cells) == 2 and all(sum(len(p.words) for p in cell) >= 2 for cell in cells))

    return sum(record(row) for row in table.rows) >= 2


def find(image, lines, scale: float, rtl: bool, unruled: list[TableRows], ruled_boxes, boxes,
         text_columns: list | None = None) -> tuple[list[TableRows], list[float]] | None:
    """The page's unruled tables with the detector's tables (``boxes``, from ``page_boxes``) put in: those it finds in
    place of the unruled ones they cover. ``ruled_boxes`` (points) are the ruled grids kept; a box on one is left to
    it. Returns the tables and the scores of those found, or None when it found none. ``text_columns`` gets the boxes that
    hold columns of text (``build``)."""
    from heocr.pdf.ocrtables import image_rulings

    grids = [[v * scale for v in g] for g in ruled_boxes]
    found = [(s, b) for s, b in boxes if not any(_iou(b, g) > 0.3 or _covers(g, b) for g in grids)]
    if not found:
        return None
    rulings = image_rulings(image, scale)
    kept, scores = [], []
    used: set[int] = set()
    for score, box in found:
        table = build([line for line in lines if id(line) not in used], box, scale, rtl, rulings, text_columns)
        if table is None:
            continue
        if any(_enclosed(g, box) for g in grids) and not _table_body(table):
            continue
        _split(table, box, rtl)
        table.detector_score = round(score, 3)
        table.detector_box = list(box)
        used.update(id(line) for line in table.lines)
        kept.append(table)
        scores.append(score)
    if not kept:
        return None
    rest = [table for table in unruled if not any(id(line) in used for line in table.lines)]
    return rest + kept, scores


def sign(image, tables: list[TableRows]) -> None:
    """Measure the ink of each scan table near the top or bottom of the page, for the link head
    (``heocr.pdf.scanlinks``), while the page's image is at hand."""
    from heocr.pdf import scanlinks

    for table in tables:
        if table.detector_box is None:
            continue
        box = (_envelope(table.cell_boxes) if table.cell_boxes else table.bbox)
        share = [box[0] / image.width, box[1] / image.height, box[2] / image.width, box[3] / image.height]
        if scanlinks.near_edge(share):
            table.link_signature = scanlinks.signature(image, share)


def _envelope(cell_boxes) -> list[float]:
    boxes = [box for row in cell_boxes for box in row]
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _covers(outer, inner, share: float = REPLACES) -> bool:
    i = max(0.0, min(outer[2], inner[2]) - max(outer[0], inner[0])) * max(0.0, min(outer[3], inner[3]) - max(outer[1], inner[1]))
    return i >= share * (inner[2] - inner[0]) * (inner[3] - inner[1])
