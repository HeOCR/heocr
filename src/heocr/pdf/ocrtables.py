"""Ruled tables on OCR'd pages (D3e).

On a scanned or image page (T4, T5), table rulings are pixels, not paths. They are found in the
rendered image, and the same grid building as D3b (``tables.find_tables``) turns them into
tables. Then **each cell is OCR'd as its own region**, so a table row cannot vanish inside a
whole-page reading, as it did in the comparison that started the package (a row lost, the page
marked fine):

- **Rulings from pixels.** The page image is thresholded at ``INK_LEVEL``. A horizontal ruling
  is a run of dark pixels at least ``MIN_RULE_PT`` long; consecutive rows of such runs (a thick
  or slightly blurred line) are one ruling at their centre. Vertical rulings are the same on
  the transposed image. Runs are found with a regular expression over each row's bytes, so no
  array library is needed. Short breaks (scan noise, a slight skew) are bridged by the
  collinear joining of D3b.
- **The page around the tables** is OCR'd once with the tables painted white, so no cell text
  is read twice.
- **Each cell** is cropped inside its rulings (``CELL_INSET`` keeps the lines out) and checked
  for ink; a cell without ink is empty without an OCR call. A cell whose ink lies in one band
  of rows is one line, OCR'd with ``--psm 7``; otherwise ``--psm 6`` (a block). With stock
  Tesseract, ``--psm 6`` split a single short word in a wide cell into two lines.
- **Nothing silent.** A cell with ink whose OCR came back empty is flagged
  ``ocr_empty_with_ink``. A row where every inked cell came back empty is recorded in
  ``unread`` with its box (``table_row_ink_unread``), and the table is flagged.
- The table is an OCR block (``source: "ocr"``, ``ocr.status: "unverified"``), with the engine's
  provenance and the cells' mean confidence. Its columns follow the document's direction.
"""

from __future__ import annotations

import re

from heocr.ocr.regions import INK_LEVEL, MIN_INK_PIXELS, MIN_INK_SHARE, has_ink, paper_level
from heocr.pdf.tables import MIN_GAP, OPEN_SIDE, SNAP, Rule, Table, _merge, _positions, find_tables

MIN_RULE_PT = 40.0  # a ruling is at least this long (text strokes and underlined words are shorter)
CELL_INSET_PT = 2.0  # crop this far inside the cell's rulings
STROKE_PT = 15.0  # ink on the crop's edge that is longer than this, or than most of the edge, is a line, not a letter
STROKE_SHARE = 0.8
LOW_GAP = 16  # a break in a line at a cell's side is at most the cell's height divided by this
CELL_PSM = 6  # a cell of several lines is a uniform block of text
LINE_PSM = 7  # a cell of one line
LINE_GAP_PX = 3  # white pixel rows that separate two lines of a cell
MIN_CELL_PT = 6.0  # a cell narrower or shorter than this is not OCR'd (a doubled border's sliver)
OPEN_END_PT = 4.0  # raster breaks can leave a divider just short of its horizontal rule
CELL_TEXT_PAGE_EDGE = 1700  # working raster edge used for the isolated line reads
CELL_TEXT_BORDER_PX = 8


def _runs(data: bytes, width: int, height: int, min_len: int) -> list[tuple[int, int, int]]:
    """Runs of dark pixels per row of a 0/255 image: (row, start, end)."""
    pattern = re.compile(rb"\x00{%d,}" % min_len)
    out = []
    for y in range(height):
        row = data[y * width : (y + 1) * width]
        if b"\x00" * min_len not in row:
            continue
        for m in pattern.finditer(row):
            out.append((y, m.start(), m.end()))
    return out


def _lines(runs: list[tuple[int, int, int]]) -> list[tuple[float, float, float]]:
    """Runs in consecutive rows that overlap are one line: (centre row, start, end)."""
    open_: list[list] = []  # [first row, last row, start, end]
    done: list[list] = []
    for y, x0, x1 in runs:
        for group in open_:
            if group[1] >= y - 1 and x0 <= group[3] and x1 >= group[2]:
                group[1] = y
                group[2], group[3] = min(group[2], x0), max(group[3], x1)
                break
        else:
            open_.append([y, y, x0, x1])
        still = []
        for group in open_:
            (still if group[1] >= y - 1 else done).append(group)
        open_ = still
    done.extend(open_)
    return [((g[0] + g[1]) / 2, g[2], g[3]) for g in done]


def _min_rule_pixels(scale: float) -> int:
    return max(int(MIN_RULE_PT * scale), 8)


def image_rulings(image, scale: float, level: int = INK_LEVEL) -> tuple[list[Rule], list[Rule]]:
    """Horizontal and vertical rulings of a rendered page, in points, top-left origin. Pixels darker than ``level`` are ink."""
    gray = image.convert("L")
    binary = gray.point(lambda v: 0 if v < level else 255)
    min_len = _min_rule_pixels(scale)
    w, h = binary.size
    horizontal = [Rule(y / scale, x0 / scale, x1 / scale) for y, x0, x1 in _lines(_runs(binary.tobytes(), w, h, min_len))]
    turned = binary.transpose(method=_TRANSPOSE)
    tw, th = turned.size
    vertical = [Rule(x / scale, y0 / scale, y1 / scale) for x, y0, y1 in _lines(_runs(turned.tobytes(), tw, th, min_len))]
    return _merge(horizontal), _merge(vertical)


try:  # Pillow >= 9.1
    from PIL.Image import Transpose

    _TRANSPOSE = Transpose.TRANSPOSE
except ImportError:  # pragma: no cover
    from PIL import Image as _Image

    _TRANSPOSE = _Image.TRANSPOSE


def _open_sided_rows(horizontal: list[Rule], vertical: list[Rule], tables: list[Table], min_extent: float) -> None:
    """Add a single ruled band with two internal dividers and open outer sides.

    The lower rule gives the outside edges. The dividers must end at that rule, start together,
    and meet a visible upper rule fragment. The inferred cell widths must be comparable.
    """
    for lower in horizontal:
        dividers = sorted(
            (v for v in vertical if lower.start + MIN_CELL_PT < v.pos < lower.end - MIN_CELL_PT
             and abs(v.end - lower.pos) <= OPEN_END_PT and lower.pos - v.start >= min_extent),
            key=lambda v: v.pos,
        )
        if len(dividers) != 2:
            continue
        left, right = dividers
        middle_width = right.pos - left.pos
        if middle_width < MIN_CELL_PT or abs(left.start - right.start) > OPEN_END_PT:
            continue
        outside_widths = (left.pos - lower.start, lower.end - right.pos)
        if not all(0.5 * middle_width <= width <= 2 * middle_width for width in outside_widths):
            continue
        start = (left.start + right.start) / 2
        upper = [h for h in horizontal if abs(h.pos - start) <= OPEN_END_PT
                 and min(h.end, right.pos) - max(h.start, left.pos) >= 0.5 * middle_width]
        if not upper:
            continue
        top = min(upper, key=lambda h: abs(h.pos - start)).pos
        if lower.pos - top < min_extent or any(
            top + OPEN_END_PT < h.pos < lower.pos - OPEN_END_PT and h.start <= left.pos and h.end >= right.pos
            for h in horizontal
        ):
            continue
        box = [lower.start, top, lower.end, lower.pos]
        if any(min(box[2], t.bbox[2]) > max(box[0], t.bbox[0])
               and min(box[3], t.bbox[3]) > max(box[1], t.bbox[1]) for t in tables):
            continue
        xs = [lower.start, left.pos, right.pos, lower.end]
        row = [{"box": [a, top, b, lower.pos], "col": c, "colspan": 1, "rowspan": 1, "placeholder": False}
               for c, (a, b) in enumerate(zip(xs, xs[1:]))]
        tables.append(Table(box, [row], ["table_open_sides_inferred"], xs))


GREY, GREY_SHARE = (40, 215), 0.005  # a black and white scan has hardly any pixel between these levels
THICKER_PX = 3  # each ink pixel reaches to its neighbours: the thin lines of a black and white scan have holes and steps


def tables_in(image, scale: float) -> list[Table]:
    """Ruled tables in a rendered image, with space for a ruling in both directions. A black and white scan breaks fine lines
    every few pixels: where it shows no table, the search is made again with ink that reaches one pixel further."""
    from PIL import ImageFilter

    found = _tables_at(image, scale)
    if not found:
        gray = image.convert("L")
        levels = gray.histogram()
        if sum(levels[GREY[0]:GREY[1]]) <= GREY_SHARE * sum(levels):
            found = _tables_at(gray.filter(ImageFilter.MinFilter(THICKER_PX)), scale)
    if not found:
        found = _faint_tables(image, scale)
    return found


FAINT_RULE_DELTA = 25  # grey levels below the page's own paper that a light ruling reaches, at least
FAINT_DARK_SHARE = 0.08  # of the page, at most, is darker than that level: more is shading or a photo's light, not rulings


def _faint_tables(image, scale: float) -> list[Table]:
    """Ruled tables drawn in light grey: a form's 0.85-0.9 grey rulings stay lighter than ``INK_LEVEL``. They are looked for
    once more at a level set by the page's own paper, only on a page that is mostly clean paper at that level, and with
    the same closed-grid and paper guards as dark rulings."""
    gray = image.convert("L")
    level = paper_level(gray) - FAINT_RULE_DELTA
    if level <= INK_LEVEL:
        return []
    levels = gray.histogram()
    if sum(levels[:level]) > FAINT_DARK_SHARE * sum(levels):
        return []
    rulings = image_rulings(gray, scale, level)
    found = _tables_at(gray, scale, level, rulings)
    if any(_rows_beyond(table, rulings[0]) for table in found):
        found = _whole_faint_tables(gray, scale, level, found)
    return found or _inside_faint_frames(gray, scale, rulings)


def _rows_beyond(table: Table, horizontal: list[Rule]) -> bool:
    """Two rulings or more above the table, or below it, share one of its side edges and at least half its width: rows
    of the same table, whose upright rulings were not found."""
    left, top, right, bottom = table.bbox
    beyond = [rule for rule in horizontal if rule.end - rule.start >= .5 * (right - left)
              and rule.start >= left - OPEN_END_PT and rule.end <= right + OPEN_END_PT
              and (rule.start <= left + OPEN_END_PT or rule.end >= right - OPEN_END_PT)]
    reach = bottom - top
    return (sum(top - reach <= rule.pos < top - MIN_GAP for rule in beyond) >= 2
            or sum(bottom + MIN_GAP < rule.pos <= bottom + reach for rule in beyond) >= 2)


def _whole_faint_tables(gray, scale: float, level: int, found: list[Table]) -> list[Table]:
    """A light upright ruling that leans a little breaks into pieces too short to count, and the table loses the rows
    beside them. With ink that reaches a pixel or two further, half a point, it holds together. A table found that way takes the place of
    the one it contains, if it has more rows and no fewer columns."""
    from PIL import ImageFilter

    reach = max(1, round(.5 * scale))
    wider = _tables_at(gray.filter(ImageFilter.MinFilter(2 * reach + 1)), scale, level)

    def whole(table: Table) -> Table:
        for other in wider:
            if (len(other.rows) > len(table.rows) and max(map(len, other.rows)) >= max(map(len, table.rows))
                    and all(a <= b + OPEN_END_PT for a, b in zip(other.bbox[:2], table.bbox[:2]))
                    and all(a >= b - OPEN_END_PT for a, b in zip(other.bbox[2:], table.bbox[2:]))):
                return other
        return table

    out: list[Table] = []
    for table in map(whole, found):
        if not any(table is other for other in out):
            out.append(table)
    return out


FAINT_INNER_DELTA = 6  # grey levels below the paper that a form's lightest inner rulings reach, at least (seen: 9-13)


def _inside_faint_frames(gray, scale: float, rulings: tuple[list[Rule], list[Rule]]) -> list[Table]:
    """Forms whose cell rulings are lighter still than their frame: the frame is found in ``rulings`` but its rows and
    columns are not. Inside each closed frame, and only there, rulings are looked for at a level close to the paper.
    The frame is the evidence that a table is there; outside it the page is painted paper and nothing is searched."""
    from PIL import Image

    frames = [t for t in find_tables(*rulings, require_closed=True) if not t.rows]
    if not frames:
        return []
    paper = paper_level(gray)
    inside = Image.new("L", gray.size, paper)
    for frame in frames:
        box = [round(v * scale) for v in frame.bbox]
        box = [box[0] - 2, box[1] - 2, box[2] + 3, box[3] + 3]
        inside.paste(gray.crop(box), box[:2])
    return _tables_at(inside, scale, paper - FAINT_INNER_DELTA)


def _tables_at(image, scale: float, level: int = INK_LEVEL, rulings: tuple[list[Rule], list[Rule]] | None = None) -> list[Table]:
    """Closed grids at ``level``; ``rulings`` gives the page's rulings at that level when the caller has adjusted them."""
    # Long strokes can extend beyond their intersections, for example around text or at
    # a photo edge. Their enclosed patch must itself be large enough to support the rulings.
    # A run covers one more pixel than the distance between its first and last pixel centres.
    min_extent = (_min_rule_pixels(scale) - 1) / scale
    horizontal, vertical = rulings or image_rulings(image, scale, level)
    tables = [
        table for table in find_tables(horizontal, vertical, require_closed=True)
        if table.rows and min(table.bbox[2] - table.bbox[0], table.bbox[3] - table.bbox[1]) >= min_extent
    ]
    tables = [_with_open_sides(table, horizontal, vertical) or table for table in tables]
    tables += _broken_outer_rule(horizontal, vertical, tables, min_extent)
    _open_sided_rows(horizontal, vertical, tables, min_extent)
    tables += _short_grids(image, scale, level, horizontal, vertical, tables, min_extent)
    return [table for table in tables if not _grid_continues(table, horizontal, vertical, min_extent) and _on_paper(image, table.bbox, scale)]


SHORT_ROW_PT = 10.0  # a row of a grid shorter than a ruling's least length is this tall, at least


def short_verticals(image, scale, level, window):
    """Short vertical strokes inside a pixel window, in page points."""
    left, upper, _, _ = window
    band = image.crop(window).convert("L")
    binary = band.point(lambda v: 0 if v < level else 255).transpose(method=_TRANSPOSE)
    width, height = binary.size
    short = [Rule((left + x) / scale, (upper + y0) / scale, (upper + y1) / scale)
             for x, y0, y1 in _lines(_runs(binary.tobytes(), width, height, max(int(SHORT_ROW_PT * scale), 4)))]
    return _merge(short)


def _short_grids(image, scale: float, level: int, horizontal: list[Rule], vertical: list[Rule], tables: list[Table],
                 min_extent: float) -> list[Table]:
    """Closed grids shorter than a ruling's least length: a table of one row, or a row of column names and one row. Their
    upright lines are too short to be told from letters' strokes alone, so here an upright line counts only where it
    runs from one long horizontal ruling to the next, both ends on them, and the grid it closes is new and wider than a
    ruling's least length."""
    pairs = [(top, bottom) for top in horizontal for bottom in horizontal
             if SHORT_ROW_PT <= bottom.pos - top.pos < min_extent and min(top.end, bottom.end) - max(top.start, bottom.start) >= min_extent]
    if not pairs:
        return []
    # Only the part of the page these pairs of rulings span is searched.
    left = max(0, int(min(min(top.start, bottom.start) for top, bottom in pairs) * scale) - 2)
    upper = max(0, int(min(top.pos for top, _ in pairs) * scale) - 2 * OPEN_END_PT * scale)
    right = int(max(max(top.end, bottom.end) for top, bottom in pairs) * scale) + 3
    lower = int(max(bottom.pos for _, bottom in pairs) * scale + 2 * OPEN_END_PT * scale) + 1
    short = short_verticals(image, scale, level, (left, int(upper), right, lower))
    closing = [rule for rule in short if rule.end - rule.start < min_extent and any(
        abs(rule.start - top.pos) <= OPEN_END_PT and abs(rule.end - bottom.pos) <= OPEN_END_PT
        and all(line.start - SNAP <= rule.pos <= line.end + SNAP for line in (top, bottom)) for top, bottom in pairs)]
    if not closing:
        return []
    found = []
    for table in find_tables(horizontal, _merge(vertical + closing), require_closed=True):
        left, top, right, bottom = table.bbox
        if not table.rows or bottom - top >= min_extent or right - left < min_extent or any(
                min(right, other.bbox[2]) > max(left, other.bbox[0]) and min(bottom, other.bbox[3]) > max(top, other.bbox[1])
                for other in tables):
            continue
        table.flags.append("table_short_grid")
        found.append(table)
    return found


OPEN_TRACKS = 3  # rulings that run past a grid's outer line, at least, for the cells beyond it to be the table's
OPEN_ROW = 1.2  # times the tallest row of the grid is a row above or below it that has no closing line, at most
OPEN_SHARE = 0.8  # of the rulings across the grid, and of those that run past it, as many end at one place


MOST_INK = 0.6  # of a table's area, at most, is ink: a dark box with white letters looks like a grid of thick lines


def _on_paper(image, box, scale: float) -> bool:
    levels = image.crop([round(v * scale) for v in box]).convert("L").histogram()
    return sum(levels[:INK_LEVEL]) <= MOST_INK * sum(levels)


def _with_open_sides(table: Table, horizontal: list[Rule], vertical: list[Rule]) -> Table | None:
    """The table with the outer column or row that has no closing line of its own: nearly all rulings across the grid run
    past its outer line there, and end together."""
    left, top, right, bottom = table.bbox

    def ends(rules, start, end, cross_start, cross_end):
        """Where the rulings end beyond the grid at its one side and at its other."""
        tracks = [rule for rule in rules if cross_start - SNAP <= rule.pos <= cross_end + SNAP
                  and rule.start <= start + OPEN_END_PT and rule.end >= end - OPEN_END_PT]
        out = []
        for places, outer, sign in (([r.start for r in tracks], start, -1), ([r.end for r in tracks], end, 1)):
            past = sorted(x for x in places if sign * (x - outer) >= OPEN_SIDE)
            middle = past[len(past) // 2] if past else outer
            together = sum(abs(x - middle) <= SNAP for x in past)
            out.append(middle if together >= max(OPEN_TRACKS, OPEN_SHARE * len(tracks)) else None)
        return out

    x0, x1 = ends(horizontal, left, right, top, bottom)
    y0, y1 = ends(vertical, top, bottom, left, right)
    # No line divides what is above or below: only one row's height can be one row.
    tallest = max(cell["box"][3] - cell["box"][1] for row in table.rows for cell in row if cell["box"])
    y0 = y0 if y0 is not None and top - y0 <= OPEN_ROW * tallest else None
    y1 = y1 if y1 is not None and y1 - bottom <= OPEN_ROW * tallest else None
    if x0 is x1 is y0 is y1 is None:
        return None
    box = [left if x0 is None else x0, top if y0 is None else y0, right if x1 is None else x1, bottom if y1 is None else y1]
    added_v = [Rule(x, box[1], box[3]) for x in (x0, x1) if x is not None]
    added_h = [Rule(y, box[0], box[2]) for y in (y0, y1) if y is not None]
    within = [found for found in find_tables(_merge(horizontal + added_h), _merge(vertical + added_v), require_closed=True)
              if found.rows and all(abs(a - b) <= OPEN_END_PT for a, b in zip(found.bbox, box))]
    if len(within) != 1:
        return None
    within[0].flags.append("table_open_sides_closed")
    if y0 is not None:
        within[0].flags.append("table_open_top")
    if y1 is not None:
        within[0].flags.append("table_open_bottom")
    return within[0]


BROKEN_TRACKS = 4  # upright rulings that start (or end) level with each other, at least, along a broken outer rule
BROKEN_DRAWN = 1 / 3  # of a broken outer rule, at least, is drawn


def _rows_cross(horizontal: list[Rule], uprights: list[Rule], places: list[float], drawn: list[Rule]) -> bool:
    """Most rows of the grid run across each column that is open at the outer rule: it is one of the table's columns,
    not the space between two tables that stand side by side."""
    left, right = places[0], places[-1]
    top, bottom = max(rule.start for rule in uprights) + OPEN_END_PT, min(rule.end for rule in uprights) + OPEN_END_PT
    inner = [rule for rule in horizontal if top < rule.pos <= bottom and rule.end > left and rule.start < right]
    rows = _positions([rule.pos for rule in inner if rule.start <= left + OPEN_END_PT or rule.end >= right - OPEN_END_PT])
    if not rows:
        return False
    for a, b in zip(places, places[1:]):
        middle = (a + b) / 2
        if not any(rule.start <= middle <= rule.end for rule in drawn):
            crossed = sum(any(abs(rule.pos - y) <= MIN_GAP and rule.start <= middle <= rule.end for rule in inner) for y in rows)
            if crossed * 2 <= len(rows):
                return False
    return True


def _broken_outer_rule(horizontal: list[Rule], vertical: list[Rule], tables: list[Table], min_extent: float) -> list[Table]:
    """Grids whose top or bottom rule is drawn over some of their columns only, as where a page break cuts a row and the
    program that made the page leaves a cell open there. All the grid's upright rulings must start (or end) level with
    the part that is drawn. The grid must be closed once the rule is completed, and new to the page."""
    added = []
    for end_of in (lambda rule: rule.start, lambda rule: rule.end):
        rest = sorted(vertical, key=end_of)
        while rest:
            level = [rule for rule in rest if end_of(rule) - end_of(rest[0]) <= OPEN_END_PT]
            rest = rest[len(level):]
            if len(level) < BROKEN_TRACKS:
                continue
            places = sorted(rule.pos for rule in level)
            left, right = places[0], places[-1]
            at = sorted(map(end_of, level))[len(level) // 2]
            drawn = [rule for rule in horizontal if abs(rule.pos - at) <= OPEN_END_PT
                     and rule.start >= left - OPEN_END_PT and rule.end <= right + OPEN_END_PT]
            share = sum(rule.end - rule.start for rule in drawn) / max(right - left, 1)
            # Each drawn part runs from one upright ruling to another: it is cells' own edge, not a stroke nearby.
            if (share >= BROKEN_DRAWN and all(min(abs(x - place) for place in places) <= OPEN_END_PT
                                              for rule in drawn for x in (rule.start, rule.end))
                    and _rows_cross(horizontal, level, places, drawn)):
                added.append(Rule(sum(rule.pos for rule in drawn) / len(drawn), left, right))
    if not added:
        return []
    found = []
    for table in find_tables(_merge(horizontal + added), vertical, require_closed=True):
        left, top, right, bottom = table.bbox
        if table.rows and min(right - left, bottom - top) >= min_extent and not any(
                min(right, other.bbox[2]) > max(left, other.bbox[0]) and min(bottom, other.bbox[3]) > max(top, other.bbox[1])
                for other in tables):
            table.flags.append("table_open_sides_closed")
            found.append(table)
    return found


def _grid_continues(table: Table, horizontal: list[Rule], vertical: list[Rule], min_extent: float) -> bool:
    """Keep an incomplete grid on the page when parallel rules continue beyond its closed patch."""
    if "table_open_sides_inferred" in table.flags:
        return False  # its validated dividers terminate at the lower border
    left, top, right, bottom = table.bbox

    def extends(rules, cross_start, cross_end, start, end):
        # A single overshooting stroke is normal. Two full tracks on the same side
        # leave room for another row or column that the closed grid did not include.
        tracks = [rule for rule in rules if cross_start <= rule.pos <= cross_end
                  and rule.start <= start + OPEN_END_PT and rule.end >= end - OPEN_END_PT]
        return (sum(rule.start <= start - min_extent for rule in tracks) >= 2
                or sum(rule.end >= end + min_extent for rule in tracks) >= 2)

    return extends(vertical, left, right, top, bottom) or extends(horizontal, top, bottom, left, right)


def cell_crop(image, box, scale: float, whole: bool = False):
    """The cell's image inside its rulings, or None when the cell is too small to read."""
    window = cell_window(image, box, scale, whole)
    return image.crop(window) if window else None


def cell_window(image, box, scale: float, whole: bool = False):
    """Pixel window for the inset crop inside a cell's rulings; ``whole``: widened to the end of the letters it would cut."""
    x0, y0, x1, y1 = box
    if x1 - x0 < MIN_CELL_PT or y1 - y0 < MIN_CELL_PT:
        return None
    inset = CELL_INSET_PT
    left, top = int((x0 + inset) * scale), int((y0 + inset) * scale)
    right, bottom = int((x1 - inset) * scale), int((y1 - inset) * scale)
    w, h = image.size
    left, top, right, bottom = max(0, left), max(0, top), min(w, right), min(h, bottom)
    if right - left < 4 or bottom - top < 4:
        return None
    if whole:
        from PIL import Image

        # Each strip from the crop's edge row out to the cell's side, turned so that its rows lead outwards.
        # ``back`` is the same strip the other way: a stroke that is long there is a line the crop already holds.
        flip, mirror, turn = Image.Transpose.FLIP_TOP_BOTTOM, Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.TRANSPOSE
        far = round(STROKE_PT * scale)
        # The cell's own sides: a stroke is followed no further, or a figure cut in a low row goes on in the row beside it.
        x_min, y_min, x_max, y_max = max(0, int(x0 * scale)), max(0, int(y0 * scale)), min(w, int(x1 * scale)), min(h, int(y1 * scale))
        # A little more than the crop at the two ends, so that a line along the crop's corner is seen whole.
        x_from, x_to = max(0, left - far // 6), min(w, right + far // 6)
        level = left - x_from, right - x_from
        up = _cut_strokes(_dark_rows(image, (x_from, y_min, x_to, top + 1), flip),
                          _dark_rows(image, (x_from, top, x_to, min(y_max, top + far))), level, far, bottom - top)
        down = _cut_strokes(_dark_rows(image, (x_from, bottom - 1, x_to, y_max)),
                            _dark_rows(image, (x_from, max(y_min, bottom - far), x_to, bottom), flip), level, far, bottom - top)
        # The sides after that: in a low row the plain crop is lower than a figure, which then looks as long as a line.
        top, bottom = top - up, bottom + down
        y_from, y_to = max(0, top - far // 6), min(h, bottom + far // 6)
        upright = top - y_from, bottom - y_from
        out = _cut_strokes(_dark_rows(image, (x_min, y_from, left + 1, y_to), mirror, turn),
                           _dark_rows(image, (left, y_from, min(x_max, left + far), y_to), turn), upright, far, right - left, y_max - y_min)
        right += _cut_strokes(_dark_rows(image, (right - 1, y_from, x_max, y_to), turn),
                              _dark_rows(image, (max(x_min, right - far), y_from, right, y_to), mirror, turn), upright, far, right - left, y_max - y_min)
        left -= out
    return left, top, right, bottom


def _dark_rows(image, box, *turns):
    """The box's rows of pixels, zero where there is ink, one at a time."""
    if box[2] <= box[0] or box[3] <= box[1]:
        return
    strip = image.crop(box).convert("L").point(lambda v: 0 if v < INK_LEVEL else 255)
    for turn in turns:
        strip = strip.transpose(turn)
    width, data = strip.width, strip.tobytes()
    for at in range(0, len(data), width):
        yield data[at:at + width]


def _dark_runs(row, gap: int = 0):
    """The runs of ink in a row; paper of at most ``gap`` pixels does not end one."""
    return [match.span() for match in re.finditer(rb"\x00+(?:\xff{1,%d}\x00+)*" % gap if gap else rb"\x00+", row)]


def _together(rows):
    """The ink of a few rows as one row."""
    ink = -1
    for row in rows:
        ink &= int.from_bytes(row, "big")
    return ink.to_bytes(len(row), "big")


def _goes_on(stroke, rows, gap: int) -> int:
    """For how many of the rows a stroke goes on in its own width; paper of at most ``gap`` rows does not end it."""
    a, b = stroke
    last = 0
    for y, row in enumerate(rows, 1):
        met = [run for run in row if run[0] <= b and a <= run[1]]
        if met:
            a, b, last = max(met[0][0], a - 1), min(met[-1][1], b + 1), y
        elif y - last > gap:
            break
    return last


def _cut_strokes(rows, back, inside, far: int, across: int, side: int = 0) -> int:
    """How many rows after the first the letters on the first row still reach, with the soft edge of the last one: "ן" low
    in its cell. A line of the table ends them: ink longer than ``far`` pixels, or than most of the cell's side (``side``;
    of the row, where it isn't given). ``inside``: where the crop's own edge lies in the rows; ``back``: the rows from the
    first one inwards, as far as the cell goes. A stroke that runs ``across`` the crop is the cell's own side when it goes
    on to the cell's line, and a letter taller than the crop when it ends before."""
    rows, back = list(rows), list(back)
    if not rows:
        return 0
    longest, gap = min(far, STROKE_SHARE * (side or inside[1] - inside[0])), far // 20
    strokes = [run for run in _dark_runs(rows[0]) if run[0] < inside[1] and run[1] > inside[0]]
    # A rough or leaning line crosses the first row in short pieces: it shows in the rows beside it. In a low row there is
    # little paper between a figure and the lines above and below it.
    small = min(gap, side // LOW_GAP) if side else gap
    if not strokes or any(end - start > longest for start, end in _dark_runs(_together(rows[:2] + back[1:3]), small)):
        return 0
    inwards = [_dark_runs(row) for row in back]
    outwards = [_dark_runs(row) for row in rows[1:]]
    line = next((y for y, runs in enumerate(outwards, 1) if any(end - start > longest for start, end in runs)), len(rows))
    reach = 0
    for stroke in strokes:
        deep, found, end = _goes_on(stroke, inwards, 2 * gap), [stroke], None  # a rough or dotted line has small breaks
        if deep >= far - gap:
            continue
        for y in range(1, line):
            found = [run for run in outwards[y - 1] if any(run[0] <= b and a <= run[1] for a, b in found)]
            if not found:
                end = y  # with the letter's soft edge
                break
        if end is None:
            end = 0 if deep >= across - gap else line - 1
        reach = max(reach, end)
    return reach


def cell_has_ink(crop) -> bool:
    return crop is not None and has_ink(crop.convert("L"))


FAINT_INK_DELTA = 40  # grey levels below the cell's own paper that count as faint ink


def cell_has_faint_ink(crop) -> bool:
    """Ink too light for ``has_ink`` (grey above ``INK_LEVEL``) but clearly darker than the cell's own
    paper: a faint row of a scanned table, too light for ``INK_LEVEL`` yet plainly printed."""
    if crop is None:
        return False
    gray = crop.convert("L")
    dark = sum(gray.histogram()[: max(0, paper_level(gray) - FAINT_INK_DELTA)])
    return dark >= max(MIN_INK_PIXELS, MIN_INK_SHARE * gray.size[0] * gray.size[1])


def cell_has_only_lines(crop, scale: float, at_side: bool = False) -> bool:
    """Whether all the ink of a cell, faint ink too, is straight lines across it, printed or drawn; with ``at_side``, the
    edges of its own rules (``cellrules``)."""
    from heocr.pdf.cellrules import only_lines

    level = max(INK_LEVEL, paper_level(crop.convert("L")) - FAINT_INK_DELTA)
    return only_lines(crop, scale, level, max(MIN_INK_PIXELS, MIN_INK_SHARE * crop.size[0] * crop.size[1]),
                      at_side)


def cells_with_a_line_of_their_own(table) -> set[int]:
    """The ids of the cells with a side that no other cell carries on past its ends. A stroke of a pen from rule to rule is
    taken for such a line of the grid, and splits its cell; a printed rule goes on in the next row or column."""
    cells = [cell for row in table.rows for cell in row if not cell["placeholder"]]
    own: set[int] = set()
    for across in (0, 1):  # the upright sides, then the lying ones
        along = 1 - across
        if not cells:
            break
        edges = min(c["box"][across] for c in cells), max(c["box"][across + 2] for c in cells)
        corners: dict[tuple[bool, int, int], list[tuple[float, float]]] = {}  # (at a side's end, place) in squares of SNAP
        for cell in cells:
            for place in (cell["box"][across], cell["box"][across + 2]):
                for ending, at in ((False, cell["box"][along]), (True, cell["box"][along + 2])):
                    corners.setdefault((ending, int(place // SNAP), int(at // SNAP)), []).append((place, at))

        def goes_on(place: float, at: float, ending: bool) -> bool:
            p, q = int(place // SNAP), int(at // SNAP)
            return any(abs(x - place) <= SNAP and abs(y - at) <= SNAP for a in (p - 1, p, p + 1) for b in (q - 1, q, q + 1)
                       for x, y in corners.get((ending, a, b), ()))

        for cell in cells:
            start, end = cell["box"][along], cell["box"][along + 2]
            if any(min(abs(place - edge) for edge in edges) > SNAP and not goes_on(place, start, True) and not goes_on(place, end, False)
                   for place in (cell["box"][across], cell["box"][across + 2])):
                own.add(id(cell))
    return own


def faint_cell_image(crop):
    """A faint cell's image with its contrast stretched, for OCR."""
    from PIL import ImageOps

    return ImageOps.autocontrast(crop.convert("L"), cutoff=1)


def cell_lines(crop) -> int:
    """Bands of ink rows in a cell image: its number of text lines, roughly."""
    gray = crop.convert("L")
    binary = gray.point(lambda v: 0 if v < INK_LEVEL else 255)
    w, h = binary.size
    data = binary.tobytes()
    bands = 0
    white = LINE_GAP_PX
    for y in range(h):
        if b"\x00" in data[y * w : (y + 1) * w]:
            if white >= LINE_GAP_PX:
                bands += 1
            white = 0
        else:
            white += 1
    return bands


def cell_psm(crop) -> int:
    return LINE_PSM if cell_lines(crop) <= 1 else CELL_PSM


def isolated_cell_text(crop, factor: float):
    """Remove excess space inside a cell and give its text a clean margin at OCR scale."""
    return isolated_cell_text_geometry(crop, factor)[0]


def isolated_cell_text_geometry(crop, factor: float):
    """Return the isolated image, crop origin and source pixels per OCR pixel."""
    from PIL import Image, ImageOps

    gray = crop.convert("L")
    level = paper_level(gray)
    cut = max(INK_LEVEL, level - FAINT_INK_DELTA)
    box = gray.point(lambda v: 255 if v < cut else 0).getbbox()
    if box is not None:
        crop = crop.crop(box)
    original = crop.size
    if factor < 1:
        size = (max(1, round(crop.width * factor)), max(1, round(crop.height * factor)))
        crop = crop.resize(size, Image.Resampling.LANCZOS)
    fill = level if crop.mode == "L" else (level,) * 3
    sx, sy = original[0] / crop.width, original[1] / crop.height
    left, top = box[:2] if box else (0, 0)
    origin = left - CELL_TEXT_BORDER_PX * sx, top - CELL_TEXT_BORDER_PX * sy
    return ImageOps.expand(crop, CELL_TEXT_BORDER_PX, fill=fill), origin, (sx, sy)
