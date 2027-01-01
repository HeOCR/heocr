"""Ruled tables on a page whose text layer is someone's OCR over a full-page image.

Such a page's rulings are in the image, not in the PDF's vector paths, so the layer route found no table and gave a
form's questions, answers and comments as loose lines. When the page has no vector table, its rendering is searched
for ruled grids as a scan's is (``ocrtables.tables_in``, faint rulings included), and the layer's characters fill
their cells as they fill a vector grid's."""

from bisect import bisect_left
from collections import Counter
from dataclasses import replace

from heocr.ocr.regions import INK_LEVEL, paper_level, skew_angle, unrotate_box
from heocr.pdf.lines import components, rows as text_rows, visual_words
from heocr.pdf.ocrtables import (CELL_INSET_PT, FAINT_DARK_SHARE, FAINT_INK_DELTA, FAINT_INNER_DELTA, _tables_at, cell_crop,
                                 cell_has_faint_ink, cell_has_ink, cell_has_only_lines,
                                 cells_with_a_line_of_their_own, image_rulings, short_verticals, tables_in)
from heocr.pdf.regiontext import REDACTION_PAD_PT, blank_boxes, redacted_cells
from heocr.pdf.tables import INSIDE, MIN_GAP, SNAP, WORD_GAP, Rule, Table, _merge, find_tables, question_rows


def _faint_siblings(gray, scale: float, known: list[Table]) -> list[Table]:
    """A second, faint closed grid can repeat the columns of a grid the first pass read. Its column lines may stop short
    of its top or bottom ruling (``_reach_rules``)."""
    level = paper_level(gray) - FAINT_INNER_DELTA
    if level <= INK_LEVEL or not any(len(t.xs) >= 3 for t in known):
        return []
    counts = gray.histogram()
    if sum(counts[:level]) > FAINT_DARK_SHARE * sum(counts):
        return []
    horizontal, vertical = image_rulings(gray, scale, level)
    columns = [x for grid in known if len(grid.xs) >= 3 for x in grid.xs]
    found = []
    for table in _tables_at(gray, scale, level, (horizontal, _reach_rules(vertical, horizontal, columns))):
        if (len(table.rows) < 2 and "table_short_grid" not in table.flags) or not any(
            len(grid.xs) >= 3 and len(table.xs) == len(grid.xs)
            and all(abs(a - b) <= SNAP for a, b in zip(table.xs, grid.xs)) for grid in known
        ):
            continue
        a = table.bbox
        if any(a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]
               for b in (other.bbox for other in known + found)):
            continue
        table.flags.append("table_faint_sibling")
        found.append(table)
    return found


def _reach_rules(vertical: list[Rule], horizontal: list[Rule], columns: list[float]) -> list[Rule]:
    """The column lines at a known grid's columns, each run on to the ruling it stops short of, above or below, by less than
    ``MIN_GAP`` (rulings closer than that are one line): a light form's column lines can stop a few points under its top
    ruling. Other lines, and lines that meet their rulings, are as found."""
    out = []
    for rule in vertical:
        if any(abs(rule.pos - x) <= SNAP for x in columns):
            across = [h.pos for h in horizontal if h.start - SNAP <= rule.pos <= h.end + SNAP]
            start, end = rule.start, rule.end
            if not any(abs(y - start) <= SNAP for y in across):
                start = max((y for y in across if start - MIN_GAP <= y < start), default=start)
            if not any(abs(y - end) <= SNAP for y in across):
                end = min((y for y in across if end < y <= end + MIN_GAP), default=end)
            rule = replace(rule, start=start, end=end)
        out.append(rule)
    return out


def image_tables(page, render) -> tuple[list[Table], list[str]]:
    """The ruled grids in the page's image, in points, and the flag that says where they came from.
    ``render(page)`` gives the page as displayed, as a PIL image, and its scale in pixels per point."""
    image, scale = render(page)
    found = tables_in(image, scale)
    gray = image.convert("L")
    found.extend(_faint_siblings(gray, scale, found))
    return mark_ink(gray, scale, found)


GRID_DARK_SHARE = 0.25  # of the page, at most, is darker than a light grid's level: shaded header rows and page artwork included
FILLED = 0.75  # of a light grid's cells, at least, hold text, or else ...
EVERY_ROW = 0.9  # ... two of its columns hold text in this share of its rows, at least: a column for remarks is often blank
UNMERGED = 0.7  # of its rows times its columns, at least, are cells: lines that cross at random close few of them
SHADED = 0.7  # of the middle cell's area, at most, is darker than the light level: a shaded text box breaks up into lines
ACROSS = 0.02  # of its letters, at most, stand across one of its lines


def text_grids(gray, scale: float, known: list[Table], atoms: list) -> tuple[list[Table], bool]:
    """Light closed grids that nothing else on the page confirms, taken as tables because the layer's text fills their
    cells, and whether one that holds text was left out. The grid lines of charts, ruled paper and page artwork close
    grids too: their cells are empty, or their labels stand across the lines. A grid that would cut a word in two is left
    out as well: other text, such as a web page's floating header, is printed over it. So does a shaded text box in a noisy scan,
    whose cells are shaded and not paper."""
    level = paper_level(gray) - FAINT_INNER_DELTA
    counts = gray.histogram()
    if level <= INK_LEVEL or sum(counts[:level]) > GRID_DARK_SHARE * sum(counts):
        return [], False
    found, refused = [], []
    rules = image_rulings(gray, scale, level)
    for table in _tables_at(gray, scale, level, rules):
        if _overlaps(table, known + found):
            continue
        filled = _filled(table, atoms)
        if filled and _shaded(gray, scale, table, level):
            filled = None
        if filled is None:
            refused.append(table)
        elif filled:
            table.flags.append("table_light_grid")
            found.append(table)
    small = _small_grids(gray, scale, level, known + found, atoms, rules)
    return found + small, any(not _overlaps(table, small) for table in refused)


def _overlaps(table: Table, others: list[Table]) -> bool:
    a = table.bbox
    return any(a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1] for b in (other.bbox for other in others))


def _small_grids(gray, scale: float, level: int, taken: list[Table], atoms: list, rulings) -> list[Table]:
    """Small light grids whose dividers are shorter than a ruling. Require the same columns as another grid,
    or repeated questions and answers in a closed grid."""
    found: list[Table] = []
    grids = [grid for grid in taken if len(grid.xs) >= 3]
    questions = sum(a.text == "?" for a in atoms) >= 2
    if not grids and not questions:
        return found
    horizontal, vertical = rulings
    if not grids and len(horizontal) < 3:
        return found
    short = short_verticals(gray, scale, level, (0, 0, *gray.size))
    for grid in grids:
        columns = [rule for rule in vertical + short if any(abs(rule.pos - x) <= SNAP for x in grid.xs)]
        rules = _merge(_reach_rules(columns, horizontal, grid.xs))
        for table in _tables_at(gray, scale, level, (horizontal, rules)):
            if (len(table.xs) == len(grid.xs) and all(abs(a - b) <= SNAP for a, b in zip(table.xs, grid.xs))
                    and not _overlaps(table, taken + found) and _filled(table, atoms, allow_two=True)
                    and not _shaded(gray, scale, table, level)):
                table.flags += ["table_light_grid", "table_faint_sibling"]
                found.append(table)
    if questions:
        # A short divider can stop on both sides of every row line. short_verticals
        # joins those pieces. Require both ends on the grid, with no extension.
        def meets(rule, y):
            return any(abs(h.pos - y) <= SNAP and h.start - SNAP <= rule.pos <= h.end + SNAP for h in horizontal)

        columns = [v for v in short if meets(v, v.start) and meets(v, v.end)]
        for table in find_tables(horizontal, columns, require_closed=True):
            if not 2 <= len(table.rows) <= 3 or _overlaps(table, taken + found):
                continue
            if any(len(row) != len(table.xs) - 1 or any(c["placeholder"] for c in row) for row in table.rows):
                continue
            ys = [row[0]["box"][1] for row in table.rows] + [table.bbox[3]]
            if not all(any(abs(h.pos - y) <= SNAP and abs(h.start - table.xs[0]) <= SNAP
                           and abs(h.end - table.xs[-1]) <= SNAP for h in horizontal) for y in ys):
                continue
            if (question_rows(table.xs, ys, atoms) and _filled(table, atoms, allow_two=True)
                    and not _shaded(gray, scale, table, level)):
                table.flags.append("table_light_grid")
                found.append(table)
    return found


def _cuts_word(cells: list[dict], letters: list) -> bool:
    """Whether a word has at least two letters on either side of a line."""
    for word in visual_words(letters):
        at = Counter(next((i for i, cell in enumerate(cells) if cell["box"][0] <= (a.x0 + a.x1) / 2 < cell["box"][2]
                           and cell["box"][1] <= (a.y0 + a.y1) / 2 < cell["box"][3]), None) for a in word)
        if len(at) > 1 and at.most_common(2)[1][1] >= 2:
            return True
    return False


def _misses_column(table: Table, letters: list) -> bool:
    """Whether two columns stand in one: under the grid's first row, every cell of a column that holds text holds two texts
    side by side, a column gap apart. A line that runs only under a merged heading can be too short to be found."""
    heights = sorted(a.y1 - a.y0 for a in letters)
    apart: dict[int, list[bool]] = {}
    for row in table.rows[1:]:
        for cell in row:
            x0, y0, x1, y1 = cell["box"] or (0, 0, 0, 0)
            mine = [a for a in letters if x0 <= (a.x0 + a.x1) / 2 < x1 and y0 <= (a.y0 + a.y1) / 2 < y1]
            if mine and not cell["placeholder"] and cell["colspan"] == 1:
                height = heights[len(heights) // 2]
                apart.setdefault(cell["col"], []).append(any(len(components(line, height)) > 1 for line in text_rows(mine, height)))
    return any(map(all, apart.values()))


def _shaded(gray, scale: float, table: Table, level: int) -> bool:
    """Whether at least half of the grid's cells are shaded inside their lines."""
    shares = []
    for x0, y0, x1, y1 in (cell["box"] for row in table.rows for cell in row if not cell["placeholder"]):
        box = [round(v * scale) for v in (x0 + CELL_INSET_PT, y0 + CELL_INSET_PT, x1 - CELL_INSET_PT, y1 - CELL_INSET_PT)]
        if box[2] > box[0] and box[3] > box[1]:
            counts = gray.crop(box).histogram()
            shares.append(sum(counts[:level]) / sum(counts))
    return bool(shares) and sorted(shares)[len(shares) // 2] > SHADED


def _filled(table: Table, atoms: list, allow_two: bool = False) -> bool | None:
    """Whether text fills the grid's cells in rows and in columns; None when half the cells hold text and it does not.
    With independent evidence for the columns, two rows of text in them suffice."""
    left, top, right, bottom = table.bbox
    letters = [a for a in atoms if not a.is_space and left < (a.x0 + a.x1) / 2 < right and top < (a.y0 + a.y1) / 2 < bottom]
    cells = [cell for row in table.rows for cell in row if not cell["placeholder"]]
    held = {}
    across = 0
    for a in letters:
        x, y = (a.x0 + a.x1) / 2, (a.y0 + a.y1) / 2
        for i, cell in enumerate(cells):
            x0, y0, x1, y1 = cell["box"]
            if x0 <= x < x1 and y0 <= y < y1:
                held[i] = held.get(i, 0) + 1
                wide, high = .25 * (a.x1 - a.x0), .25 * (a.y1 - a.y0)
                across += x0 - a.x0 > wide or a.x1 - x1 > wide or y0 - a.y0 > high or a.y1 - y1 > high
                break
    if 2 * len(held) < len(cells) or not cells:
        return False
    columns = len(table.xs) - 1
    with_text = {id(cells[i]) for i in held}
    rows_filled = sum(sum(id(cell) in with_text for cell in row) >= 2 for row in table.rows)
    if (len(table.rows) < 2 or columns < 2 or len(cells) < UNMERGED * len(table.rows) * columns
            or across > ACROSS * len(letters) or rows_filled < 2 or _cuts_word(cells, letters)
            or _misses_column(table, letters)):
        return None
    in_column = [[i in held for i, cell in enumerate(cells) if cell["col"] == c and cell["colspan"] == 1] for c in range(columns)]
    if len(held) >= FILLED * len(cells) and all(2 * sum(column) >= len(column) for column in in_column):
        return True
    if (allow_two or len(table.rows) >= 3) and sum(sum(column) >= EVERY_ROW * len(table.rows) for column in in_column) >= 2:
        return True
    return None


# Only for confirming known tracks in an otherwise ruled form. Too light for grid discovery.
_DIVIDER_DELTA = 4


def _refine_columns(gray, scale: float, table: Table) -> Table:
    """Check apparent merged cells for very pale, continuous column dividers."""
    if (len(table.xs) != 4 or len(table.rows) < 3
            or not any(c["colspan"] > 1 for row in table.rows for c in row)
            or any(c["rowspan"] != 1 or c["placeholder"] for row in table.rows for c in row)):
        return table
    left, top, right, bottom = table.bbox
    pad = SNAP * 2
    x, y, r, b = (round(v * scale) for v in (left - pad, top - pad, right + pad, bottom + pad))
    if x < 0 or y < 0 or r > gray.width or b > gray.height:
        return table
    crop = gray.crop((x, y, r, b))
    paper = paper_level(crop)
    level = paper - FAINT_INNER_DELTA
    if level <= INK_LEVEL or sum(crop.histogram()[:level]) > FAINT_DARK_SHARE * crop.width * crop.height:
        return table
    # Keep row evidence independent: only the known verticals get a lighter pass.
    hs, _ = image_rulings(crop, scale, level)
    _, vs = image_rulings(crop, scale, paper - _DIVIDER_DELTA)
    for col in table.xs:
        if not any(abs(v.pos + x / scale - col) <= SNAP and abs(v.start + y / scale - top) <= SNAP
                   and abs(v.end + y / scale - bottom) <= SNAP for v in vs):
            return table
    # Inset row rules may stop just inside both sides. Keep every previous
    # boundary and only recover additional rows within an apparent span.
    rails = [h.pos + y / scale for h in hs if abs(h.start + x / scale - left) <= MIN_GAP
             and abs(h.end + x / scale - right) <= MIN_GAP and top + MIN_GAP < h.pos + y / scale < bottom - MIN_GAP]
    if any(not any(abs(row[0]["box"][1] - pos) <= SNAP for pos in rails) for row in table.rows[1:]):
        return table
    for row in table.rows:
        if not any(c["colspan"] > 1 for c in row):
            _, start, _, end = row[0]["box"]
            if any(start + SNAP < pos < end - SNAP for pos in rails):
                return table
    grids = find_tables([Rule(pos, left, right) for pos in [top, *rails, bottom]],
                        [Rule(col, top, bottom) for col in table.xs], require_closed=True)
    if len(grids) != 1 or len(grids[0].rows) < len(table.rows):
        return table
    grids[0].flags = table.flags.copy()
    return grids[0]


# A page warning already covers the rest. Give a few places to check,
# even on forms with many rows of the same printed symbols.
MAX_TILTED_NOTICES = 3


def _writing(crop, scale):
    """Count substantial shapes with ink inside, ignoring rules, empty outlines and dots."""
    import numpy as np

    from heocr.ocr.tickboxes import _blobs

    ink = np.asarray(crop) < min(INK_LEVEL, paper_level(crop) - FAINT_INK_DELTA)
    count = 0
    for x, y, right, bottom in _blobs(ink, 1):
        # A divider through an empty box can leave half an outline in each crop.
        if x == 0 or y == 0 or right == crop.width or bottom == crop.height:
            continue
        w, h = right - x, bottom - y
        if h < 3 * scale or w < 1.5 * scale or not 0.2 * h <= w <= 4 * h:
            continue
        # A border can contain dust. Require ink well inside the outline.
        middle = ink[y + h // 4:bottom - h // 4, x + w // 4:right - w // 4]
        if middle.size and middle.mean() >= 0.06:
            count += 1
    return count


def deskewed_ink(image, scale: float, atoms):
    """Inked cells on a tilted scan, with the layer characters whose centres fall inside each.

    Work in the straight grid's frame. On a wide form the bounding box of a tilted row can
    take in characters from its neighbours. Only the notice goes back to the displayed page.
    """
    from PIL import Image

    angle = skew_angle(image)
    if not angle:
        return
    gray = image.convert("L")
    straight = gray.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=paper_level(gray))
    grids = tables_in(straight, scale)
    if not grids:
        return
    redacted_cells(straight, scale, grids)
    center = (gray.width / (2 * scale), gray.height / (2 * scale))
    letters = []
    for atom in atoms:
        if not atom.is_space:
            x, y = (atom.x0 + atom.x1) / 2, (atom.y0 + atom.y1) / 2
            u, v, _, _ = unrotate_box((x, y, x, y), -angle, center)
            letters.append((v, u, atom.text))
    letters.sort()
    candidates = []
    for grid in grids:
        for row in grid.rows:
            for cell in row:
                if cell["placeholder"] or cell.get("redacted"):
                    continue
                left, top, right, bottom = cell["box"]
                band = letters[bisect_left(letters, (top,)):bisect_left(letters, (bottom,))]
                text = "".join(ch for _, x, ch in band if left <= x < right)
                if text and (len(text) > 2 or any(c.isdigit() for c in text) or text in ("-", "–", "—", "−", "..")):
                    continue
                # A missed divider can cross a whole merged cell. It is no evidence of a tick or cross.
                crop = cell_crop(straight, cell["box"], scale)
                if crop is None or not (cell_has_ink(crop) or cell_has_faint_ink(crop)):
                    continue
                # At a crossing, removing the horizontal first can reveal the vertical, or vice versa.
                if cell_has_only_lines(crop, scale) or cell_has_only_lines(crop.transpose(Image.Transpose.TRANSPOSE), scale):
                    continue
                shapes = _writing(crop, scale)
                if shapes:
                    candidates.append((shapes, cell["box"], text))
    # Prefer a missing word over a single stroke or a possible misreading.
    candidates.sort(key=lambda item: (not item[2] and item[0] > 1, not item[2], item[0]), reverse=True)
    for shapes, box, text in candidates[:MAX_TILTED_NOTICES]:
        yield unrotate_box(box, angle, center), text, shapes


def mark_ink(gray, scale, found):
    """Attach the same cell ink evidence to ordinary and recovered grids."""
    found = [_refine_columns(gray, scale, t) for t in found]
    ink = PageInk(gray, scale)
    # A blacked-out box is not ink that someone could still read: the cell says so itself.
    redactions = redacted_cells(gray, scale, found)
    clear = blank_boxes(gray, redactions, max(2, round(REDACTION_PAD_PT * scale))) if redactions else gray
    for table in found:
        table.ink = ink
        own_line = cells_with_a_line_of_their_own(table)
        for row in table.rows:
            for cell in row:
                if not cell["placeholder"]:
                    # Whether the image has ink in the cell: an empty layer cell is then told from a blank one.
                    crop = cell_crop(clear, cell["box"], scale)
                    cell["ink"] = crop is not None and (
                        cell_has_ink(crop) or cell_has_faint_ink(crop)) and (
                            id(cell) in own_line or not cell_has_only_lines(crop, scale, at_side=True))
    return found, (["ocr_layer_image_tables"] if found else [])


class PageInk:
    """The ink of a page image, asked about in points: whether a box has any, and where it lies across a band."""

    def __init__(self, gray, scale: float) -> None:
        import numpy as np

        self.scale = scale
        self.dark = np.asarray(gray) < paper_level(gray) - FAINT_INK_DELTA  # faint print included, as in cells

    def _window(self, box):
        height, width = self.dark.shape
        x0, y0, x1, y1 = (round(v * self.scale) for v in box)
        return self.dark[max(0, y0):min(height, y1), max(0, x0):min(width, x1)], max(0, x0)

    def any(self, box) -> bool:
        window, _ = self._window(box)
        return bool(window.any())

    def runs(self, box) -> list[tuple[float, float]]:
        """Stretches across the box, in points from the page's left, under which the box has ink."""
        window, left = self._window(box)
        if not window.size:
            return []
        columns = window.any(axis=0)
        found, start = [], None
        for i, inked in enumerate([*columns.tolist(), False]):
            if inked and start is None:
                start = i
            elif not inked and start is not None:
                found.append(((left + start) / self.scale, (left + i) / self.scale))
                start = None
        return found


BLANK_MARGIN = 1.0  # pt around a layer word that must hold no ink for the word to be over blank paper
MIN_RUN = 2.0  # pt: narrower stretches of ink no layer letter covers are a letter's edge, not a missing word
BESIDE_GAP = 1.5  # letter heights: a word past the grid's side this close to a word in a cell is that cell's text
SPLIT_GAP = 0.25  # letter heights: the narrowest blank in a cell line's print that is a space between words
SPLIT_LETTER_GAPS = 2.0  # ... and this many times as wide as the line's usual blank (its lower quartile: between letters)
SPLIT_REACH = 0.6  # letter widths: how far from such a blank the layer may have the space, or the letters to part


def _words(atoms) -> list[list]:
    """The atoms' words, line by line: characters on one line with no more than a word's gap between them."""
    lines: list[list] = []
    for a in sorted(atoms, key=lambda a: a.cy):
        if lines and abs(a.cy - lines[-1][-1].cy) < 0.5 * max(a.y1 - a.y0, 1.0):
            lines[-1].append(a)
        else:
            lines.append([a])
    words: list[list] = []
    for line in lines:
        line.sort(key=lambda a: a.x0)
        for i, a in enumerate(line):
            gap = a.x0 - line[i - 1].x1 if i else None
            if gap is not None and gap <= WORD_GAP * max(a.y1 - a.y0, 1.0):
                words[-1].append(a)
            else:
                words.append([a])
    return words


def _box(word) -> list[float]:
    return [min(a.x0 for a in word), min(a.y0 for a in word), max(a.x1 for a in word), max(a.y1 for a in word)]


def _gap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(a[0] - b[1], b[0] - a[1], 0.0)


def _level(a, b) -> bool:
    """Two word boxes on one line."""
    return min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * min(a[3] - a[1], b[3] - b[1])


def layer_points(table: Table, inside: list, around: list) -> tuple[dict[int, tuple[float, float]], dict[int, object], list]:
    """Where an OCR layer misplaced a word against its own image: the point a word just past the grid's side is placed at,
    the characters of a word over a cell's blank paper moved onto the ink they stand for, and the characters beside the
    grid that come into it.

    Someone else's OCR can put a word of a line some points away from where it is printed: an answer's first word lands in
    the question's cell, or a question's first word past the grid's side. The image has no ink under such a word, and
    the ink it stands for is in the next cell, with no layer word over it. A word over blank paper goes to the nearest
    such ink in its row when that ink is nearer than the rest of its own cell's text on the line; a word over blank paper
    just past the grid's side goes to the cell whose word on its line it is next to. Words over ink stay where they are,
    so a layer that matches its image is read as before.
    A word space the print shows and the layer lacks comes back with the characters from beside the grid, which join the
    table's (``_missing_spaces``)."""

    ink = table.ink
    cells = [cell["box"] for row in table.rows for cell in row if not cell["placeholder"] and cell["box"]]
    x0, y0, x1, y1 = table.bbox
    letters = [a for a in inside if not a.is_space]
    reach = BESIDE_GAP * max((a.y1 - a.y0 for a in letters), default=0.0)
    outside = {id(a): a for a in around if not a.is_space and y0 < a.cy < y1 and x0 - 4 * reach <= a.cx <= x1 + 4 * reach}
    words = _words(letters + list(outside.values()))

    def home(box):
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return next((i for i, cell in enumerate(cells)
                     if cell[0] + INSIDE <= x <= cell[2] - INSIDE and cell[1] + INSIDE <= y <= cell[3] - INSIDE), None)

    def over_paper(word, box) -> bool:
        """No ink under the word, the grid's rulings aside."""
        if not any(ch.isalnum() for a in word for ch in a.text):
            return False
        y = (box[1] + box[3]) / 2
        bands = [(cell[1] + CELL_INSET_PT, cell[3] - CELL_INSET_PT) for cell in cells if cell[1] < y < cell[3]]
        top = max([box[1] - BLANK_MARGIN, *(lo for lo, _ in bands)])
        bottom = min([box[3] + BLANK_MARGIN, *(hi for _, hi in bands)])
        pieces = [(box[0] - BLANK_MARGIN, box[2] + BLANK_MARGIN)]
        for x in table.xs:
            pieces = [piece for a, b in pieces for piece in ((a, min(b, x - SNAP)), (max(a, x + SNAP), b)) if piece[1] > piece[0]]
        return bottom > top and not any(ink.any([a, top, b, bottom]) for a, b in pieces)

    boxes = [_box(word) for word in words]
    homes = [home(box) for box in boxes]
    blank = [over_paper(word, box) for word, box in zip(words, boxes)]
    points: dict[int, tuple[float, float]] = {}
    moved: dict[int, object] = {}
    beside: list = []
    for w, word in enumerate(words):
        if not blank[w]:
            continue
        box, cell = boxes[w], homes[w]
        line = [v for v in range(len(words)) if v != w and not blank[v] and _level(boxes[v], box)]
        if cell is None:
            # Past the grid's left or right side, by less than a word's gap.
            if x0 <= (box[0] + box[2]) / 2 <= x1 or _gap((box[0], box[2]), (x0, x1)) > reach:
                continue
            near = [v for v in line if homes[v] is not None and _gap((box[0], box[2]), (boxes[v][0], boxes[v][2])) <= reach]
            if near:
                v = min(near, key=lambda v: _gap((box[0], box[2]), (boxes[v][0], boxes[v][2])))
                anchor = words[v][0]
                points.update((id(a), (anchor.cx, anchor.cy)) for a in word)
                beside.extend(a for a in word if id(a) in outside)
            continue
        own = min((_gap((box[0], box[2]), (boxes[v][0], boxes[v][2])) for v in line if homes[v] == cell), default=float("inf"))
        covered = [(boxes[v][0] - BLANK_MARGIN, boxes[v][2] + BLANK_MARGIN) for v in line]
        best = None
        for other, target in enumerate(cells):
            if other == cell or not target[1] < (box[1] + box[3]) / 2 < target[3]:
                continue
            band = [target[0] + CELL_INSET_PT, max(target[1] + CELL_INSET_PT, box[1] - (box[3] - box[1])),
                    target[2] - CELL_INSET_PT, min(target[3] - CELL_INSET_PT, box[3] + (box[3] - box[1]))]
            for run in ink.runs(band):
                for free in _uncovered(run, covered):
                    if free[1] - free[0] >= MIN_RUN:
                        distance = _gap((box[0], box[2]), free)
                        if best is None or distance < best[0]:
                            best = (distance, free)
        if best is not None and best[0] < own:
            # Onto the ink it stands for, its middle on the ink's middle: the cell's line is then built as printed.
            shift = (best[1][0] + best[1][1] - box[0] - box[2]) / 2
            moved.update((id(a), replace(a, x0=a.x0 + shift, x1=a.x1 + shift)) for a in word)
    beside += _missing_spaces(table, cells, [moved.get(id(a), a) for a in inside if id(a) not in points])
    return points, moved, beside


def _stream_break(a, b) -> bool:
    """Whether the layer's text has a word break between two letters side by side: they are not next to each other in
    its stream, or the stream has a space between them."""
    first, second = (a, b) if a.index < b.index else (b, a)
    return second.index - first.index != 1 or first.before_space or second.after_space


def _missing_spaces(table: Table, cells: list, atoms: list) -> list:
    """Spaces between words that someone's OCR gave with none between them, where the image shows the print's.

    Such a layer can run two words of a short answer together ("<w1><w2>": no space in its text, the boxes touching),
    though the print has a space there. A cell's line is checked against the ink across it: its blanks as wide as a word
    space (``SPLIT_GAP`` letter heights, ``SPLIT_LETTER_GAPS`` times the line's usual blank) must fall, in order, one on
    each of the layer's own word breaks and the others each on a boundary between two letters of one layer word, all
    within ``SPLIT_REACH`` letter widths. Only then does each of those boundaries get a space (an empty box between the two
    letters, so the line is built with it); otherwise the line is left as the layer has it (other ink in the cell, a layer
    too far off its print). Only between two letters: a number keeps its digits together."""

    ink = table.ink
    spaces: list = []
    letters = [a for a in atoms if not a.is_space and a.y1 > a.y0]
    for cell in cells:
        lines: list[list] = []
        for a in sorted((a for a in letters if cell[0] <= a.cx <= cell[2] and cell[1] <= a.cy <= cell[3]), key=lambda a: a.cy):
            if lines and abs(a.cy - lines[-1][-1].cy) < 0.5 * (a.y1 - a.y0):
                lines[-1].append(a)
            else:
                lines.append([a])
        for line in lines:
            if len(line) < 4:
                continue
            line.sort(key=lambda a: a.cx)
            height = sorted(a.y1 - a.y0 for a in line)[len(line) // 2]
            reach = SPLIT_REACH * sorted(a.x1 - a.x0 for a in line)[len(line) // 2]
            top, bottom = min(a.y0 for a in line), max(a.y1 for a in line)
            # The letters' whole height: across its middle alone a letter open on one side (ד, ר) leaves a blank as wide.
            runs = ink.runs([cell[0] + CELL_INSET_PT, max(top, cell[1] + CELL_INSET_PT), cell[2] - CELL_INSET_PT,
                             min(bottom, cell[3] - CELL_INSET_PT)])
            blanks = [b[0] - a[1] for a, b in zip(runs, runs[1:])]
            usual = sorted(blanks)[len(blanks) // 4] if len(blanks) >= 3 else 0.0
            wide = [(a[1] + b[0]) / 2 for a, b in zip(runs, runs[1:])
                    if b[0] - a[1] >= max(SPLIT_GAP * height, SPLIT_LETTER_GAPS * usual)]
            bounds = [((a.x1 + b.x0) / 2, _stream_break(a, b) or b.x0 - a.x1 > WORD_GAP * height) for a, b in zip(line, line[1:])]
            if len(wide) <= sum(br for _, br in bounds):
                continue
            nearest = [min(range(len(bounds)), key=lambda i: abs(bounds[i][0] - x)) for x in wide]
            if (any(abs(bounds[i][0] - x) > reach for i, x in zip(nearest, wide)) or nearest != sorted(set(nearest))
                    or any(br and i not in nearest for i, (_, br) in enumerate(bounds))):
                continue  # the blanks and the layer's word breaks do not match one to one
            for i in nearest:
                left, right = line[i], line[i + 1]
                if bounds[i][1] or not (left.text[:1].isalpha() and right.text[:1].isalpha()):
                    continue
                x = bounds[i][0]
                spaces.append(replace(left, text=" ", x0=x, x1=x, repaired=None, pdf_punctuation=None,
                                      after_space=False, before_space=False, reflected_number=None))
    return spaces


def _uncovered(run: tuple[float, float], covered: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The parts of a stretch of ink that no layer word lies over."""
    parts = [run]
    for lo, hi in covered:
        parts = [piece for a, b in parts for piece in ((a, min(b, lo)), (max(a, hi), b)) if piece[1] > piece[0]]
    return parts
