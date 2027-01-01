"""Ruled tables in PDF text-layer pages (D3b).

**Rulings.** Rulings come from the page's vector paths, after the object's matrix is applied.
Every straight piece of a stroked path is a ruling. A filled path that is not stroked is read
by subpath: a thin one (a border drawn as a filled rectangle, as Word does) gives one ruling
along its centre, and a wide one is **shading**, never a ruling. Word shades each cell, and
each line of text inside it, with its own rectangle, so shading edges taken as rulings split
a cell of two text lines into two rows and gave columns that were not there. A grid drawn as
one path, as thin filled rectangles, or as stroked cell boxes all yield the same lines, and
collinear pieces are merged. A border drawn as a filled shape around the grid, as browsers draw
rounded ones, closes the grid where its own lines run to that shape.

**The grid.** Intersecting horizontal and vertical lines form a table. Its distinct line
positions give rows and columns. A cell boundary exists where a ruling covers most of that
edge, and cells with a missing boundary between them merge into spans. A merge that is not
a rectangle is flagged ``table_grid_unresolved``, and that table's text stays as lines.

**Cell text from the page.** Each cell takes the text-layer characters whose centres fall
inside it, built into lines by the same RTL line building. No word is invented, and no
detector is a text source.

**Direction per document** (the volunteer's ``scripts/clean.py`` rule 8): in a Hebrew
document every table is RTL, an English one included, so a row's first cell is its rightmost.

**Padding.** Every row is padded to the full grid. A spanned cell is followed by nothing, and
the positions a vertical merge covers in later rows hold empty ``merged_above`` cells, so no
cell shifts column.
"""

from __future__ import annotations

import ctypes
import re
from collections import Counter
from dataclasses import dataclass, field

from heocr import repairs
from heocr.contract import Block, Cell
from heocr.pdf.celldates import drawn_date
from heocr.pdf.lines import Atom, build_lines, carry_latin_context, logical_text, rows as _text_rows, visual_words

TOOL = "heocr.pdf"
AMOUNT_UNITS = frozenset("₪$€£%‰")
AMOUNT_MARKS = AMOUNT_UNITS | frozenset("+−-")
STRAIGHT = 0.6  # pt: a piece this close to horizontal or vertical is a ruling piece
MIN_PIECE = 4.0  # pt: shorter pieces (dots, glyph-like paths) are ignored
SNAP = 2.5  # pt: rulings this close are the same line (double lines, thin filled rectangles)
JOIN = 3.0  # pt: collinear pieces closer than this are one line
COVER = 0.6  # a boundary exists when a ruling covers this share of the cell edge
MIN_GAP = 6.0  # pt: grid lines closer than this are one line (cells drawn as separate boxes double each border)
FULL_ROW = 0.8  # row by row: a band boundary is a ruling across this share of the table's width
UNRULED_BODY_LINES = 5  # a ruled row holding this many text rows in a column has no row rulings: its rows are unruled
CONTINUATION = 0.75  # of the usual gap between rows: a lone line closer to the row above goes on with its cell (as in ``columns``)
RUN_GAP = 0.6  # of a letter box's height: words closer than this on a line are one phrase
_BARE_NUMBER = re.compile(r"^[(+−-]?\d[\d,.:/]*%?\)?$|^[-–−.]{1,3}$")
INSIDE = 1.0  # pt: a character belongs to a cell when its centre is this far inside or more
THIN_FILL = 4.0  # pt: a filled, unstroked subpath at most this thick is a border; a thicker one is shading


@dataclass
class Rule:
    pos: float  # y for horizontal, x for vertical (top-left origin)
    start: float
    end: float


@dataclass
class Table:
    bbox: list[float]
    rows: list[list[dict]]  # per row, cells: {"box": [...], "colspan", "rowspan", "placeholder"}
    flags: list[str] = field(default_factory=list)
    xs: list[float] = field(default_factory=list)  # the grid's column positions, left to right
    # A grid found in the page image under someone's OCR layer: that image's ink, to check the layer's words against.
    ink: object | None = field(default=None, repr=False, compare=False)
    # Where a character counts as standing, by its id: a phrase that runs over a column line stays whole in one cell.
    points: dict[int, tuple[float, float]] = field(default_factory=dict, repr=False, compare=False)


@dataclass
class CellRepairs:
    """Repairs made in one table's cells, logged on the table block by the reader.

    A cell's text gets the same line repairs as a paragraph read from the layer (the
    symbol-font bullet), and its characters' own repairs (ð per font, private-use codes learned
    by OCR) are counted, so a table logs what a paragraph would have.
    """

    on: bool = True
    bullets: Counter = field(default_factory=Counter)
    eth: int = 0
    date_order: Counter = field(default_factory=Counter)
    pua: Counter = field(default_factory=Counter)  # (font, letter)
    shifted: Counter = field(default_factory=Counter)  # (font, letter): cp1255_shifted_font
    digits: Counter = field(default_factory=Counter)  # (rule, layer digit, digit shown): font_digit_glyphs, font_digits_by_ocr
    punctuation: Counter = field(default_factory=Counter)  # (as decoded, as read): pdf_bidi_punctuation
    sign_order: Counter = field(default_factory=Counter)
    amount_order: Counter = field(default_factory=Counter)

    def cell(self, atoms: list[Atom], rtl: bool, **properties) -> Cell:
        """Read native cell text and retain the evidence for a corrected amount."""
        lines: list = []
        cell = Cell(self.text(atoms, rtl, lines), _lines=lines, **properties)
        if self.on and len(lines) == 1:
            self._restore_amount(cell, atoms)
        return cell

    def _restore_amount(self, cell: Cell, atoms: list[Atom]) -> None:
        """Read an isolated amount's sign and unit at their witnessed positions."""
        text = cell.text
        if AMOUNT_MARKS.isdisjoint(text):
            return
        ordered = sorted(atoms, key=lambda a: a.cx)
        ink = [a for a in ordered if not a.is_space]
        if len(ink) < 2 or any(a.reflected_number is not None for a in ink):
            return
        if (reading := _drawn_unit_amount(text, ordered, ink)) is not None:
            drawn, value = reading
            _save_amount(cell, drawn, value)
            self.amount_order[(text, drawn)] += 1
            return

        signs = "+−-"
        if text[0] in signs:
            drawn = text[1:] + text[0]
            edge, neighbour = -1, -2
        elif text[-1] in signs:
            drawn = text[-1] + text[:-1]
            edge, neighbour = 0, 1
        else:
            return
        if "".join(a.text for a in ink) != drawn:
            return
        mark, adjacent = ink[edge], ink[neighbour]
        if max(mark.x0 - adjacent.x1, adjacent.x0 - mark.x1) > 0.5 * adjacent.em:
            return
        from heocr.ocr.plusminus import number_value

        value = number_value(drawn)
        if value is None or not value["sign"]:
            return
        _save_amount(cell, drawn, value)
        self.sign_order[(text, drawn)] += 1

    def text(self, atoms: list[Atom], rtl: bool, lines: list | None = None) -> str:
        """The cell's text; with ``lines``, each line's [text, bbox] is appended to it (number checks)."""
        texts = []
        built = build_lines(atoms, rtl=rtl).lines
        carry_latin_context(built)  # a cell is one paragraph: a reference may wrap in a narrow column
        for n, line in enumerate(built):
            text = line.text
            if self.on and any(a.pdf_punctuation for a in line.atoms):
                seen: dict[int, str] = {}
                brackets: dict[int, str] = {}
                ltr = line.direction == "ltr"
                lead = not ltr and n > 0 and repairs.continues_latin(built[n - 1].text)
                rebuilt = logical_text(line.atoms, True, lead, punctuation=seen, brackets=brackets, ltr=ltr)[0]
                if rebuilt != text and ltr:  # a right-to-left list of Latin references
                    seen.clear()
                    brackets.clear()
                    rebuilt = logical_text(line.atoms, True, punctuation=seen, brackets=brackets)[0]
                if rebuilt == text:
                    text, changes = repairs.pdf_bidi_punctuation(text, {i: ch for i, ch in seen.items() if ch in repairs.PDF_SIGN_PAIRS})
                    self.punctuation.update(changes)
                    text, changes = repairs.pdf_bidi_brackets(text, brackets)
                    self.punctuation.update(changes)
            if self.on:
                text, changes = repairs.symbol_font_bullet(text)
                self.bullets.update(changes)
                if len(built) == 1 and (drawn := drawn_date(text, line.atoms)) != text:
                    self.date_order[(text, drawn)] += 1
                    text = drawn
            texts.append(text)
            if lines is not None:
                lines.append([text, list(line.bbox)])
        for atom in atoms:
            if atom.repaired == repairs.LATIN1_ETH_NUN.rule_id:
                self.eth += 1
            elif atom.repaired == repairs.FONT_PRIVATE_USE_BY_OCR.rule_id:
                self.pua[(atom.font, atom.text[0])] += 1  # only the base letter came from the font map
            elif atom.repaired == repairs.CP1255_SHIFTED_FONT.rule_id:
                self.shifted[(atom.font, atom.text)] += 1
            elif atom.repaired in (repairs.FONT_DIGIT_GLYPHS.rule_id, repairs.FONT_DIGITS_BY_OCR.rule_id):
                self.digits[(atom.repaired, atom.layer_text, atom.text)] += 1
        return "\n".join(texts)


def _drawn_unit_amount(text: str, ordered: list[Atom], ink: list[Atom]) -> tuple[str, dict[str, str]] | None:
    if AMOUNT_UNITS.isdisjoint(text) or not ink[0].run[0] or any(a.run != ink[0].run for a in ink):
        return None
    from heocr.ocr.plusminus import number_value
    from heocr.pdf.lines import _units

    drawn = "".join(part for part, _ in _units(ordered)).strip()
    amount = drawn
    if text[0] + text[-1] in ("()", "[]") and {drawn[:1], drawn[-1:]} == {text[0], text[-1]}:
        # PDFium can expose the brackets of the native object in mirrored order.
        # Use the existing balanced pair and read the amount inside it by position.
        amount = drawn[1:-1]
        drawn = text[0] + amount + text[-1]
    value = number_value(amount.replace(" ", ""))
    if (drawn == text or value is None or value["unit"] not in AMOUNT_UNITS
            or value["digits"] not in amount
            or re.findall(r"[\d.,]+", text) != [value["digits"]]
            or Counter(text.replace(" ", "")) != Counter(drawn.replace(" ", ""))):
        return None
    return drawn, value


def _save_amount(cell: Cell, drawn: str, value: dict[str, str]) -> None:
    cell.readings = [{"model": "pdf_text_layer", "text": cell.text, "confidence": None}]
    cell.text = cell._lines[0][0] = drawn
    if value["sign"]:
        cell.normalized_number = value


def rulings(page, atoms=()) -> tuple[list[Rule], list[Rule]]:
    """Horizontal and vertical ruling lines of a page, in points, top-left origin."""
    import pypdfium2.raw as raw

    from heocr.pdf.clip import clip_box
    from heocr.pdf.forms import form_matrix, placed, point
    from heocr.pdf.frame import frame_of

    frame = frame_of(page)
    height = frame.height  # points are taken into the page's frame, then given back y-up for the flips below
    horizontal: list[Rule] = []
    vertical: list[Rule] = []
    shades: list[tuple[float, float, float, float]] = []
    frames = []
    cut: list[tuple[float, float]] = []  # (y, x) where a clipping path cuts a vertical line off
    for obj in page.get_objects(max_depth=8):
        if obj.type != raw.FPDF_PAGEOBJ_PATH:
            continue
        matrix = raw.FS_MATRIX()
        if not raw.FPDFPageObj_GetMatrix(obj.raw, ctypes.byref(matrix)):
            continue
        form = form_matrix(obj)
        if (box := clip_box(raw, obj.raw)) is not None:
            if box[0] > box[2] or box[1] > box[3]:
                continue
            box = frame.box(*placed(form, box))
        before = len(horizontal), len(vertical), len(shades)
        fill, stroke = ctypes.c_int(), ctypes.c_int()
        if not raw.FPDFPath_GetDrawMode(obj.raw, ctypes.byref(fill), ctypes.byref(stroke)):
            fill.value, stroke.value = 0, 1
        fill_only = bool(fill.value) and not stroke.value
        a, b, c, d, e, f = matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f
        points: list[tuple[float, float]] = []
        subpath: list[tuple[float, float]] = []
        start: tuple[float, float] | None = None
        count = raw.FPDFPath_CountSegments(obj.raw)
        for i in range(max(count, 0)):
            segment = raw.FPDFPath_GetPathSegment(obj.raw, i)
            x, y = ctypes.c_float(), ctypes.c_float()
            raw.FPDFPathSegment_GetPoint(segment, ctypes.byref(x), ctypes.byref(y))
            fx, fy = frame.point(*point(form, a * x.value + c * y.value + e, b * x.value + d * y.value + f))
            px, py = fx, height - fy
            kind = raw.FPDFPathSegment_GetType(segment)
            if kind == raw.FPDF_SEGMENT_MOVETO:
                if fill_only:
                    _filled(subpath, height, horizontal, vertical, shades)
                start = (px, py)
                points = [start]
                subpath = [start]
                continue
            subpath.append((px, py))
            if fill_only:
                continue
            if points:
                _piece(points[-1], (px, py), height, horizontal, vertical, kind == raw.FPDF_SEGMENT_LINETO)
            points.append((px, py))
            if raw.FPDFPathSegment_GetClose(segment) and start is not None:
                _piece((px, py), start, height, horizontal, vertical, True)
        if fill_only:
            _filled(subpath, height, horizontal, vertical, shades)
        if box is not None:
            x0, y0, x1, y1 = box
            horizontal[before[0]:] = _shown(horizontal[before[0]:], y0, y1, x0, x1)
            for rule in vertical[before[1]:]:
                if x0 - STRAIGHT <= rule.pos <= x1 + STRAIGHT:
                    cut.extend((edge, rule.pos) for edge in (y0, y1) if rule.start < edge - SNAP and rule.end > edge + SNAP)
            vertical[before[1]:] = _shown(vertical[before[1]:], x0, x1, y0, y1)
            shades[before[2]:] = [part for s in shades[before[2]:]
                                  if (part := (max(s[0], x0), max(s[1], y0), min(s[2], x1), min(s[3], y1))) and part[0] < part[2] and part[1] < part[3]]
        # A single closed stroke with four straight sides and curved corners.
        # The short straight parts alone can leave a word outside the grid.
        if (stroke.value and count > 5 and len(subpath) == count
                and len(horizontal) == before[0] + 2 and len(vertical) == before[1] + 2
                and raw.FPDFPathSegment_GetClose(segment)):
            left, right = sorted(v.pos for v in vertical[-2:])
            top, bottom = sorted(h.pos for h in horizontal[-2:])
            if (all(left < h.start < h.end < right for h in horizontal[-2:])
                    and all(top < v.start < v.end < bottom for v in vertical[-2:])):
                frames.append((left, top, right, bottom))
    vertical = _merge(vertical)
    horizontal.extend(_cut_edges(cut, _merge(horizontal), vertical))
    horizontal = _merge(horizontal + _shaded_rows(shades, vertical))
    ends, sides = _filled_border(shades, horizontal, vertical, atoms)
    if vertical and (frames or shades) and any(a.text == "?" for a in atoms):
        for frame in frames + _clipped_frames(shades):
            if _one_row(frame, [], horizontal, vertical, atoms=atoms, framed=True):
                left, top, right, bottom = frame
                ends.extend([Rule(top, left, right), Rule(bottom, left, right)])
                sides.extend([Rule(left, top, bottom), Rule(right, top, bottom)])
    return (_merge(horizontal + ends), _merge(vertical + sides)) if ends else (horizontal, vertical)


def _shown(rules: list[Rule], low: float, high: float, start: float, end: float) -> list[Rule]:
    """The parts of rulings that a clipping box shows: it runs from ``low`` to ``high`` across them, ``start`` to ``end`` along them."""
    return [Rule(r.pos, max(r.start, start), min(r.end, end)) for r in rules
            if low - STRAIGHT <= r.pos <= high + STRAIGHT and min(r.end, end) - max(r.start, start) > 0]


def _cut_edges(cut: list[tuple[float, float]], horizontal: list[Rule], vertical: list[Rule]) -> list[Rule]:
    """The closing lines of grids that a clipping path cuts across, as at the end of a page's part of a long page: where it
    cuts two or more column lines of one grid at one height, that height, as wide as the grid's nearest row line."""
    out = []
    for edge in sorted({y for y, _ in cut}):
        columns = [v for v in vertical if any(abs(y - edge) <= SNAP and abs(x - v.pos) <= SNAP for y, x in cut)]
        rows = [h for h in horizontal if sum(h.start - SNAP <= v.pos <= h.end + SNAP and v.start - SNAP <= h.pos <= v.end + SNAP
                                             for v in columns) >= 2]
        if rows and not any(abs(h.pos - edge) <= SNAP for h in rows + out):
            nearest = min(rows, key=lambda h: abs(h.pos - edge))
            out.append(Rule(edge, nearest.start, nearest.end))
    return out


def _shaded_rows(shades, vertical: list[Rule]) -> list[Rule]:
    """Row lines drawn by shading alone: the top and bottom edges of a shaded box whose left and right edges each lie
    on a vertical ruling that runs along the whole box, so that it fills cells of the grid's columns (a shaded row or
    cell, as Word draws it). A shaded box off the columns (a highlight, a box around one line of text) draws no line."""
    def on_column(x, top, bottom):
        return any(abs(v.pos - x) <= SNAP and v.start <= top + SNAP and v.end >= bottom - SNAP for v in vertical)

    return [Rule(y, x0, x1) for x0, y0, x1, y1 in shades
            if on_column(x0, y0, y1) and on_column(x1, y0, y1) for y in (y0, y1)]


def _clipped_frames(shades):
    """A browser can clip the same fill to each of the four edges of a rounded border."""
    strips = [tuple(round(v, 1) for v in box) for box in shades]
    across = [(l, t, r, b) for l, t, r, b in strips if 0 < b - t <= THIN_FILL and r - l > 2 * MIN_GAP]
    down = [(l, t, r, b) for l, t, r, b in strips if 0 < r - l <= THIN_FILL and b - t > 2 * MIN_GAP]
    bottoms = {(l, r, b) for l, _, r, b in across}
    rights = {(t, r, b) for _, t, r, b in down}
    lefts = {}
    for l, t, _, b in down:
        lefts.setdefault((l, t), set()).add(b)
    return [(l, t, r, b) for l, t, r, _ in across for b in lefts.get((l, t), ())
            if (l, r, b) in bottoms and (t, r, b) in rights]


def _filled_border(shades, horizontal: list[Rule], vertical: list[Rule], atoms=()) -> tuple[list[Rule], list[Rule]]:
    """The outer lines of a grid whose border is a filled shape and not a line: a ring, a box behind the table, or its
    shadow, as browsers draw rounded and mixed borders. The shape alone says nothing, since cards, charts and highlights
    are filled too. It is a border where the grid fills it: column lines run from its top to its bottom, and a row line
    runs across it, or stops short of it by the same small space on both sides. The column lines may break off only over
    a merged row between two row lines: elsewhere the shape is a background behind several tables, and closing it would
    join them. A table of one row has no row line to go by: see ``_one_row``."""
    ends: list[Rule] = []
    sides: list[Rule] = []
    closed = []
    boxes = {tuple(round(v, 1) for v in shade) for shade in shades}
    boxes = [box for box in boxes if box[2] - box[0] > 2 * MIN_GAP and box[3] - box[1] > 2 * MIN_GAP]
    for x0, y0, x1, y1 in boxes:
        rows = [h for h in horizontal if y0 + MIN_GAP < h.pos < y1 - MIN_GAP and abs((h.start - x0) - (x1 - h.end)) <= THIN_FILL
                and -THIN_FILL <= h.start - x0 <= 2 * MIN_GAP]
        columns = [v for v in vertical if x0 + MIN_GAP < v.pos < x1 - MIN_GAP and v.start >= y0 - THIN_FILL and v.end <= y1 + THIN_FILL]
        if not rows or not columns:
            continue
        top, bottom = min(v.start for v in columns), max(v.end for v in columns)
        if top - y0 > THIN_FILL or y1 - bottom > THIN_FILL or _broken(columns, [h.pos for h in rows]):
            continue
        left, right = min(h.start for h in rows), max(h.end for h in rows)
        ends += [Rule(top, left, right), Rule(bottom, left, right)]
        sides += [Rule(left, top, bottom), Rule(right, top, bottom)]
        closed.append((x0, x1, _positions([v.pos for v in columns]), left, right))
    questions = bool(vertical and len(boxes) >= 2 and any(a.text == "?" for a in atoms))
    for box in boxes if closed or questions else ():
        if (found := _one_row(box, closed, horizontal, vertical, boxes if questions else (), atoms)) is not None:
            top, bottom, left, right = found
            ends += [Rule(top, left, right), Rule(bottom, left, right)]
            sides += [Rule(left, top, bottom), Rule(right, top, bottom)]
    return ends, sides


def _one_row(box, closed, horizontal: list[Rule], vertical: list[Rule], boxes=(), atoms=(), *,
             framed=False) -> tuple[float, float, float, float] | None:
    """The edges (top, bottom, left, right) of a framed table of one row. No row line inside can
    show that the shape is a border. Look for a matching table on the page (``closed``), or a thin frame around an
    answered question. Every column line runs from the shape's top to its bottom, and no line crosses it."""
    x0, y0, x1, y1 = box
    if any(y0 + THIN_FILL < h.pos < y1 - THIN_FILL and min(h.end, x1) - max(h.start, x0) > MIN_PIECE for h in horizontal):
        return None
    columns = [v for v in vertical if x0 + MIN_GAP < v.pos < x1 - MIN_GAP and v.end > y0 + THIN_FILL and v.start < y1 - THIN_FILL]
    if not columns or any(abs(v.start - y0) > THIN_FILL or abs(v.end - y1) > THIN_FILL for v in columns):
        return None
    places = _positions([v.pos for v in columns])
    for start, end, others, left, right in closed:
        if (abs(start - x0) <= SNAP and abs(end - x1) <= SNAP and len(others) == len(places)
                and all(abs(a - b) <= SNAP for a, b in zip(others, places))):
            return min(v.start for v in columns), max(v.end for v in columns), left, right
    # Two nested outlines give the inner and outer edges of a thin border. A single fill
    # could just be a shaded card. Use the inner edge for the cells.
    framed = framed or any(0 < x0 - l <= THIN_FILL and 0 < y0 - t <= THIN_FILL
                           and 0 < r - x1 <= THIN_FILL and 0 < b - y1 <= THIN_FILL for l, t, r, b in boxes)
    if framed and question_rows([x0, *places, x1], [y0, y1], atoms):
        return y0, y1, x0, x1
    return None


def question_rows(xs, ys, atoms) -> bool:
    """Each row has a question in the same outside column and a separate answer in another column."""
    if len(xs) < 3 or len(ys) < 2:
        return False
    questions = {0, len(xs) - 2}
    answers = set(range(len(xs) - 1))
    for top, bottom in zip(ys, ys[1:]):
        row = [a for a in atoms if not a.is_space and top < a.cy < bottom and xs[0] < a.cx < xs[-1]]
        if any(a.x0 + .5 < x < a.x1 - .5 for a in row for x in xs[1:-1]):
            return False
        cells = ["".join(a.text for a in row if left <= a.cx < right) for left, right in zip(xs, xs[1:])]
        questions &= {i for i, text in enumerate(cells) if "?" in text and any(c.isalpha() for c in text)}
        answers &= {i for i, text in enumerate(cells) if "?" not in text and any(c.isalnum() for c in text)}
        if not questions or not answers:
            return False
    return True


def _broken(columns: list[Rule], rows: list[float]) -> bool:
    """Whether column lines, taken together, stop and start again anywhere but around a merged row."""
    reached = None
    for rule in sorted(columns, key=lambda v: v.start):
        if reached is not None and rule.start - reached > THIN_FILL and not all(
                any(abs(end - row) <= THIN_FILL for row in rows) for end in (reached, rule.start)):
            return True
        reached = rule.end if reached is None else max(reached, rule.end)
    return False


def _filled(points, height, horizontal, vertical, shades=None) -> None:
    """A filled, unstroked subpath: a ruling along its centre when thin; when it is shading, its box goes to shades."""
    if len(points) < 2:
        return
    x0, x1 = min(p[0] for p in points), max(p[0] for p in points)
    y0, y1 = height - max(p[1] for p in points), height - min(p[1] for p in points)
    w, h = x1 - x0, y1 - y0
    if h <= THIN_FILL and w >= MIN_PIECE and w >= h:
        horizontal.append(Rule((y0 + y1) / 2, x0, x1))
    elif w <= THIN_FILL and h >= MIN_PIECE:
        vertical.append(Rule((x0 + x1) / 2, y0, y1))
    elif shades is not None and h > THIN_FILL and w >= MIN_PIECE:
        shades.append((x0, y0, x1, y1))


def _piece(p, q, height, horizontal, vertical, straight: bool) -> None:
    if not straight:
        return
    (x0, y0), (x1, y1) = p, q
    y0, y1 = height - y0, height - y1
    if abs(y1 - y0) <= STRAIGHT and abs(x1 - x0) >= MIN_PIECE:
        horizontal.append(Rule((y0 + y1) / 2, min(x0, x1), max(x0, x1)))
    elif abs(x1 - x0) <= STRAIGHT and abs(y1 - y0) >= MIN_PIECE:
        vertical.append(Rule((x0 + x1) / 2, min(y0, y1), max(y0, y1)))


def _merge(rules: list[Rule]) -> list[Rule]:
    """Snap rulings to shared positions and join collinear pieces."""
    out: list[Rule] = []
    for rule in sorted(rules, key=lambda r: (r.pos, r.start)):
        for other in reversed(out[-50:]):
            if abs(other.pos - rule.pos) <= SNAP and rule.start <= other.end + JOIN and rule.end >= other.start - JOIN:
                other.start, other.end = min(other.start, rule.start), max(other.end, rule.end)
                break
        else:
            out.append(Rule(rule.pos, rule.start, rule.end))
    return out


def _positions(values: list[float]) -> list[float]:
    out: list[float] = []
    for v in sorted(values):
        if not out or v - out[-1] > MIN_GAP:
            out.append(v)
    return out


def _assign(rules: list[Rule], positions: list[float]) -> list[Rule]:
    """Each ruling moved onto its nearest grid position (within MIN_GAP), so it counts for that line only."""
    out = []
    for r in rules:
        nearest = min(positions, key=lambda p: abs(p - r.pos))
        if abs(nearest - r.pos) <= MIN_GAP:
            out.append(Rule(nearest, r.start, r.end))
    return out


def _covered(rules: list[Rule], pos: float, lo: float, hi: float) -> bool:
    need = COVER * (hi - lo)
    covered = sum(max(0.0, min(r.end, hi) - max(r.start, lo)) for r in rules if abs(r.pos - pos) <= 0.01)
    return covered >= need


def find_tables(horizontal: list[Rule], vertical: list[Rule], *, require_closed: bool = False,
                boxes: list[list[float]] | None = None) -> list[Table]:
    """Tables from intersecting rulings, with optional isolated closed rectangles for forms."""
    lines = [("h", r) for r in horizontal] + [("v", r) for r in vertical]
    parent = list(range(len(lines)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (ki, ri) in enumerate(lines):
        if ki != "h":
            continue
        for j, (kj, rj) in enumerate(lines):
            if kj == "v" and rj.start - SNAP <= ri.pos <= rj.end + SNAP and ri.start - SNAP <= rj.pos <= ri.end + SNAP:
                parent[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(lines)):
        groups.setdefault(root(i), []).append(i)
    tables = []
    for members in groups.values():
        hs = [lines[i][1] for i in members if lines[i][0] == "h"]
        vs = [lines[i][1] for i in members if lines[i][0] == "v"]
        if len(hs) < 2 or len(vs) < 2:
            continue
        if boxes is not None and len(hs) == len(vs) == 2:
            closed = _grid(hs, vs, require_closed=True)
            if closed is not None:
                boxes.append(closed.bbox)
        opened = [] if require_closed else _open_sides(hs, vs)
        table = _grid(hs, vs + opened, require_closed=require_closed)
        if table is not None:
            if opened and table.rows:
                table.flags.append("table_open_sides_closed")
            tables.append(table)
    return tables


OPEN_SIDE = 8.0  # pt: a grid's top and bottom rulings running this far past its outer vertical leave an open column


def _open_sides(hs: list[Rule], vs: list[Rule]) -> list[Rule]:
    """Closing verticals for a grid drawn with open sides (F10): when its top and bottom rulings both run at least
    OPEN_SIDE past the outermost vertical on a side, and end together (within SNAP), the column they bound holds
    cells too. A vertical is added at their end, from the top ruling to the bottom one."""
    top, bottom = min(hs, key=lambda r: r.pos), max(hs, key=lambda r: r.pos)
    left, right = min(v.pos for v in vs), max(v.pos for v in vs)
    added = []
    for end_of, outer, sign in ((lambda r: r.start, left, -1), (lambda r: r.end, right, 1)):
        ends = [end_of(top), end_of(bottom)]
        if all(sign * (e - outer) >= OPEN_SIDE for e in ends) and abs(ends[0] - ends[1]) <= SNAP:
            x = (ends[0] + ends[1]) / 2
            added.append(Rule(x, top.pos, bottom.pos))
    return added


def _grid(hs: list[Rule], vs: list[Rule], *, require_closed: bool) -> Table | None:
    ys = _positions([r.pos for r in hs])
    xs = _positions([r.pos for r in vs])
    if len(ys) < 2 or len(xs) < 2:
        return None
    hs, vs = _assign(hs, ys), _assign(vs, xs)
    if require_closed:
        # A short outer stroke can attach to a real grid and create an extra band.
        # Count joined segments on each outer edge once, using the same support as cell edges.
        outer_h, outer_v = _merge(hs), _merge(vs)
        if not (all(_covered(outer_h, y, xs[0], xs[-1]) for y in (ys[0], ys[-1]))
                and all(_covered(outer_v, x, ys[0], ys[-1]) for x in (xs[0], xs[-1]))):
            return None
    rows, cols = len(ys) - 1, len(xs) - 1
    parent = {(r, c): (r, c) for r in range(rows) for c in range(cols)}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols and not _covered(vs, xs[c + 1], ys[r], ys[r + 1]):
                parent[root((r, c))] = root((r, c + 1))
            if r + 1 < rows and not _covered(hs, ys[r + 1], xs[c], xs[c + 1]):
                parent[root((r, c))] = root((r + 1, c))
    merged: dict[tuple, list[tuple[int, int]]] = {}
    for key in parent:
        merged.setdefault(root(key), []).append(key)
    flags: list[str] = []
    spans = []
    for cells in merged.values():
        r0, r1 = min(r for r, _ in cells), max(r for r, _ in cells)
        c0, c1 = min(c for _, c in cells), max(c for _, c in cells)
        if len(cells) != (r1 - r0 + 1) * (c1 - c0 + 1):
            flags.append("table_grid_unresolved")
        spans.append((r0, r1, c0, c1))
    if "table_grid_unresolved" in flags:
        # Word tables often give each row its own column boundaries; a global grid then needs
        # merges that are not rectangles. Read the rows one by one instead.
        return _rows_independent(hs, vs, xs, ys)
    if len(spans) < 2 or cols < 2 and all(c1 == c0 for _, _, c0, c1 in spans):
        return Table([xs[0], ys[0], xs[-1], ys[-1]], [], ["table_single_column"])
    by_start = {(r0, c0): (r0, r1, c0, c1) for r0, r1, c0, c1 in spans}
    covered = {(r, c): (r0, c0) for r0, r1, c0, c1 in spans for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)}
    grid_rows = []
    for r in range(rows):
        row = []
        for c in range(cols):
            origin = covered[(r, c)]
            r0, r1, c0, c1 = by_start[origin]
            if origin == (r, c):
                row.append({"box": [xs[c0], ys[r0], xs[c1 + 1], ys[r1 + 1]], "colspan": c1 - c0 + 1, "rowspan": r1 - r0 + 1, "placeholder": False, "col": c})
            elif r > r0 and c == c0:
                row.append({"box": None, "colspan": c1 - c0 + 1, "rowspan": 1, "placeholder": True, "col": c})
        grid_rows.append(row)
    return Table([xs[0], ys[0], xs[-1], ys[-1]], grid_rows, flags, list(xs))


def _rows_independent(hs: list[Rule], vs: list[Rule], xs: list[float], ys: list[float]) -> Table:
    """A table read row by row: each band between full-width rulings gets its own columns, and
    there are no row spans. When even that fails, the grid stays unresolved."""
    left, right = xs[0], xs[-1]
    width = right - left
    full = [y for y in ys if sum(max(0.0, min(r.end, right) - max(r.start, left)) for r in hs if abs(r.pos - y) <= 0.01) >= FULL_ROW * width]
    bands = list(zip(full, full[1:]))
    rows = []
    for top, bottom in bands:
        cuts = [x for x in xs if _covered(vs, x, top, bottom)]
        if len(cuts) < 2 or abs(cuts[0] - left) > MIN_GAP or abs(cuts[-1] - right) > MIN_GAP:
            return Table([left, ys[0], right, ys[-1]], [], ["table_grid_unresolved"])
        row = []
        for c, (x0, x1) in enumerate(zip(cuts, cuts[1:])):
            span = sum(1 for x in xs if x0 - MIN_GAP <= x < x1 - MIN_GAP)
            row.append({"box": [x0, top, x1, bottom], "colspan": max(span, 1), "rowspan": 1, "placeholder": False, "col": xs.index(min(xs, key=lambda v: abs(v - x0)))})
        for y in (y for y in ys if top + MIN_GAP < y < bottom - MIN_GAP):
            covered = [k for k, (x0, x1) in enumerate(zip(cuts, cuts[1:])) if _covered(hs, y, x0, x1)]
            groups: list[list[int]] = []
            for k in covered:
                if groups and groups[-1][1] == k - 1 and not _covered(vs, cuts[k], top, y) and _covered(hs, y, cuts[k] - SNAP, cuts[k] + SNAP):
                    groups[-1][1] = k
                else:
                    groups.append([k, k])
            if groups := [g for g in groups if g[1] > g[0]]:
                row[0]["under"] = (y, covered, groups)
                break
        rows.append(row)
    if len(rows) < 1 or max(len(r) for r in rows) < 2:
        return Table([left, ys[0], right, ys[-1]], [], ["table_grid_unresolved"])
    return Table([left, ys[0], right, ys[-1]], rows, ["table_rows_independent"], list(xs))


def _release_unruled_body(table: Table, inside: list[Atom]) -> Table:
    """A table drawn with ruled columns and a ruled header but **no rules between its body rows** comes out of the
    grid as one tall row. Such a row is not a cell: the table stops above it, and its text lines are left to the
    side-by-side row pass (D3c), which continues a ruled table's columns over unruled rows. A row counts as tall when
    one of its cells holds at least ``UNRULED_BODY_LINES`` text rows of the layer."""
    if len(table.rows) < 2 or "tableformer_proposed" in table.flags or table.ink is not None:
        return table
    last = table.rows[-1]
    boxes = [cell["box"] for cell in last if cell["box"] and not cell["placeholder"]]
    if not boxes or any(cell["rowspan"] != 1 for cell in last):
        return table
    top = min(b[1] for b in boxes)
    heights = sorted(a.y1 - a.y0 for a in inside if not a.is_space)
    if not heights:
        return table
    median = heights[len(heights) // 2]
    deep: list[set[int]] = []  # per tall cell: its text rows, as baselines in units of half a text height
    for box in boxes:
        mine = [a for a in inside if not a.is_space and _within(a, box, 0.0)]
        found = _text_rows(mine, median) if mine else []
        if len(found) >= UNRULED_BODY_LINES:
            deep.append({round((sum(a.y0 + a.y1 for a in r) / (2 * len(r))) / (median / 2)) for r in found})
    if not deep:
        return table
    lines = _text_rows([a for a in inside if not a.is_space and any(_within(a, box, 0.0) for box in boxes)], median)
    texts = [logical_text(r)[0] for r in lines]
    words = [w for t in texts for w in t.split()]
    # Unruled rows run across the columns: two cells hold the same text rows. One tall cell alone (a wrapped
    # paragraph in a ruled row) is a cell, unless it is mostly bare numbers: a block of values with no rules.
    if (not any(len(a & b) >= UNRULED_BODY_LINES - 1 for i, a in enumerate(deep) for b in deep[i + 1:])
            and 2 * sum(bool(_BARE_NUMBER.match(w)) for w in words) < len(words)):
        return table
    # A body of rows carries values: at least half its text lines hold a digit. Side-by-side wrapped text does not.
    if 2 * sum(any(ch.isdigit() for ch in t) for t in texts) < len(texts):
        return table
    return Table([table.bbox[0], table.bbox[1], table.bbox[2], top], table.rows[:-1], [*table.flags, "table_body_unruled"], table.xs, table.ink, table.points)


def _rows_from_text(table: Table, inside: list[Atom]) -> Table:
    """Statistics tables rule their columns and their header but not their body's rows: the body closes as one tall row. Its
    frame says where it ends and its columns are known, so each of its text lines is a row. Only for a body of numbers: at
    least ``UNRULED_BODY_LINES`` text lines, half of them with bare numbers in two columns or more, or a short final
    body with a separate label and aligned figures on every line (``_short_number_rows``). A cell that spans columns
    of the header is cut at them; a heading that crosses one, a year alone on its line too, stays whole in its own row. A
    row of numbers that crosses one says the columns are not those of the header: the table stays as it was. A row with more
    ruled rows below it is cut only if it has no label of its own: a timetable's row holds many lines and is one row."""
    if table.ink is not None or not table.xs or "tableformer_proposed" in table.flags:
        return table
    out, cut, points, seen = [], False, {}, set()
    short = False
    for row in table.rows:
        lines = _body_lines(table, row, inside)
        if not lines or row is not table.rows[-1] and _one_label(table, lines):
            out.append(row)
            continue
        cut = True
        short |= len(lines) < UNRULED_BODY_LINES
        seen.update(id(a) for line in lines for word in line for a in word)
        middles = [sum(a.y0 + a.y1 for w in line for a in w) / (2 * sum(map(len, line))) for line in lines]
        heads = _row_heads(table, lines)
        starts = [k for k, head in enumerate(heads) if head]
        edges = [row[0]["box"][1], *((middles[k - 1] + middles[k]) / 2 for k in starts[1:]), row[0]["box"][3]]
        made: list[list[dict]] = [[] for _ in starts]
        for cell in row:
            first, last = cell["col"], cell["col"] + cell["colspan"]
            columns = list(zip(range(first, last), table.xs[first:], table.xs[first + 1:]))

            def fits(words):
                return any(x0 - INSIDE <= words[0][0].x0 and words[-1][-1].x1 <= x1 + INSIDE for _, x0, x1 in columns)

            mine = [_runs([w for w in line if cell["box"][0] <= _middle(w) < cell["box"][2]]) for line in lines]
            if not all(fits(run) for line, runs in zip(lines, mine) if len(line) > 1 for run in runs if len(run) == 1 and _bare(run[0])):
                return table
            grouped = [[run for runs in mine[a:b] for run in runs] for a, b in zip(starts, [*starts[1:], len(lines)])]
            for (y0, y1), runs, cells in zip(zip(edges, edges[1:]), grouped, made):
                # A row of figures keeps its columns when its label runs into one of them; the label is made whole below.
                whole = not all(map(fits, runs)) and sum(_bare(word) for run in runs for word in run) < 2
                cells += [{"box": [x0, y0, x1, y1], "colspan": span, "rowspan": 1, "placeholder": False, "col": c, "unruled": True}
                          for c, span, x0, x1 in ([(first, cell["colspan"], cell["box"][0], cell["box"][2])] if whole else [(c, 1, x0, x1) for c, x0, x1 in columns])]
        for a, b, cells in zip(starts, [*starts[1:], len(lines)], made):
            y0, y1 = cells[0]["box"][1], cells[0]["box"][3]
            out.append(_phrases_whole(table.xs, cells, lines[a:b], points))
            # A mark that stands high or low goes with its line, not to the row its own place is in. A letter on a column
            # line, or so near one that no cell would have it, goes to the cell its middle is in.
            for atom in (atom for line in lines[a:b] for word in line for atom in word if id(atom) not in points):
                box = next((c["box"] for c in out[-1] if c["box"][0] <= atom.cx < c["box"][2]), None)
                if box and not _within(atom, [box[0], y0, box[2], y1], INSIDE):
                    points[id(atom)] = (min(max(atom.cx, box[0] + INSIDE), box[2] - INSIDE), (y0 + y1) / 2)
    if not cut:
        return table
    out = [part for row in out for part in _under_headings(row)]
    kept = _words_whole([a for a in inside if id(a) not in seen], [cell["box"] for row in out for cell in row if cell["box"]])
    flags = [*table.flags, "table_body_unruled", "table_rows_unruled"]
    if short:
        flags.append("table_short_number_rows")
    return Table(table.bbox, out, flags, table.xs, table.ink, {**kept, **points})


def _figure_lines(lines: list[list[Atom]], xs: list[float], continuous: set[int]) -> list[int]:
    """Find three consecutive columns of single figures that agree on every baseline."""
    by_column: dict[int, list[int]] = {}
    for col in continuous:
        hits = []
        has_digit = False
        for j, line in enumerate(lines):
            atoms = [a for a in line if xs[col] <= a.cx < xs[col + 1]]
            if not atoms:
                continue
            words = visual_words(atoms)
            if (len(words) != 1 or not _bare(words[0])
                    or any(a.x0 < xs[col] - INSIDE or a.x1 > xs[col + 1] + INSIDE for a in atoms)):
                break
            hits.append(j)
            has_digit |= any(a.text.isdigit() for a in atoms)
        else:
            if has_digit and len(hits) >= UNRULED_BODY_LINES:
                by_column[col] = hits
    # An isolated column of codes can line up with the first line of each name.
    anchors = sorted({j for c, hits in by_column.items() if c - 1 in by_column or c + 1 in by_column for j in hits})
    # Three adjacent columns must agree on every row. A sparse neighbour may leave blanks.
    full = {col for col, hits in by_column.items() if hits == anchors}
    return anchors if any(c - 1 in full and c + 1 in full for c in full) else []


def _figure_groups(lines: list[list[Atom]], anchors: list[int], height: float, xs: list[float]) -> list[int]:
    """Wrapped names can be centred on their figures, or end on them with a code starting each name."""
    mid = [sum(a.cy for a in line) / len(line) for line in lines]

    # A low combining mark can appear as a second copy of its letter just below the baseline.
    def low_copy(i: int, j: int) -> bool:
        if len(lines[j]) != 1 or mid[j] - mid[i] >= height:
            return False
        mark = lines[j][0]
        return mark.text[0].isalpha() and any(a.text == mark.text and abs(a.cx - mark.cx) < INSIDE for a in lines[i])

    stops = anchors[1:] + [len(lines)]
    if anchors[0] == 0 and all(low_copy(i, j) for i, stop in zip(anchors, stops) for j in range(i + 1, stop)):
        return anchors + [len(lines)]
    starts = [0]
    for i, stop in zip(anchors, stops):
        # The first label line fixes the other end of a centred label. The next figure is off limits.
        target = 2 * mid[i] - mid[starts[-1]]
        end = min(range(i, stop), key=lambda j: abs(mid[j] - target))
        if abs(mid[end] - target) > height / 4:
            break
        starts.append(end + 1)
    if len(starts) == len(anchors) + 1 and starts[-1] == len(lines):
        return starts
    ends = [0] + [i + 1 for i in anchors]
    if ends[-1] == len(lines):
        for edge, label in ((0, 1), (len(xs) - 2, len(xs) - 3)):
            if (all(any(xs[edge] <= a.cx < xs[edge + 1] and a.text.isalnum() for a in lines[i]) for i in ends[1:-1])
                    and all(any(xs[label] <= a.cx < xs[label + 1] and a.text.isalpha() for a in line) for line in lines)):
                return ends
    return []


def _stacked_rows(table: Table, inside: list[Atom]) -> Table:
    """When label lines outnumber figures or only the labels are ruled, try the repeated figure columns."""
    xs = table.xs
    if len(xs) < 6 or table.ink is not None or "tableformer_proposed" in table.flags:
        return table
    for i, row in enumerate(table.rows[1:], 1):
        if any(not c["box"] for c in row) or not any(c["rowspan"] > 1 or c["colspan"] > 1 for c in row):
            continue
        # Require uninterrupted figure columns down to the foot of the frame.
        continuous = {col for c in row if i + c["rowspan"] == len(table.rows)
                      for col in range(c["col"], c["col"] + c["colspan"])}
        if len(continuous) < 3 or len(table.rows) - i >= UNRULED_BODY_LINES:
            continue
        top = row[0]["box"][1]
        ink = [a for a in inside if not a.is_space and a.cy >= top]
        if len(ink) < 3 * UNRULED_BODY_LINES:
            continue
        height = sorted(a.height for a in ink)[len(ink) // 2]
        lines = _text_rows(ink, height)
        if len(lines) < UNRULED_BODY_LINES:
            continue
        anchors = _figure_lines(lines, xs, continuous)
        if not anchors or len(lines) == len(anchors) or any(not any(a.text.isdigit() for a in lines[j]) for j in anchors):
            continue
        groups = _figure_groups(lines, anchors, height, xs)
        if not groups:
            continue
        if not all(any(a.text.isalpha() for line in lines[start:end] for a in line) for start, end in zip(groups, groups[1:])):
            continue
        cuts = [top] + [(max(a.cy for a in lines[j - 1]) + min(a.cy for a in lines[j])) / 2
                        for j in groups[1:-1]] + [table.bbox[3]]
        if any(lines[start][0].cy < y0 + INSIDE or lines[end - 1][-1].cy > y1 - INSIDE
               for start, end, y0, y1 in zip(groups, groups[1:], cuts, cuts[1:])):
            continue  # every character must remain inside its row
        if any(lines[start][0].cy < c["box"][1] < lines[end - 1][-1].cy
               for tail in table.rows[i + 1:] for c in tail if c["box"] for start, end in zip(groups, groups[1:])):
            continue  # a printed label boundary cuts the proposed row
        rows = table.rows[:i] + [[{"box": [x0, y0, x1, y1], "col": col, "colspan": 1, "rowspan": 1,
                                   "placeholder": False, "unruled": True}
                                  for col, (x0, x1) in enumerate(zip(xs, xs[1:]))] for y0, y1 in zip(cuts, cuts[1:])]
        points = _words_whole(inside, [c["box"] for r in rows for c in r if c["box"]])
        return Table(table.bbox, rows, [*table.flags, "table_body_unruled", "table_rows_unruled"], xs, table.ink, points)
    return table


def _words_whole(atoms: list[Atom], boxes: list[list[float]]) -> dict[int, tuple[float, float]]:
    """The place of a header's characters, by word: all of a word's in the cell with most of it, also one on a column line."""
    ink = sorted((a for a in atoms if not a.is_space), key=lambda a: a.height)
    points: dict[int, tuple[float, float]] = {}

    def home(a):
        return next((i for i, b in enumerate(boxes) if b[0] <= a.cx < b[2] and b[1] <= a.cy <= b[3]), None)

    def parts(word):
        """The word, or two columns' own texts that stand closer than a space: the gap over the column line is wider than its others."""
        pairs = [(home(a) == home(b), b.x0 - a.x1) for a, b in zip(word, word[1:])]
        usual = max((gap for same, gap in pairs if same), default=0.0)
        cuts = [0, *(k for k, (same, gap) in enumerate(pairs, 1) if not same and gap > max(usual, 0.0) + 0.02 * word[0].height), len(word)]
        return [word[a:b] for a, b in zip(cuts, cuts[1:])]

    for word in (part for line in (_text_rows(ink, ink[len(ink) // 2].height) if ink else []) for word in visual_words(line) for part in parts(word)):
        homes = [home(a) for a in word]
        held = Counter(i for i in homes if i is not None)
        if held:
            box = boxes[max(held, key=held.get)]
            points.update((id(a), ((box[0] + box[2]) / 2, a.cy)) for a in word if box[1] <= a.cy <= box[3])
    return points


def _phrases_whole(xs: list[float], cells: list[dict], lines: list[list[list[Atom]]], points: dict) -> list[dict]:
    """The cells of one row read from text, with every phrase that runs over a column line whole in one cell: over the columns
    it covers, or, where another column holds text of its own in this row, in the column that holds most of it. ``points``
    gets the place of the phrase's characters."""
    def column(x):
        return next((c for c in range(len(xs) - 1) if xs[c] <= x < xs[c + 1]), None)

    def crosses(letters):
        return len({next((i for i, cell in enumerate(cells) if cell["box"][0] <= a.cx < cell["box"][2]), None) for a in letters}) > 1

    def apart(run):
        # Two columns' own texts can stand as close as words: no word is cut, and the gaps over the column lines are
        # several, or not as wide as the run's other gaps.
        if any(map(crosses, run)):
            return False
        over, between = [], []
        for left, right in zip(run, run[1:]):
            (over if crosses([left[-1], right[0]]) else between).append(right[0].x0 - left[-1].x1)
        height = run[0][0].y1 - run[0][0].y0
        if any(crosses([left[-1], right[0]]) and {_script(left), _script(right)} == {"hebrew", "arabic"} for left, right in zip(run, run[1:])):
            return True
        return len(over) > 1 or bool(between) and abs(over[0] - sorted(between)[len(between) // 2]) > 0.1 * height

    def crossing():
        phrases = []
        for line in lines:
            runs = _runs(line)
            heading = not any(len(run) == 1 and _bare(run[0]) for run in runs)  # no figures on the line
            figures = {column(_middle(word)) for word in line if _bare(word) and not crosses(word)}
            for run in runs:
                if heading and crosses([a for word in run for a in word]) and not apart(run):
                    phrases.append(run)
                    continue
                if len(line) > 1 and not any(a.text.isalpha() for word in run for a in word):
                    continue
                pieces: list[list[list[Atom]]] = [[]]  # the run without the figures that stand in one column
                for word in run:
                    if _bare(word) and any(a.text.isdigit() for a in word) and not crosses(word):
                        pieces.append([])
                    else:
                        pieces[-1].append(word)
                for piece in filter(None, pieces):
                    # Cut inside a word, or running into a column that has a figure of its own on this line.
                    if any(map(crosses, piece)) or crosses([a for word in piece for a in word]) and {column(a.cx) for word in piece for a in word} & figures:
                        phrases.append(piece)
        return phrases

    homes: list[tuple[list[list[Atom]], int]] = []  # each phrase, and the column that is surely its own
    placed: set[int] = set()

    def left(phrase):
        """The phrase, or, where a part of it has its cell already, the words of the rest that are cut: a figure beside it."""
        rest = [word for word in phrase if id(word) not in placed]
        return rest if len(rest) == len(phrase) else [word for word in rest if crosses(word)]

    # A phrase can take columns out of a merged cell: the other text of that cell is then looked at again.
    while phrases := [*filter(None, map(left, crossing()))]:
        placed.update(id(word) for phrase in phrases for word in phrase)
        for phrase in phrases:
            inside = {id(word) for word in phrase}
            others = {column(_middle(word)) for line in lines for word in line if id(word) not in inside}
            held = Counter(c for word in phrase for a in word if (c := column(a.cx)) is not None)
            if not held:
                continue
            home = max(held, key=held.get)
            first = last = home
            while first - 1 in held and first - 1 not in others:
                first -= 1
            while last + 1 in held and last + 1 not in others:
                last += 1
            target = next((cell for cell in cells if cell["col"] <= first and last < cell["col"] + cell["colspan"]), None)
            if target is None:
                y0, y1 = cells[0]["box"][1], cells[0]["box"][3]
                target = {"box": [xs[first], y0, xs[last + 1], y1], "colspan": last - first + 1, "rowspan": 1, "placeholder": False, "col": first, "unruled": True}
                rest = []
                for cell in cells:
                    columns = range(cell["col"], cell["col"] + cell["colspan"])
                    if columns[-1] < first or columns[0] > last:
                        rest.append(cell)
                    else:
                        rest += [{**cell, "box": [xs[c], y0, xs[c + 1], y1], "colspan": 1, "col": c} for c in columns if not first <= c <= last]
                cells = sorted([*rest, target], key=lambda cell: cell["col"])
            homes.append((phrase, home))
    for phrase, home in homes:  # when all cells are set: a later phrase can take a column of an earlier one's cell
        box = next(cell["box"] for cell in cells if cell["col"] <= home < cell["col"] + cell["colspan"])
        points.update((id(a), ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)) for word in phrase for a in word)
    return cells


def _script(word: list[Atom]) -> str | None:
    text = "".join(a.text for a in word)
    return "arabic" if re.search("[\u0621-\u064a\ufb50-\ufdff\ufe70-\ufeff]", text) else "hebrew" if re.search("[\u05d0-\u05ea]", text) else None


def _under_headings(row: list[dict]) -> list[list[dict]]:
    """A header band read row by row, as two rows where the page draws a line under a heading over several of its columns."""
    y, covered, groups = row[0].get("under") or (None, (), ())
    if y is None:
        return [row]
    upper, lower = [], []
    for k, cell in enumerate(row):
        x0, top, x1, bottom = cell["box"]
        group = next((g for g in groups if g[0] <= k <= g[1]), None)
        if k not in covered:
            upper.append({**cell, "rowspan": 2})
            lower.append({"box": None, "colspan": cell["colspan"], "rowspan": 1, "placeholder": True, "col": cell["col"]})
            continue
        lower.append({**cell, "box": [x0, y, x1, bottom]})
        if group is None:
            upper.append({**cell, "box": [x0, top, x1, y]})
        elif k == group[0]:
            over = row[group[0]:group[1] + 1]
            upper.append({**cell, "box": [x0, top, over[-1]["box"][2], y], "colspan": sum(c["colspan"] for c in over)})
    return [upper, lower]


def _one_label(table: Table, lines: list[list[list[Atom]]]) -> bool:
    """Whether the first or the last column holds the label of the whole row, such as a weekday and its date: text on fewer
    than half of the lines, with a word in it or on two lines at most (a column of figures can begin in a later year). Not
    where the column at the other edge names the lines: the sparse one then holds remarks."""
    def held(x0, x1):
        return [[w for w in line if x0 <= _middle(w) < x1] for line in lines if any(x0 <= _middle(w) < x1 for w in line)]

    def words(line):
        return any(not _bare(w) for w in line)

    first, last = held(*table.xs[:2]), held(*table.xs[-2:])
    return any(0 < 2 * len(edge) < len(lines) and (len(edge) <= 2 or any(map(words, edge))) and 2 * sum(map(words, other)) < len(lines)
               for edge, other in ((first, last), (last, first)))


def _row_heads(table: Table, lines: list[list[list[Atom]]]) -> list[bool]:
    """For each text line, whether it begins a row. One phrase in a column the line above fills too, closer to that line than
    rows are to each other, is the rest of a wrapped cell, by the rule of ``heocr.pdf.columns`` for unruled rows."""
    tops = [min(a.y0 for w in line for a in w) for line in lines]
    feet = [max(a.y1 for w in line for a in w) for line in lines]
    runs = [_runs(line) for line in lines]
    held = [{c for w in line for c in range(len(table.xs) - 1) if table.xs[c] <= _middle(w) < table.xs[c + 1]} for line in lines]
    gaps = sorted(tops[k] - feet[k - 1] for k in range(1, len(lines)) if len(runs[k]) > 1)
    usual = gaps[len(gaps) // 2] if len(gaps) >= 2 else 0.0
    heads = [True]
    for k in range(1, len(lines)):
        heads.append(not (usual > 0 and len(runs[k]) == 1 and len(held[k]) == 1 and held[k] <= held[k - 1]
                          and tops[k] - feet[k - 1] < CONTINUATION * usual))
    return heads


def _bare(word: list[Atom]) -> bool:
    return bool(_BARE_NUMBER.match("".join(a.text for a in word)))


def _runs(words: list[list[Atom]]) -> list[list[list[Atom]]]:
    """A row's words, left to right, as numbers that stand alone and phrases: words a space apart, at least one of them text."""
    runs: list[list[list[Atom]]] = []
    for word in words:
        near = runs and word[0].x0 - runs[-1][-1][-1].x1 < RUN_GAP * (word[0].y1 - word[0].y0)
        if near and not (_bare(word) and _bare(runs[-1][-1])):
            runs[-1].append(word)
        else:
            runs.append([word])
    return runs


def _overprinted(words: list[list[Atom]], xs: list[float]) -> list[list[Atom]]:
    """The words of a line, with a figure and a label that only look like one word taken apart: printed one over the other,
    their characters alternate from left to right but the page's stream draws one and then the other; or they touch at a
    column line."""
    out: list[list[Atom]] = []
    for word in words:
        pieces: list[list[Atom]] = []
        if any(a.text.isalpha() for a in word) and any(a.text.isdigit() for a in word):
            for a in sorted(word, key=lambda a: a.index):
                last = pieces[-1][-1] if pieces else None
                turned = last and (a.text.isalpha() and last.text.isdigit() or a.text.isdigit() and last.text.isalpha())
                if last is None or turned or a.index - last.index > 4:  # spaces may stand between two letters of a label
                    pieces.append([a])
                else:
                    pieces[-1].append(a)
        pieces = [sorted(piece, key=lambda a: a.x0) for piece in pieces]
        if len(pieces) == 2 and any(map(_bare, pieces)):
            (_, end), (start, _) = sorted((min(a.x0 for a in piece), max(a.x1 for a in piece)) for piece in pieces)
            if start < end - 0.5 or any(abs(x - (start + end) / 2) <= word[0].height / 2 for x in xs):
                out += pieces
                continue
        out.append(word)
    return sorted(out, key=lambda word: word[0].x0)


def _middle(word: list[Atom]) -> float:
    return (min(a.x0 for a in word) + max(a.x1 for a in word)) / 2


def _short_number_rows(table: Table, row: list[dict], lines: list[list[list[Atom]]], inside: list[Atom], height: float) -> bool:
    """A short body needs a ruled heading for each column and a full set of aligned figures beside each row label.

    Look only below the header, with space between successive lines. A stack of values beside one shared label,
    a wrapped cell or the hours in a timetable gives too little evidence to divide a ruled row.
    """
    if len(lines) < 2 or row is not table.rows[-1] or len(table.rows) not in (2, 3):
        return False
    header = table.rows[-2]
    if len(header) < 3 or len(header) != len(table.xs) - 1:
        return False
    for cell in header:
        if not cell["box"] or cell["colspan"] != 1 or cell["rowspan"] != 1:
            return False
        if not any(not a.is_space and _within(a, cell["box"], 0) for a in inside):
            return False

    # Fit each word wholly under its heading, even when only the header has column rulings.
    columns = [[[] for _ in lines] for _ in header]
    previous = None
    for i, line in enumerate(lines):
        top = min(a.y0 for word in line for a in word)
        if previous is not None and top - previous < 0.25 * height:
            return False
        previous = max(a.y1 for word in line for a in word)
        for word in line:
            k = next((c for c, (x0, x1) in enumerate(zip(table.xs, table.xs[1:]))
                      if x0 - INSIDE <= word[0].x0 and word[-1].x1 <= x1 + INSIDE), None)
            if k is None:
                return False
            columns[k][i].append(word)

    def labels(column):
        return all(any(a.text.isalpha() for word in cell for a in word) for cell in column)

    def figures(column):
        if not all(len(cell) == 1 and _bare(cell[0]) and any(a.text.isdigit() for a in cell[0])
                   and not any(a.text in (":", "/") for a in cell[0]) for cell in column):
            return False
        # Numeric columns can be left-aligned, centered or right-aligned.
        edges = [(word[0].x0, _middle(word), word[-1].x1) for (word,) in column]
        return any(max(xs) - min(xs) <= 0.35 * height for xs in zip(*edges))

    return (labels(columns[0]) and all(map(figures, columns[1:]))
            or labels(columns[-1]) and all(map(figures, columns[:-1])))


def _body_lines(table: Table, row: list[dict], inside: list[Atom]) -> list[list[list[Atom]]]:
    """The text lines, top to bottom and each as its words, of a row that is a whole body of numbers; else nothing."""
    if len(row) < 2 or any(cell["placeholder"] or cell["rowspan"] != 1 or not cell["box"] for cell in row):
        return []
    ink = [a for a in inside if not a.is_space and row[0]["box"][1] <= (a.y0 + a.y1) / 2 < row[0]["box"][3]]
    if not ink:
        return []
    heights = sorted(a.y1 - a.y0 for a in ink)
    height = heights[len(heights) // 2]
    lines = [_overprinted(visual_words(line), table.xs) for line in _text_rows(ink, height)]
    if len(lines) < UNRULED_BODY_LINES:
        return lines if _short_number_rows(table, row, lines, inside, height) else []
    columns = [{next((c for c in range(len(table.xs) - 1) if table.xs[c] <= _middle(run[0]) < table.xs[c + 1]), None)
                for run in _runs(line) if len(run) == 1 and _bare(run[0]) and any(a.text.isdigit() for a in run[0])}
               for line in lines]  # a number in a phrase is text: a ruled row of wrapped text stays one row
    if 2 * sum(len(c - {None}) >= 2 for c in columns) < len(lines):
        return []
    return sorted(lines, key=lambda line: sum(a.y0 + a.y1 for w in line for a in w) / sum(map(len, line)))


def _split_number_body(table: Table, inside: list[Atom]) -> Table:
    """A statistics table can draw its column lines in the header only and its row lines beside the row labels only. Its body
    then closes as one merged cell that holds every number. Where such a cell holds nothing but numbers, at least two rows and
    two columns of them, and each stands alone in one row and one column of the grid, its cells are the grid's."""
    if table.ink is not None or not table.xs or "tableformer_proposed" in table.flags:
        return table
    bounds = [next(((c["box"][1], c["box"][3]) for c in row if c["box"] and c["rowspan"] == 1), None) for row in table.rows]
    split = False
    rows = [list(row) for row in table.rows]
    for r, row in enumerate(table.rows):
        for cell in row:
            if cell["placeholder"] or cell["rowspan"] < 2 or cell["colspan"] < 2:
                continue
            ys, first, last = bounds[r:r + cell["rowspan"]], cell["col"], cell["col"] + cell["colspan"]
            if None in ys or last >= len(table.xs):
                continue
            held = set()
            for word in visual_words([a for a in inside if _within(a, cell["box"], 0.0)]):
                x0, x1 = min(a.x0 for a in word), max(a.x1 for a in word)
                middle = sum(a.y0 + a.y1 for a in word) / (2 * len(word))
                at = (next((i for i, (y0, y1) in enumerate(ys) if y0 <= middle < y1), None),
                      next((c for c in range(first, last) if table.xs[c] - INSIDE <= x0 and x1 <= table.xs[c + 1] + INSIDE), None))
                if None in at or at in held or not _bare(word):
                    held = set()
                    break
                held.add(at)
            if len({i for i, _ in held}) < 2 or len({c for _, c in held}) < 2:
                continue
            split = True
            for i, (y0, y1) in enumerate(ys):
                rows[r + i] = sorted([c for c in rows[r + i] if not first <= c["col"] < last] + [
                    {"box": [table.xs[c], y0, table.xs[c + 1], y1], "colspan": 1, "rowspan": 1, "placeholder": False, "col": c}
                    for c in range(first, last)], key=lambda c: c["col"])
    return Table(table.bbox, rows, [*table.flags, "table_number_body_split"], table.xs, table.ink, table.points) if split else table


def table_blocks(page_index: int, atoms: list[Atom], tables: list[Table], rtl: bool, repairs_on: bool = True) -> tuple[list[Block], list[Atom], int, int, list[list[float]]]:
    """(table blocks, the atoms left for lines, characters placed in cells, grids rejected, each block's column positions)."""
    remaining = list(atoms)
    blocks: list[Block] = []
    grids: list[list[float]] = []
    rejected: list[Table] = []
    placed = 0
    for table in tables:
        if not table.rows:
            continue
        inside = [a for a in remaining if _within(a, table.bbox, 0.0)]
        if not any(not a.is_space for a in inside):
            continue  # a frame or a drawing, not a table of this layer's text
        split = _split_number_body(_rows_from_text(table, inside), inside)
        if split is table:
            split = _stacked_rows(table, inside)
        table = _release_unruled_body(split, inside)
        inside = [a for a in inside if _within(a, table.bbox, 0.0)]
        proposed = "tableformer_proposed" in table.flags
        if not proposed and _crosses_text(table, inside):
            # Real table rulings never cut through characters: these are underlines, form lines
            # or a column rule over running text. The text stays as lines.
            rejected.append(table)
            continue
        points: dict[int, tuple[float, float]] = dict(table.points)
        originals: dict[int, int] = {}  # a character moved onto its ink: its copy's id, and the layer character's
        if table.ink is not None:
            # An OCR layer's word over blank paper is out of place: it goes to the cell whose printed text it is.
            from heocr.pdf.ocrlayertables import layer_points

            points, moved, beside = layer_points(table, inside, [a for a in remaining if not _within(a, table.bbox, 0.0)])
            if moved:
                originals.update((id(copy), key) for key, copy in moved.items())
                inside = [moved.get(id(a), a) for a in inside]
            inside += beside
            if (points or moved or beside) and "table_layer_words_placed_by_image" not in table.flags:
                table.flags.append("table_layer_words_placed_by_image")
        if proposed:
            # A learned grid is cut where the fewest characters are; a word it still cuts goes whole to one cell.
            points = _whole_words(inside, [cell["box"] for row in table.rows for cell in row if cell["box"]])
            if points:
                table.flags.append("table_words_kept_whole")
        taken: set[int] = set()
        ledger = CellRepairs(repairs_on)
        cells_out: list[list[Cell]] = []
        for row in table.rows:
            ordered = sorted(row, key=lambda cell: -cell["col"] if rtl else cell["col"])
            out_row: list[Cell] = []
            for cell in ordered:
                if cell["placeholder"]:
                    out_row.append(Cell("", colspan=cell["colspan"], flags=["merged_above"]))
                    continue
                mine = [a for a in inside if originals.get(id(a), id(a)) not in taken and _within_at(a, points.get(id(a)), cell["box"], INSIDE)]
                taken.update(originals.get(id(a), id(a)) for a in mine)
                placed += sum(1 for a in mine if not a.is_space)
                narrow = cell["box"][2] - cell["box"][0] < NARROW_CELL and cell["rowspan"] == 1 and not mine
                # A learned grid's boxes, and the rows of an unruled body, are not lines the page draws.
                box = None if proposed or cell.get("unruled") else list(cell["box"])
                if narrow and out_row and "merged_above" not in out_row[-1].flags:
                    # An empty sliver between doubled borders: folded into its neighbour's span.
                    out_row[-1].colspan += cell["colspan"]
                    out_row[-1].bbox = _around(out_row[-1].bbox, box)
                    continue
                flags = ["narrow"] if narrow else []
                result = ledger.cell(mine, rtl, colspan=cell["colspan"], rowspan=cell["rowspan"], flags=flags, bbox=box)
                if "ink" in cell and not result.text.strip():
                    # A grid found in the page image under an OCR layer: an empty cell is blank paper, or ink the layer
                    # has no text for (a mark, a stamp, handwriting, or text its OCR missed), or a blacked-out box. Never
                    # the same thing.
                    if cell["ink"] or not cell.get("redacted"):
                        flags.append("layer_empty_with_ink" if cell["ink"] else "empty_no_ink")
                if cell.get("redacted"):
                    flags.append("redaction_box")
                out_row.append(result)
            # A leading sliver joins the cell after it.
            while len(out_row) > 1 and "narrow" in out_row[0].flags:
                sliver = out_row.pop(0)
                out_row[0].colspan += sliver.colspan
                if "merged_above" not in out_row[0].flags:  # a placeholder has no box: its cell is above
                    out_row[0].bbox = _around(out_row[0].bbox, sliver.bbox)
            for cell_out in out_row:
                if "narrow" in cell_out.flags:
                    cell_out.flags.remove("narrow")
            cells_out.append(out_row)
        remaining = [a for a in remaining if id(a) not in taken]
        blocks.append(
            Block(
                kind="table",
                cells=cells_out,
                page=page_index,
                bbox=list(table.bbox),
                source="text_layer",
                tool=TOOL,
                direction="rtl" if rtl else "ltr",
                flags=[*([] if "tableformer_proposed" in table.flags else ["ruled_table"]), *table.flags,
                       *(["table_cell_ink_unread"] if any("layer_empty_with_ink" in c.flags for r in cells_out for c in r) else []),
                       *(["table_cell_redacted"] if any("redaction_box" in c.flags for r in cells_out for c in r) else [])],
                _cell_repairs=ledger,
            )
        )
        grids.append(list(table.xs))
    return blocks, remaining, placed, len(rejected), grids


def _around(box: list[float] | None, other: list[float] | None) -> list[float] | None:
    """The box around two cell boxes, or None when either is unknown."""
    if box is None or other is None:
        return None
    return [min(box[0], other[0]), min(box[1], other[1]), max(box[2], other[2]), max(box[3], other[3])]


NARROW_CELL = 12.0  # pt: an empty cell narrower than this is a sliver between doubled borders
CROSSING_SHARE = 0.02  # a grid whose interior boundaries cut through more of its characters is not a table


def usable_tables(tables: list[Table], atoms: list[Atom]) -> tuple[list[Table], bool]:
    """The grids ``table_blocks`` would fill from these characters, and whether it would reject one that crosses text."""
    usable, crossed = [], False
    for table in tables:
        inside = [a for a in atoms if _within(a, table.bbox, 0.0)] if table.rows else []
        if not any(not a.is_space for a in inside):
            continue
        if "tableformer_proposed" not in table.flags and _crosses_text(table, inside):
            crossed = True
        else:
            usable.append(table)
    return usable, crossed


def _crosses_text(table: Table, atoms: list[Atom]) -> bool:
    """Whether the grid's lines cut through text. A character that has its place in a cell (``Table.points``) is not cut."""
    ink = [a for a in atoms if not a.is_space]
    crossed = 0
    for row in table.rows:
        for cell in row:
            box = cell["box"]
            if box is None:
                continue
            for a in ink:
                if id(a) not in table.points and box[1] <= a.cy <= box[3] and (a.x0 + 0.5 < box[0] < a.x1 - 0.5 or a.x0 + 0.5 < box[2] < a.x1 - 0.5):
                    crossed += 1
    return crossed > CROSSING_SHARE * max(len(ink), 1)


WORD_GAP = 0.15  # letters closer than this share of their height, on one line, are one word


def _whole_words(atoms: list[Atom], boxes: list[list[float]]) -> dict[int, tuple[float, float]]:
    """For each word whose letters fall in more than one cell, or partly in none (a letter on a column line): every
    letter's point moved to one letter of the word in the cell that holds most of it (ties: the leftmost). Only
    letters: a number's digits and marks keep their own places, since layers often store a decimal's parts apart."""
    lines: list[list[Atom]] = []
    for a in sorted((a for a in atoms if not a.is_space and a.text[:1].isalpha()), key=lambda a: a.cy):
        if lines and abs(a.cy - lines[-1][-1].cy) < 0.5 * max(a.y1 - a.y0, 1.0):
            lines[-1].append(a)
        else:
            lines.append([a])
    words: list[list[Atom]] = []
    for line in lines:
        line.sort(key=lambda a: a.x0)
        for i, a in enumerate(line):
            gap = a.x0 - line[i - 1].x1 if i else None
            if gap is not None and -0.5 * max(a.y1 - a.y0, 1.0) <= gap <= WORD_GAP * max(a.y1 - a.y0, 1.0):
                words[-1].append(a)
            else:
                words.append([a])
    points: dict[int, tuple[float, float]] = {}
    for word in words:
        homes: dict[int, list[Atom]] = {}
        housed = 0
        for a in word:
            for i, box in enumerate(boxes):
                if _within(a, box, INSIDE):
                    homes.setdefault(i, []).append(a)
                    housed += 1
                    break
        if not homes or (len(homes) == 1 and housed == len(word)):
            continue
        anchor = max(homes.values(), key=len)[0]
        for a in word:
            points[id(a)] = (anchor.cx, anchor.cy)
    return points


def _within_at(atom: Atom, point, box, margin: float) -> bool:
    if point is None:
        return _within(atom, box, margin)
    return box[0] + margin <= point[0] <= box[2] - margin and box[1] + margin <= point[1] <= box[3] - margin


def _within(atom: Atom, box, margin: float) -> bool:
    return box[0] + margin <= atom.cx <= box[2] - margin and box[1] + margin <= atom.cy <= box[3] - margin
