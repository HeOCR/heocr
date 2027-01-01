"""Numerical bodies on searchable scans with ruled headings but no cell borders.

A scanner can paint the page *over* its OCR. The ordinary PDF column pass
then sees lines of figures, often with several columns in a single line.
Use the ruling positions and the whitespace common to repeated rows. Leave
headings and notes in the layer, without guessing their spans.
"""

from bisect import bisect_left, bisect_right
from dataclasses import replace
from statistics import median

from heocr.contract import Block
from heocr.ocr.regions import paper_level, skew_angle, unrotate_box
from heocr.pdf.columns import Segment
from heocr.pdf.lines import components, rows
from heocr.pdf.numeric_grid import MAX_COLUMNS, MAX_ROWS, MIN_COLUMNS, MIN_NUMBERS, _number
from heocr.pdf.ocrtables import image_rulings
from heocr.pdf.tables import SNAP, TOOL, CellRepairs, Rule, _merge

MIN_BODY_ROWS = 4  # corroborate every column on several independent rows
MAX_ATOMS = 12000  # bound the extra geometry pass on dense pages
AMOUNT_GAP = .55  # heights between adjacent figures
COLUMN_GAP = .85  # heights of white space common to every row without a printed divider


def _amounts(line, height):
    return sum(_number("".join(a.text for a in part if not a.is_space))
               for part in components(line, height, column_gap=AMOUNT_GAP * height))


def _digits(text):
    return "".join(c for c in text if c.isdigit())


def _straight(image, scale, atoms):
    from PIL import Image

    angle = skew_angle(image)
    center = (image.width / (2 * scale), image.height / (2 * scale))
    gray = image.convert("L")
    if not angle:
        return gray, atoms, angle, center
    gray = gray.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=paper_level(gray))
    aligned = []
    for a in atoms:
        x, y, _, _ = unrotate_box((a.cx, a.cy, a.cx, a.cy), -angle, center)
        dx, dy = x - a.cx, y - a.cy
        aligned.append(replace(a, x0=a.x0 + dx, x1=a.x1 + dx, y0=a.y0 + dy, y1=a.y1 + dy))
    return gray, aligned, angle, center


def _cuts(lines, vertical, height):
    """A column ends in a gap shared by all rows. Use the actual rule when there is one."""
    ink = sorted((a.x0, a.x1) for row in lines for a in row if not a.is_space)
    end = ink[0][1]
    gaps = []
    for x0, x1 in ink[1:]:
        if x0 - end > COLUMN_GAP * height or any(end < x < x0 for x in vertical):
            gaps.append((end, x0))
        end = max(end, x1)
    cuts = []
    for left, right in gaps:
        rules = [x for x in vertical if left <= x <= right]
        if rules and (max(rules) - min(rules) > SNAP or right - left < 1):
            return []  # an entire column is absent from the layer
        cuts.append(median(rules) if rules else (left + right) / 2)
    return cuts


def _body(lines, top, bottom, vertical, height):
    if not MIN_BODY_ROWS <= len(lines) <= MAX_ROWS:
        return
    left, right = min(top.start, bottom.start), max(top.end, bottom.end)
    first, last = [median(a.cy for a in line) for line in (lines[0], lines[-1])]
    rails = [r.pos for r in vertical if left + height < r.pos < right - height
             and min(last, r.end) - max(first, r.start) > .5 * (last - first)]
    if len(rails) > MAX_COLUMNS:
        return
    cuts = _cuts(lines, rails, height)
    if not MIN_COLUMNS <= len(cuts) + 1 <= MAX_COLUMNS:
        return
    if any(min(abs(x - cut) for cut in cuts) > SNAP for x in rails):
        return  # a divider cuts through the layer or the layer missed a column
    # A numbered label can leave the same gap after each item number.
    # Keep that label together when it is in a ruled outside column.
    if rails and max(rails) - min(rails) > 2 * height:
        lo, hi = min(rails), max(rails)
        letters = [a.cx for row in lines for a in row if a.text.isalpha()]
        if sum(x < lo for x in letters) >= len(lines):
            cuts = [x for x in cuts if x >= lo - SNAP]
        if sum(x > hi for x in letters) >= len(lines):
            cuts = [x for x in cuts if x <= hi + SNAP]
    grid = []
    for line in lines:
        cells = [[] for _ in range(len(cuts) + 1)]
        for atom in line:
            if not atom.is_space and not left - height <= atom.cx <= right + height:
                return
            cells[bisect_right(cuts, atom.cx)].append(atom)
        grid.append(cells)

    # Allow a range in an outside label delimited by an actual rule.
    # Within the body, two distinct amounts in one cell are ambiguous.
    ruled = {i for i, x in enumerate(cuts) if any(abs(x - r) <= SNAP for r in rails)}
    support = [0] * len(grid[0])
    for row in grid:
        for i, cell in enumerate(row):
            amounts = _amounts(cell, height)
            label = (i == 0 and 0 in ruled) or (i == len(cuts) and i - 1 in ruled)
            if amounts > 1 and not (label and any(a.text.isalpha() or a.text in "-–—\u00ad" for a in cell)):
                return
            support[i] += bool(amounts)
    stable = [n >= .6 * len(lines) for n in support]
    if any(not stable[i] and not {i - 1, i} <= ruled for i in range(1, len(cuts))):
        return
    if sum(stable) < MIN_COLUMNS or sum(support) < MIN_NUMBERS:
        return
    ys = [median(a.cy for a in line) for line in lines]
    edges = [max(top.pos, first - height), *((a + b) / 2 for a, b in zip(ys, ys[1:])), min(bottom.pos, last + height)]
    if any(not edges[i] < a.cy < edges[i + 1] for i, row in enumerate(lines) for a in row if not a.is_space):
        return
    return grid, [min(left, min(a.x0 for row in lines for a in row if not a.is_space)), *cuts,
                  max(right, max(a.x1 for row in lines for a in row if not a.is_space))], edges


def recover(render, atoms, page_index, rtl, repairs_on):
    """Return replacement segments only for dense, aligned rows between broad rulings."""
    if len(atoms) > MAX_ATOMS or sum(a.text.isdigit() for a in atoms) < MIN_NUMBERS:
        return
    image, scale = render()
    gray, aligned, angle, center = _straight(image, scale, atoms)
    horizontal, vertical = image_rulings(gray, scale)
    # A broken long rule can arrive in pieces on either side of a divider.
    height = median(a.height for a in aligned if not a.is_space)
    if height <= 0:
        return
    joined = _merge([Rule(r.pos, r.start - height, r.end + height) for r in horizontal])
    rules = [Rule(r.pos, r.start + height, r.end - height) for r in joined
             if r.end - r.start - 2 * height >= .5 * gray.width / scale]
    if len(rules) < 2:
        return
    original = {id(a): b for a, b in zip(aligned, atoms)}
    lines = rows(aligned, height)
    starts = [line[0].cy for line in lines]
    candidates = {}
    for top, bottom in zip(rules, rules[1:]):
        if bottom.pos - top.pos < 5 * height or max(abs(top.start - bottom.start), abs(top.end - bottom.end)) > 4 * height:
            continue
        run = []
        first = bisect_right(starts, top.pos + 1)
        end = bisect_left(starts, bottom.pos - 1)
        for i in range(first, end + 1):
            if i < end and _amounts(lines[i], height) >= MIN_COLUMNS:
                run.append(lines[i])
            elif run:
                if found := _body(run, top, bottom, vertical, height):
                    candidates[i - len(run)] = found
                run = []
    if not candidates:
        return

    result = []

    def box(x, y, u, v):
        return unrotate_box((x, y, u, v), angle, center)

    def loose(start, end):
        if start < end:
            result.append(Segment("lines", [original[id(a)] for line in lines[start:end] for a in line]))

    start = 0
    for index, (grid, xs, ys) in sorted(candidates.items()):
        loose(start, index)
        ledger = CellRepairs(repairs_on)
        cells, taken = [], []
        for i, row in enumerate(grid):
            made = []
            for j, cell in enumerate(row):
                mine = [original[id(a)] for a in cell]
                taken.extend(mine)
                # A bare amount reads left to right even in a right-to-left table.
                # Otherwise an OCR-inserted space can reverse parts of the number.
                visual = "".join(a.text for a in sorted(cell, key=lambda a: a.cx))
                number = bool(_digits(visual)) and not any(c.isalpha() for c in visual)
                value = ledger.cell(mine, rtl and not number, bbox=box(xs[j], ys[i], xs[j + 1], ys[i + 1]))
                if number and _digits(value.text) != _digits(visual):
                    return
                made.append(value)
            cells.append(made[::-1] if rtl else made)
        block = Block(kind="table", cells=cells, page=page_index, bbox=box(xs[0], ys[0], xs[-1], ys[-1]),
                      source="text_layer", tool=TOOL, direction="rtl" if rtl else "ltr",
                      flags=["unruled_table", "table_rows_unruled"], _cell_repairs=ledger)
        result.append(Segment("table", taken, block=block, chars=sum(not a.is_space for a in taken)))
        start = index + len(grid)
    loose(start, len(lines))
    return result
