"""The cells of ruled tables on photos: patches of paper with ruling lines all around them.

On a photo the lines of a table lean, bend over folds and run together with distance, so no straight grid fits them. A cell is
still a piece of paper that its lines close off from the next. Found as such, each piece of text has its cell, and rows and
columns follow from which cells touch, above and below or side by side.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import median

# How high a text line is in the image the lines are looked for in, in pixels, how much darker than the paper around it a line is,
# and the pixels of blur before that. Fine lines far from the camera need the second way; what closes off more text is taken.
WAYS = ((20.0, 0.05, 0.0, 1), (30.0, 0.04, 0.6, 2), (30.0, 0.07, 0.0, 1))
MOST = 3000  # pixels: the longer side of that image, at most
RULE = 5.0  # text line heights: connected dark pixels that reach this far are ruling lines, not letters
SMALLEST = (0.7, 1.0)  # line heights: a cell is at least this high and this wide
SOLID = 0.8  # of its hull: how much of it a cell fills; the paper around a table has the table as a hole
HOLDS = 0.75  # of the pieces among a table's cells lie in them
ACROSS = 0.6  # of the pieces that stand in a table's rows lie in it: with fewer, it is some of a table's columns only
FULL = 0.6  # as many cells as rows times columns would give: with fewer, more than some merged ones are missing
REACH = 40.0  # line heights from a piece without a cell of its own to the cells around it, at most
CELLS = 4  # a table has at least this many
EDGE = 0.6  # line heights: two cells side by side begin at one height when their corners are this near


@dataclass
class Grid:
    """One table: for each cell its row and column."""

    places: dict[int, tuple[int, int]]  # label -> row, column
    rows: int
    columns: int


@dataclass
class Cells:
    labels: object  # an image of labels, 0 outside
    scale: float  # its pixels to one of the page
    grids: list[Grid] = field(default_factory=list)

    def at(self, x: float, y: float) -> int:
        row, column = int(y * self.scale), int(x * self.scale)
        height, width = self.labels.shape
        return int(self.labels[row, column]) if 0 <= row < height and 0 <= column < width else 0

    def place(self, grid: Grid, piece) -> tuple[int, int] | None:
        """The row and column a piece stands in: its cell's. Where a gap in a line has left its cell open, the row of the cells beside
        it and the column of those above and below. Cells on two sides only can be a table's corner with text outside it."""
        label = self.at(*piece.centre)
        if label in grid.places:
            return grid.places[label]
        beside, over = self._beside(grid, piece), self._beside(grid, piece, math.pi / 2)
        # A cell over several rows or columns is named by the first of them, so the later one says more.
        return (max(row for row, _ in beside), max(column for _, column in over)) if beside and over and len(beside) + len(over) >= 3 else None

    def _beside(self, grid: Grid, piece, turned: float = 0.0) -> list[tuple[int, int]]:
        """The table's nearest cells on the two sides of a piece, or above and below it."""
        c, s, step, found = math.cos(piece.angle + turned), math.sin(piece.angle + turned), 2 / self.scale, []
        for way in (step, -step):
            for k in range(1, int(REACH * piece.height / step) + 1):
                label = self.at(piece.centre[0] + k * way * c, piece.centre[1] + k * way * s)
                if label in grid.places:
                    found.append(grid.places[label])
                    break
        return found


def find(gray, pieces) -> Cells | None:
    """The cells of the ruled tables on a photo, or None where there is none."""
    best, most = None, 0
    for k, way in enumerate(WAYS):
        cells, patches = _find(gray, pieces, *way)
        if not k and patches < 2:  # nothing here is closed off by lines
            return None
        if cells is None:
            continue
        cells.grids = [grid for grid in cells.grids if _holds_its_text(cells, grid, pieces)]
        held = sum(any(cells.at(*piece.centre) in grid.places for grid in cells.grids) for piece in pieces)
        if held > most:
            best, most = cells, held
    return best


def _holds_its_text(cells: Cells, grid: Grid, pieces) -> bool:
    """Whether a table's cells hold the text that stands among them: where lines were missed, they hold some of it only."""
    inside = [piece for piece in pieces if cells.at(*piece.centre) in grid.places]
    if not inside or len(grid.places) < FULL * grid.rows * grid.columns:
        return False  # gaps in many lines have let cells run together
    left, top, right, bottom = (f(piece.centre[k] for piece in inside) for f, k in ((min, 0), (min, 1), (max, 0), (max, 1)))
    among = sum(left <= piece.centre[0] <= right and top <= piece.centre[1] <= bottom for piece in pieces)
    if len(inside) < HOLDS * among:
        return False
    held = beside = 0
    for piece in cut_at_lines(Cells(cells.labels, cells.scale, [grid]), pieces):
        if cells.place(grid, piece) is not None:
            held += 1
        elif cells._beside(grid, piece):
            beside += 1
    return held >= ACROSS * (held + beside)  # else its rows go on beside it, in columns whose lines were missed


def _find(gray, pieces, line: float, darker: float, blur: float, wider: int) -> tuple[Cells | None, int]:
    """The cells found one way, and how many patches of paper were closed off at all."""
    import numpy as np
    from PIL import Image, ImageFilter

    from heocr.ocr.pieces import _components

    if len(pieces) < CELLS:
        return None, 0
    height = median(piece.height for piece in pieces)
    scale = min(1.0, line / height, MOST / max(gray.size))
    small = gray.resize((max(1, round(gray.width * scale)), max(1, round(gray.height * scale))), Image.Resampling.BOX) if scale < 1 else gray
    tall = height * scale
    paper = np.asarray(small.filter(ImageFilter.BoxBlur(max(2, round(tall)))), np.float32)
    softer = small.filter(ImageFilter.GaussianBlur(blur)) if blur else small
    dark = np.asarray(softer, np.float32) < paper * (1 - darker)
    lines = np.zeros(dark.shape, bool)
    for rows, first, last in _components(dark):
        if max(int(rows.max() - rows.min()), int(last.max() - first.min())) >= RULE * tall:
            for y, a, b in zip(rows, first, last):
                lines[y, a:b + 1] = True
    if not lines.any():
        return None, 0
    for _ in range(wider):
        lines = _wider(lines)
    labels, found, hulls = np.zeros(lines.shape, np.int32), {}, {}
    for rows, first, last in _components(~lines):
        top, bottom, left, right = int(rows.min()), int(rows.max()), int(first.min()), int(last.max())
        if (top == 0 or left == 0 or bottom == lines.shape[0] - 1 or right == lines.shape[1] - 1
                or bottom - top < SMALLEST[0] * tall or right - left < SMALLEST[1] * tall):
            continue
        hull = _outline(rows, first, last)
        if int((last - first + 1).sum()) < SOLID * _area(hull):
            continue
        label = len(found) + 1
        hulls[label] = hull
        for y, a, b in zip(rows, first, last):
            labels[y, a:b + 1] = label
        found[label] = _corners(rows, first, last)
    centres = {label: [sum(corner[k] for corner in corners.values()) / 4 for k in (0, 1)] for label, corners in found.items()}
    for label in [a for a in found if sum(a != b and _inside(centres[b], hulls[a]) for b in found) >= 2]:  # the paper around a table
        labels[labels == label] = 0
        del found[label]
    if len(found) < CELLS:
        return None, len(found)
    above, beside = _touching(labels, tall)
    cells = Cells(labels, scale)
    for group in _groups(found, above, beside):
        if len(group) >= CELLS and (grid := _grid(group, found, above, beside, EDGE * tall)) is not None:
            cells.grids.append(grid)
    return (cells if cells.grids else None), len(found)


def _wider(mask):
    """The mask a pixel wider all around: a line one pixel thick that runs aslant has no holes then."""
    out = mask.copy()
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    wide = out.copy()
    wide[:, 1:] |= out[:, :-1]
    wide[:, :-1] |= out[:, 1:]
    return wide


def _outline(rows, first, last) -> list[tuple[float, float]]:
    """The corners of the hull around a patch."""
    from heocr.ocr.pieces import _hull

    ends: dict[int, list[int]] = {}
    for y, a, b in zip(rows.tolist(), first.tolist(), last.tolist()):
        span = ends.setdefault(y, [a, b])
        span[0], span[1] = min(span[0], a), max(span[1], b)
    return _hull([(x, y + side) for y, (a, b) in ends.items() for side in (0, 1) for x in (a, b + 1)])


def _area(hull) -> float:
    return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(hull, [*hull[1:], hull[0]]))) / 2


def _inside(point, hull) -> bool:
    sides = [(x1 - x0) * (point[1] - y0) - (y1 - y0) * (point[0] - x0) for (x0, y0), (x1, y1) in zip(hull, [*hull[1:], hull[0]])]
    return all(side >= 0 for side in sides) or all(side <= 0 for side in sides)


def _corners(rows, first, last) -> dict[str, tuple[float, float]]:
    """The four corners of a cell, which may stand aslant."""
    import numpy as np

    out = {}
    for name, x, way, across in (("top_left", first, np.argmin, 1), ("bottom_right", last, np.argmax, 1),
                                 ("top_right", last, np.argmax, -1), ("bottom_left", first, np.argmin, -1)):
        k = int(way(x + across * rows))
        out[name] = float(x[k]), float(rows[k])
    return out


def _touching(labels, tall: float):
    """Pairs of cells with only a line between them: ``(upper, lower)`` and ``(left, right)``, and how many pixels long that is."""
    import numpy as np

    def pairs(one, other):
        both = (one > 0) & (other > 0) & (one != other)
        found, counts = np.unique(np.stack([one[both], other[both]], 1), axis=0, return_counts=True) if both.any() else (np.zeros((0, 2), int), [])
        return {tuple(map(int, pair)): int(count) for pair, count in zip(found, counts)}

    above: dict = {}
    beside: dict = {}
    for step in (4, 6, 8):  # a line is some pixels thick
        for held, new in ((above, pairs(labels[:-step], labels[step:])), (beside, pairs(labels[:, :-step], labels[:, step:]))):
            for pair, count in new.items():
                held[pair] = max(held.get(pair, 0), count)
    least = 0.4 * tall
    return ({p for p, n in above.items() if n >= least and n > beside.get(p, 0) and n > beside.get(p[::-1], 0)},
            {p for p, n in beside.items() if n >= least and n >= above.get(p, 0) and n >= above.get(p[::-1], 0)})


def _groups(found, above, beside):
    parent = {label: label for label in found}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in above | beside:
        parent[root(a)] = root(b)
    groups: dict[int, list[int]] = {}
    for label in found:
        groups.setdefault(root(label), []).append(label)
    return list(groups.values())


def _grid(group, corners, above, beside, near: float) -> Grid | None:
    """The rows and columns of a table's cells. Cells side by side whose upper edges meet begin in one row; where one begins lower,
    it begins in a later row. Columns the same, counted from the left."""
    inside = set(group)
    down = [(a, b) for a, b in above if a in inside and b in inside]
    across = [(a, b) for a, b in beside if a in inside and b in inside]
    rows = _ranks(group, down, [(a, b, corners[b]["top_left"][1] - corners[a]["top_right"][1]) for a, b in across], near)
    columns = _ranks(group, across, [(a, b, corners[b]["top_left"][0] - corners[a]["bottom_left"][0]) for a, b in down], near)
    if max(rows.values()) < 1 or max(columns.values()) < 1:
        return None
    return Grid({label: (rows[label], columns[label]) for label in group}, max(rows.values()) + 1, max(columns.values()) + 1)


def _ranks(group, before, compared, near: float) -> dict[int, int]:
    """A number for each cell: the same for those that begin together, and higher than for all that come before. What contradicts
    surer evidence is left out: that one cell lies beyond another, then how near to each other two begin."""
    later: dict[int, set[int]] = {label: set() for label in group}
    same = {label: {label} for label in group}

    def reaches(a, b) -> bool:
        seen, todo = set(), [a]
        while todo:
            one = todo.pop()
            if one in same[b]:
                return True
            if one in seen:
                continue
            seen |= same[one]
            todo += [nxt for other in same[one] for nxt in later[other]]
        return False

    for a, b in before:
        if not reaches(b, a):
            later[a].add(b)
    for a, b, apart in sorted(compared, key=lambda c: abs(c[2])):
        if abs(apart) <= near:
            if a not in same[b] and not any(reaches(n, b) for one in same[a] for n in later[one]) and not any(reaches(n, a) for one in same[b] for n in later[one]):
                joined = same[a] | same[b]
                for one in joined:
                    same[one] = joined
        else:
            a, b = (a, b) if apart > 0 else (b, a)
            if a not in same[b] and not reaches(b, a):
                later[a].add(b)
    rank = {label: 0 for label in group}
    for _ in range(len(group) + 1):  # the longest way to each
        moved = False
        for a in group:
            for b in later[a]:
                if rank[b] < rank[a] + 1:
                    for one in same[b]:
                        rank[one] = rank[a] + 1
                    moved = True
        if not moved:
            break
    numbers = {value: k for k, value in enumerate(sorted(set(rank.values())))}
    return {label: numbers[rank[label]] for label in group}


def cut_at_lines(cells: Cells, pieces):
    """The pieces with those cut that the detector joined over a line between two cells."""
    from heocr.ocr.pieces import _part

    inside = {label for grid in cells.grids for label in grid.places}
    out = []
    for piece in pieces:
        c, s = math.cos(piece.angle), math.sin(piece.angle)
        steps = max(2, round(piece.width * cells.scale / 2))
        seen = []  # (place along the piece, cell)
        for k in range(steps + 1):
            along = (k / steps - 0.5) * piece.width
            down = piece.offset(along)
            label = cells.at(piece.centre[0] + along * c - down * s, piece.centre[1] + along * s + down * c)
            if label in inside:
                seen.append((along, label))
        runs: list[list] = []
        for along, label in seen:
            if runs and runs[-1][2] == label:
                runs[-1][1] = along
            else:
                runs.append([along, along, label])
        runs = [run for run in runs if run[1] - run[0] >= 0.4 * piece.height]
        runs = [run for k, run in enumerate(runs) if not k or run[2] != runs[k - 1][2]]
        if len(runs) < 2:
            out.append(piece)
            continue
        cuts = [(a[1] + b[0]) / 2 for a, b in zip(runs, runs[1:])]
        places = [-piece.width / 2, *cuts, piece.width / 2]
        out += [_part(piece, a, b) for a, b in zip(places, places[1:])]
    return out
