"""Ruled grids of a photographed page, traced along rules that bend, tilt, fade and break.

``tables_in`` needs a ruling to stay in one pixel row for its whole length and to be darker than a fixed
level. On a photo the sheet curls and the camera tilts, so a long rule crosses many rows, and a thin grey
rule on shaded paper is never dark. Here a rule is followed piece by piece:

- **Ink is local contrast.** A closing of the grey image minus the image keeps dark marks thinner than
  ``_STROKE`` pixels, whatever the light on that part of the sheet.
- **Short strips.** The page is cut into narrow strips; in a strip a rule is a thin row with ink across
  nearly all of it. Neighbouring strips are linked when the row continues, so a track may bend.
- **The grid is the evidence.** Tracks become a table only through their crossings: a track that does not
  cross two others is dropped, and the closed-grid test of ``find_tables`` decides on rows, columns and
  merged cells, in the coordinates of the straightened table.
- **Straightening.** Each cell is mapped by its own four corners (and by points along its rules), which
  undoes the tilt and most of the curl. Cells are then read from that patch like any rectified grid.

Only Pillow is used.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from math import dist
from statistics import median

from PIL import Image, ImageChops

from heocr.pdf.ocrtables import MIN_CELL_PT
from heocr.pdf.tables import Rule, Table, find_tables

# Each look at the page: working pixels across the short side, contrast, and if the edge of a shaded band counts.
_LOOKS = ((1700, 16, False), (1700, 10, False), (1700, 7, False), (1200, 10, False), (1200, 7, False), (1700, 10, True), (1200, 7, True))
_STROKE = 9  # a mark thicker than this is shading or a picture, not a rule (working pixels)
_STRIP = 12
_COVER = 0.75  # of a strip, for one row of it to belong to a rule
_EDGE = 0.7  # of a cell's side, for the side to be drawn
_DRAWN = 0.8  # of a track between two crossings, for the stretch to be a drawn one
_PARTLY = 0.5  # ... or for the track to go on at all
_HALF = 0.5  # of a track that must be drawn
_SHARE = 0.15  # of the table's height or width that a line must be drawn for
_TIP = 6  # pixels next to each end of such a stretch that must be drawn too
_REACH = 2.5  # a rule moves at most this many pixels from its own course between two strips
_GAP = 4  # strips a rule may be missing for
_MIN_H = 72  # shortest horizontal track; a vertical one needs _MIN_V
_MIN_V = 24
_SIDE = 24  # tracks whose reach does not come this close need no closer look
_NEAR = 12  # a rule that stops this close to another still meets it
_PAGE_PT = 595.0  # the short side of the sheet in points, for the size limits of ``find_tables``
_OUTSIDE = 24  # rules that run at least this far past the last one that crosses them ...
_TOGETHER = 0.6  # ... and, this share of them, stop together have an undrawn side there
_MAX_TRACKS = 400
_MAX_GRIDS = 6


@dataclass
class Track:
    """A rule as points (along, across) at the strips' centres."""

    points: list[tuple[float, float]] = field(default_factory=list)
    _tail: tuple = (0, 0.0)  # the last direction, and how many points it was taken from

    @property
    def start(self):
        return self.points[0][0] - _STRIP / 2

    @property
    def end(self):
        return self.points[-1][0] + _STRIP / 2

    def at(self, along: float) -> float:
        """Its position across at ``along``; beyond its ends it keeps its last direction."""
        pts = self.points
        if len(pts) == 1:
            return pts[0][1]
        if along >= pts[-1][0]:
            if self._tail[0] != len(pts):
                self._tail = len(pts), _slope(pts[-8:])
            return pts[-1][1] + self._tail[1] * (along - pts[-1][0])
        if along <= pts[0][0]:
            return pts[0][1] + _slope(pts[:8]) * (along - pts[0][0])
        i = bisect_right(pts, (along, float("inf")))
        (x0, y0), (x1, y1) = pts[i - 1], pts[i]
        return y0 + (y1 - y0) * (along - x0) / (x1 - x0)


def _slope(points):
    n = len(points)
    mx, my = sum(p[0] for p in points) / n, sum(p[1] for p in points) / n
    den = sum((p[0] - mx) ** 2 for p in points)
    return sum((p[0] - mx) * (p[1] - my) for p in points) / den if den else 0.0


def _spread(image, size, pick):
    """The lightest or darkest pixel of each ``size`` by ``size`` window, as Pillow's rank filters give it but in
    a few whole-image steps. The border, where the windows wrap around, is meaningless."""
    for dx, dy in ((1, 0), (0, 1)):
        reach = 1
        while reach < size:
            step = min(reach, size - reach)
            image = pick(image, ImageChops.offset(image, step * dx, step * dy))
            reach += step
    return ImageChops.offset(image, -(size // 2), -(size // 2))


def _ink(gray, contrast):
    """Thin dark marks as 255, by their contrast with the paper beside them."""
    closed = _spread(_spread(gray, _STROKE, ImageChops.lighter), _STROKE, ImageChops.darker)
    marks = ImageChops.subtract(closed, gray).point(lambda v: 255 if v >= contrast else 0)
    out = Image.new("L", gray.size)
    edge = (_STROKE, _STROKE, gray.width - _STROKE, gray.height - _STROKE)
    out.paste(marks.crop(edge), edge)
    return out


def _strip_rows(ink):
    """Per strip, the centres of thin rows that ink covers nearly from side to side."""
    width, height = ink.size
    strips = width // _STRIP
    # One pixel of slack across: a tilted rule changes rows inside a strip.
    thick = ImageChops.lighter(ink, ImageChops.offset(ink, 0, 1))
    cover = thick.resize((strips, height), Image.Resampling.BOX, box=(0, 0, strips * _STRIP, height))
    columns = cover.transpose(Image.Transpose.TRANSPOSE).tobytes()
    level = round(255 * _COVER)
    table = bytes(1 if v >= level else 0 for v in range(256))
    out = []
    for s in range(strips):
        column = columns[s * height:(s + 1) * height].translate(table)
        rows, y = [], column.find(1)
        while y >= 0:
            end = column.find(0, y)
            end = height if end < 0 else end
            if end - y <= _STROKE:
                rows.append((y + end - 1) / 2 - 0.5)
            y = column.find(1, end)
        out.append(rows)
    return out


def _tracks(ink, min_length) -> list[Track]:
    """Follow rules along the x axis of ``ink``."""
    active: list[Track] = []
    done: list[Track] = []
    for s, rows in enumerate(_strip_rows(ink)):
        x = (s + 0.5) * _STRIP
        pairs = []
        for t, track in enumerate(active):
            want = track.at(x)
            missed = (x - track.points[-1][0]) / _STRIP - 1
            slack = _REACH + 0.5 * missed
            for r in range(bisect_left(rows, want - slack), bisect_right(rows, want + slack)):
                if abs(rows[r] - track.points[-1][1]) <= 0.35 * (x - track.points[-1][0]) + 1:
                    pairs.append((abs(rows[r] - want) + missed, t, r))
        used_t, used_r = set(), set()
        for _, t, r in sorted(pairs):
            if t not in used_t and r not in used_r:
                used_t.add(t)
                used_r.add(r)
                active[t].points.append((x, rows[r]))
        active.extend(Track([(x, y)]) for r, y in enumerate(rows) if r not in used_r)
        still = []
        for track in active:
            (still if x - track.points[-1][0] < _GAP * _STRIP else done).append(track)
        active = still
    out = []
    for track in done + active:
        length = track.end - track.start
        if length >= min_length and len(track.points) * _STRIP >= 0.7 * length:
            out.append(track)
    return out


def _cross(h: Track, v: Track):
    """Where a horizontal and a vertical track meet, or None when one stops short of the other."""
    y = (v.start + v.end) / 2
    for _ in range(4):
        x = v.at(y)
        y = h.at(x)
    if h.start - _NEAR <= x <= h.end + _NEAR and v.start - _NEAR <= y <= v.end + _NEAR:
        return x, y
    return None


def _followed(track, pixels, width, height, turned):
    """Running count of inked pixels along a track, one step per pixel from its first to its last."""
    first, last = round(track.start), round(track.end)
    total, out, pts, i = 0, [0], track.points, 0
    for along in range(first, last + 1):
        while i < len(pts) and pts[i][0] <= along:
            i += 1
        if 0 < i < len(pts):
            (x0, y0), (x1, y1) = pts[i - 1], pts[i]
            x, y = along, round(y0 + (y1 - y0) * (along - x0) / (x1 - x0))
        else:
            x, y = along, round(track.at(along))
        if turned:
            x, y = y, x
        if 0 <= x < width and 0 <= y < height and pixels[y * width + x]:
            total += 1
        out.append(total)
    return first, out


def _inked(followed, a, b):
    """How well the stretch between two crossings is drawn: 2 as a rule is, 1 in part, 0 not."""
    first, count = followed
    a, b = max(round(a) - first, 0), min(round(b) - first, len(count) - 1)
    if b - a < _NEAR:
        return 0
    share = (count[b] - count[a]) / (b - a)
    # A rule leaves straight from the rule it meets; a letter between two rules keeps clear of them.
    tip = min(_TIP, (b - a) // 3)
    if share >= _DRAWN and all(count[k + tip] - count[k] >= _DRAWN * tip for k in (a + 2, b - 2 - tip)):
        return 2
    return int(share >= _PARTLY)


def _rule_crossings(places, followed):
    """The crossings (position, key) of one track that are on a rule: none unless enough of it is drawn."""
    places = sorted(places)
    grades = [_inked(followed, a, b) for (a, _), (b, _) in zip(places, places[1:])]
    while grades and not grades[0]:
        grades, places = grades[1:], places[1:]
    while grades and not grades[-1]:
        grades, places = grades[:-1], places[:-1]
    drawn = sum(b - a for (a, _), (b, _), grade in zip(places, places[1:], grades) if grade == 2)
    return [key for _, key in places] if grades and drawn >= _HALF * (places[-1][0] - places[0][0]) else []


def _networks(hs, vs, ink):
    """Groups of tracks joined by crossings. A track counts when it is drawn from crossing to crossing over half
    its length or more: a word's baseline or a chain of letters' stems is not."""
    def reach(track):
        across = [y for _, y in track.points]
        return min(across) - _SIDE, max(across) + _SIDE

    bands = [(h, *reach(h)) for h in hs], [(v, *reach(v)) for v in vs]
    cross = {(i, j): p for i, (h, top, bottom) in enumerate(bands[0]) for j, (v, left, right) in enumerate(bands[1])
             if h.start <= right and h.end >= left and v.start <= bottom and v.end >= top
             and (p := _cross(h, v)) is not None}
    width, height = ink[0].size
    level, upright = (one.tobytes() for one in ink)
    ink_h = {i: _followed(hs[i], level, width, height, False) for i in {i for i, _ in cross}}
    ink_v = {j: _followed(vs[j], upright, width, height, True) for j in {j for _, j in cross}}
    while cross:
        good: list[set] = []
        for side, followed in ((0, ink_h), (1, ink_v)):
            stops: dict = {}
            for key, p in cross.items():
                stops.setdefault(key[side], []).append((p[side], key))
            good.append({key for k, places in stops.items() for key in _rule_crossings(places, followed[k])})
        kept = {k: p for k, p in cross.items() if k in good[0] and k in good[1]}
        if len(kept) == len(cross):
            break
        cross = kept
    groups = []
    left = dict(cross)
    while left:
        i, j = next(iter(left))
        rows, cols, size = {i}, {j}, 0
        while len(rows) + len(cols) != size:
            size = len(rows) + len(cols)
            for a, b in left:
                if a in rows or b in cols:
                    rows.add(a)
                    cols.add(b)
        group = {k: left[k] for k in left if k[0] in rows}
        for k in group:
            del left[k]
        groups.append(group)
    return groups


def _levels(keys, others, position):
    """One common coordinate for tracks of a direction: 0 at the first line, growing by the typical
    distance seen on the lines that cross both. ``position(k, o)`` is k's place along o, or None."""
    places = {k: {o: p for o in others if (p := position(k, o)) is not None} for k in keys}
    order = sorted(keys, key=lambda k: median(places[k].values()))
    level: dict = {}
    for _ in range(3):
        # Each crossing line is a ruler, aligned with the levels known so far.
        shift = {}
        for o in others:
            known = [(places[k][o], level[k]) for k in order if k in level and o in places[k]]
            if known:
                shift[o] = known
        for k in order:
            if not level:
                level[k] = 0.0
                for o in places[k]:
                    shift[o] = [(places[k][o], 0.0)]
                continue
            estimates = []
            for o, p in places[k].items():
                known = shift.get(o)
                if known:
                    q, lv = min((c for c in known if c[0] != p), key=lambda c: abs(c[0] - p), default=known[0])
                    estimates.append(lv + p - q)
            if estimates:
                level[k] = median(estimates)
                for o, p in places[k].items():
                    shift.setdefault(o, []).append((p, level[k]))
    return level


def _cluster(level, near):
    groups: list[list] = []
    for k in sorted(level, key=level.get):
        if groups and level[k] - level[groups[-1][-1]] <= near:
            groups[-1].append(k)
        else:
            groups.append([k])
    return groups


@dataclass(frozen=True)
class BentGrid:
    """A straightened table: its patch, its grid in points of the patch, and the way back to the page."""

    image: Image.Image
    grid: Table
    mask: tuple
    cell_scale: float
    xs: tuple  # patch pixels of the mesh columns
    ys: tuple
    nodes: tuple  # nodes[row][column] = page pixel
    evidence: float = 0.0  # the length of its drawn rules, weighed by the share of its cells' sides they make

    def _source(self, x, y):
        i = min(max(bisect_right(self.xs, x) - 1, 0), len(self.xs) - 2)
        j = min(max(bisect_right(self.ys, y) - 1, 0), len(self.ys) - 2)
        u = (x - self.xs[i]) / (self.xs[i + 1] - self.xs[i])
        v = (y - self.ys[j]) / (self.ys[j + 1] - self.ys[j])
        (a, b), (c, d) = self.nodes[j][i:i + 2], self.nodes[j + 1][i:i + 2]
        return tuple((1 - v) * ((1 - u) * a[k] + u * b[k]) + v * ((1 - u) * c[k] + u * d[k]) for k in (0, 1))

    def source_box(self, box, scale):
        x0, y0, x1, y1 = (value * self.cell_scale for value in box)
        points = [self._source(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), ((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1))]
        xs, ys = zip(*points)
        return [min(xs) / scale, min(ys) / scale, max(xs) / scale, max(ys) / scale]


def _fill(nodes, ys, xs):
    """Corners no two tracks mark (inside merged cells): between the marked ones of the column, then of the row."""
    rows, cols = len(ys), len(xs)

    def between(known, at):
        if len(known) < 2:
            return None
        lo = max((k for k in known if k[0] < at), default=None)
        hi = min((k for k in known if k[0] > at), default=None)
        if lo is None:
            lo, hi = sorted(known)[:2]
        elif hi is None:
            lo, hi = sorted(known)[-2:]
        t = (at - lo[0]) / (hi[0] - lo[0])
        return lo[1][0] + t * (hi[1][0] - lo[1][0]), lo[1][1] + t * (hi[1][1] - lo[1][1])

    marked = {(r, c) for r in range(rows) for c in range(cols) if nodes[r][c] is not None}
    for r in range(rows):
        for c in range(cols):
            if (r, c) in marked:
                continue
            down = between([(ys[q], nodes[q][c]) for q in range(rows) if (q, c) in marked], ys[r])
            along = between([(xs[q], nodes[r][q]) for q in range(cols) if (r, q) in marked], xs[c])
            if down is None and along is None:
                return False
            nodes[r][c] = (down if along is None else along if down is None
                           else ((down[0] + along[0]) / 2, (down[1] + along[1]) / 2))
    return True


def _drop(items, k):
    return [*items[:k], *items[k + 1:]]


def _weakest(drawn, span):
    """The least drawn line, when it is drawn for too little of the table to be one."""
    k = min(range(len(drawn)), key=drawn.__getitem__)
    return k if drawn[k] < _SHARE * (span[-1] - span[0]) else None


def _close(nodes, lanes, tracks, places, others, along):
    """Add the outer sides a table is drawn without, or that its shading hides: most of its rules run on past
    the last crossing rule and end together there. ``nodes[lane][place]``; returns them with what was added."""
    added = []
    for side in (0, -1):
        ends = {}
        for lane, keys in enumerate(lanes):
            marked = [k for k, node in enumerate(nodes[lane]) if node is not None]
            if not keys or not marked:
                continue
            k = marked[side]
            reach = min(tracks[t].start for t in keys) if side == 0 else max(tracks[t].end for t in keys)
            beyond = (nodes[lane][k][along] - reach) if side == 0 else (reach - nodes[lane][k][along])
            ends[lane] = places[k] - beyond if side == 0 else places[k] + beyond
        outer = places[side]
        past = sorted(e for e in ends.values() if (outer - e if side == 0 else e - outer) >= _OUTSIDE)
        agreed = max(([e for e in past if abs(e - m) <= _NEAR] for m in past), key=len, default=[])
        if len(agreed) < 2 or len(agreed) < _TOGETHER * len(ends):
            added.append(False)
            continue
        level = median(agreed)
        line = []
        for lane, keys in enumerate(lanes):
            node = None
            if lane in ends and abs(ends[lane] - level) <= _NEAR:
                reach = min((tracks[t].start, t) for t in keys) if side == 0 else max((tracks[t].end, t) for t in keys)
                at = reach[0] + (level - ends[lane])
                across = tracks[reach[1]].at(at)
                node = (at, across) if along == 0 else (across, at)
            line.append(node)
        for row, node in zip(nodes, line):
            row.insert(0 if side == 0 else len(row), node)
        places = [level, *places] if side == 0 else [*places, level]
        others = [[], *others] if side == 0 else [*others, []]
        added.append(True)
    return nodes, places, others, *added


def _bowed(hs, keys, start, end, t):
    """The point at share ``t`` between two corners, on the rule that joins them when one track does."""
    (x0, y0), (x1, y1) = start, end
    x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
    track = next((hs[k] for k in keys if hs[k].start <= x0 + _NEAR and hs[k].end >= x1 - _NEAR), None)
    if track is not None and 0 < t < 1:
        y += track.at(x) - (track.at(x0) + t * (track.at(x1) - track.at(x0)))
    return x, y


def _edges(ink, hs, rows, nodes, known):
    """Which sides of the cells are drawn: the ink is followed from corner to corner. ``known`` keeps the answers."""
    width, height = ink[0].size

    def drawn(pixels, points):
        hit = [0 <= (i := round(x)) < width and 0 <= (j := round(y)) < height and pixels[j * width + i] > 0 for x, y in points]
        tip = min(_TIP, len(hit) // 3)
        return (sum(hit) >= _EDGE * len(hit) and sum(hit[2:2 + tip]) >= _EDGE * tip
                and sum(hit[-2 - tip:-2]) >= _EDGE * tip)

    def steps(a, b):
        n = max(4, round(dist(a, b)))
        return [(k + 0.5) / n for k in range(n)]

    level, upright = known["ink"]

    def side(a, b, keys):
        if (a, b) not in known:
            known[a, b] = drawn(*((upright, [(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])) for t in steps(a, b)])
                                  if keys is None else (level, [_bowed(hs, keys, a, b, t) for t in steps(a, b)])))
        return known[a, b]

    across = [[side(a, b, rows[r]) for a, b in zip(line, line[1:])] for r, line in enumerate(nodes)]
    down = [[side(a, b, None) for a, b in zip(line, below)] for line, below in zip(nodes, nodes[1:])]
    return across, down


def _grid(group, hs, vs, image, factor, ink):
    rows_of, cols_of = {i for i, _ in group}, {j for _, j in group}
    y_level = _levels(sorted(rows_of), sorted(cols_of), lambda i, j: group[i, j][1] if (i, j) in group else None)
    x_level = _levels(sorted(cols_of), sorted(rows_of), lambda j, i: group[i, j][0] if (i, j) in group else None)
    if len(y_level) != len(rows_of) or len(x_level) != len(cols_of):
        return None
    pt = min(image.size) / factor / _PAGE_PT  # working pixels per point
    rows = _cluster(y_level, MIN_CELL_PT * pt)
    cols = _cluster(x_level, MIN_CELL_PT * pt)
    if len(rows) < 2 or len(cols) < 2:
        return None
    ys = [median(y_level[i] for i in r) for r in rows]
    xs = [median(x_level[j] for j in c) for c in cols]
    nodes = []
    for r in rows:
        line = []
        for c in cols:
            hits = [group[i, j] for i in r for j in c if (i, j) in group]
            line.append((sum(p[0] for p in hits) / len(hits), sum(p[1] for p in hits) / len(hits)) if hits else None)
        nodes.append(line)
    nodes, xs, cols, left, right = _close(nodes, rows, hs, xs, cols, 0)
    turned = [list(line) for line in zip(*nodes)]
    turned, ys, rows, top, bottom = _close(turned, cols, vs, ys, rows, 1)
    nodes = [list(line) for line in zip(*turned)]
    known: dict = {"ink": [mask.tobytes() for mask in ink]}
    while True:
        if len(rows) < 3 or len(cols) < 3:
            return None
        corners = [list(line) for line in nodes]
        if not _fill(corners, ys, xs):
            return None
        across, down = _edges(ink, hs, rows, corners, known)
        traced = (sum(b - a for line in across for a, b, on in zip(xs, xs[1:], line) if on)
                  + sum(b - a for a, b, line in zip(ys, ys[1:], down) for on in line if on))
        if top:
            across[0] = [True] * len(across[0])
        if bottom:
            across[-1] = [True] * len(across[-1])
        for line in down:
            line[0], line[-1] = line[0] or left, line[-1] or right
        sides = [on for line in (*across, *down) for on in line]
        # Text can hide an outer rule. The rules that cross it all reach it and none goes on: it is there.
        for r, reached in ((0, down[0]), (-1, down[-1])):
            if reached[0] and reached[-1] and any(across[r]):
                across[r] = [True] * len(across[r])
        for c in (0, -1):
            if across[0][c] and across[-1][c] and any(line[c] for line in down):
                for line in down:
                    line[c] = True
        # A letter's stem may reach from rule to rule in a low row. Its column is drawn nowhere else.
        c = _weakest([sum(b - a for a, b, line in zip(ys, ys[1:], down) if line[c]) for c in range(len(xs))], ys)
        r = _weakest([sum(b - a for a, b, on in zip(xs, xs[1:], line) if on) for line in across], xs)
        if c is None and r is None:
            break
        if c is not None:
            xs, cols, nodes = _drop(xs, c), _drop(cols, c), [_drop(line, c) for line in nodes]
        else:
            ys, rows, nodes = _drop(ys, r), _drop(rows, r), _drop(nodes, r)
    nodes = corners
    # A grid folded onto itself is not one.
    for r in range(len(rows)):
        for c in range(len(cols)):
            if c and nodes[r][c][0] <= nodes[r][c - 1][0] or r and nodes[r][c][1] <= nodes[r - 1][c][1]:
                return None
    horizontal = [Rule(ys[r] / pt, xs[c] / pt, xs[c + 1] / pt)
                  for r in range(len(ys)) for c in range(len(xs) - 1) if across[r][c]]
    vertical = [Rule(xs[c] / pt, ys[r] / pt, ys[r + 1] / pt)
                for c in range(len(xs)) for r in range(len(ys) - 1) if down[r][c]]
    grids = [g for g in find_tables(horizontal, vertical, require_closed=True) if g.rows]
    if len(grids) != 1:
        return None
    grid = grids[0]
    if len(grid.rows) < 2 or len(grid.xs) < 3:
        return None
    evidence = traced * factor * (sum(sides) / len(sides)) ** 2
    return _straighten(image, factor, grid, hs, rows, xs, ys, nodes, pt, evidence)


def _straighten(image, factor, grid, hs, rows, xs, ys, nodes, pt, evidence):
    """Map every cell from its corners; a wide cell's rule is also sampled between them."""
    fine_x, pieces = [], []
    for c, (a, b) in enumerate(zip(xs, xs[1:])):
        n = max(1, round((b - a) / (4 * _STRIP)))
        pieces += [(c, k / n) for k in range(n)]
        fine_x += [a + (b - a) * k / n for k in range(n)]
    fine_x.append(xs[-1])
    pieces.append((len(xs) - 2, 1.0))
    mesh_nodes = []
    for r, keys in enumerate(rows):
        line = []
        for c, t in pieces:
            x, y = _bowed(hs, keys, nodes[r][c], nodes[r][c + 1], t)
            line.append((x * factor, y * factor))
        mesh_nodes.append(line)
    px, py = [round(x * factor) for x in fine_x], [round(y * factor) for y in ys]
    if any(b <= a for seq in (px, py) for a, b in zip(seq, seq[1:])):
        return None
    mesh = []
    for r in range(len(py) - 1):
        for c in range(len(px) - 1):
            nw, ne = mesh_nodes[r][c:c + 2]
            sw, se = mesh_nodes[r + 1][c:c + 2]
            mesh.append(((px[c], py[r], px[c + 1], py[r + 1]), (*nw, *sw, *se, *ne)))
    patch = image.transform((px[-1], py[-1]), Image.Transform.MESH, mesh, Image.Resampling.BICUBIC, fillcolor=255)
    left, right = [line[0] for line in mesh_nodes], [line[-1] for line in mesh_nodes]
    outline = mesh_nodes[0] + right[1:-1] + mesh_nodes[-1][::-1] + left[1:-1][::-1]
    cx, cy = sum(p[0] for p in outline) / len(outline), sum(p[1] for p in outline) / len(outline)
    grow = 3 * factor  # cover the outer rules themselves
    mask = tuple((x + (grow if x > cx else -grow), y + (grow if y > cy else -grow)) for x, y in outline)
    return BentGrid(patch, grid, mask, pt * factor, tuple(px), tuple(py), tuple(map(tuple, mesh_nodes)), evidence)


def _steps(gray, contrast, dx, dy):
    """Where the paper's own level changes across a line: the edge of a shaded band or a dark header."""
    ahead, back = ImageChops.offset(gray, -2 * dx, -2 * dy), ImageChops.offset(gray, 2 * dx, 2 * dy)
    return ImageChops.difference(ahead, back).point(lambda v: 255 if v >= contrast else 0)


def trace(gray, width, contrast, shaded):
    """One look at the page: (horizontal, vertical, page pixels per working pixel, ink for each)."""
    factor = min(gray.size) / width
    size = (round(gray.width / factor), round(gray.height / factor))
    if factor != 1:
        gray = gray.resize(size, Image.Resampling.BOX if factor > 1 else Image.Resampling.BICUBIC)
    level = upright = _ink(gray, contrast)
    if shaded:
        level = ImageChops.lighter(level, _steps(gray, contrast, 0, 1))
        upright = ImageChops.lighter(upright, _steps(gray, contrast, 1, 0))
    return (_tracks(level, _MIN_H), _tracks(upright.transpose(Image.Transpose.TRANSPOSE), _MIN_V), factor,
            (level, upright))


def _look(gray, *look):
    hs, vs, factor, ink = trace(gray, *look)
    if len(hs) < 2 or len(vs) < 2 or len(hs) > _MAX_TRACKS or len(vs) > _MAX_TRACKS:
        return []
    # A cell's side is followed with a pixel of slack to either side of it, never along it.
    wide = tuple(ImageChops.lighter(one, ImageChops.lighter(ImageChops.offset(one, dx, dy), ImageChops.offset(one, -dx, -dy)))
                 for one, (dx, dy) in zip(ink, ((0, 1), (1, 0))))
    return [g for group in _networks(hs, vs, wide) if (g := _grid(group, hs, vs, gray, factor, wide)) is not None]


def _box(mask):
    xs, ys = zip(*mask)
    return min(xs), min(ys), max(xs), max(ys)


def bent_grids(image) -> list[BentGrid]:
    """Closed ruled grids on a photographed page, straightened; none when the evidence is doubtful.

    Faint rules show only at a low contrast, where dense text makes false ones. The page is looked at several
    times, and of the grids found in one place the one with the most rules and the fewest gaps is kept.
    """
    if min(image.size) < 300 or max(image.size) > 4 * min(image.size):
        return []
    gray = image.convert("L")
    found = [g for look in _LOOKS for g in _look(gray, *look)]
    kept: list[BentGrid] = []
    for grid in sorted(found, key=lambda g: -g.evidence):
        x0, y0, x1, y1 = _box(grid.mask)
        if all(x1 <= a or c <= x0 or y1 <= b or d <= y0 for a, b, c, d in (_box(g.mask) for g in kept)):
            kept.append(grid)
    kept.sort(key=lambda g: _box(g.mask)[1])
    return kept if len(kept) <= _MAX_GRIDS else []
