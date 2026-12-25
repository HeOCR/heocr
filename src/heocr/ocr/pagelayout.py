"""What a page's regions are, by PP-DocLayoutV4: an optional check on tables without ruling lines, and the order around them.

Two columns of short notices can look like the rows of a table. Where heocr has found a table without ruling lines, the
model looks at the whole page. If it calls at least half of the table's text running text, heocr drops that table, and the
page's lines are read region by region in the model's order. A table the model has merely missed stays, and so does one
found in a chart. Nothing else on the page changes, and pages without such a table never reach the model.

The model is a download (``heocr --download-model pp_doclayout_v4``, 137 MB); without it this module does nothing.
``_ranks`` follows PaddleX's decoding of the model's order (Copyright (c) 2024 PaddlePaddle Authors, Apache-2.0).
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass

SIDE = 800  # pixels: the model's picture is a square of this side
TABLE = 21  # the model's class "table"
SURE = 0.5  # a region scored lower is left out
SAME = 0.6  # regions that share more than this of their union are one
# The model's classes for print that is read line by line: abstract, aside, contents, titles, header and footer, notes, page number, references, text.
WORDS = frozenset({0, 2, 4, 6, 7, 8, 10, 12, 16, 17, 18, 19, 22, 23, 24})
REFUSED = 0.5  # a table with as much of its text as this in such regions, outside the model's tables, is none
THREADS = 4


@dataclass
class Region:
    kind: int
    score: float
    box: tuple[float, float, float, float]  # in the page picture's pixels

    def holds(self, x: float, y: float) -> bool:
        return self.box[0] <= x <= self.box[2] and self.box[1] <= y <= self.box[3]


def _overlap(a, b) -> float:
    shared = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    return shared / (sum((q[2] - q[0]) * (q[3] - q[1]) for q in (a, b)) - shared + 1e-9)


def _without_cycles(edges: dict[tuple[int, int], float]) -> list[tuple[int, int]]:
    """The edges left when the weakest one of every cycle is taken out."""
    edges = dict(edges)

    def cycle():
        after = defaultdict(list)
        for a, b in edges:
            after[a].append(b)
        done: set[int] = set()
        for start in sorted(after):
            path, ways = [start], [iter(after[start])]
            if start in done:
                continue
            while path:
                step = next(ways[-1], None)
                if step is None:
                    done.add(path.pop())
                    ways.pop()
                elif step in path:
                    return path[path.index(step):]
                elif step not in done:
                    path.append(step)
                    ways.append(iter(after[step]))
        return None

    while (ring := cycle()) is not None:
        del edges[min(zip(ring, ring[1:] + ring[:1]), key=edges.__getitem__)]
    return list(edges)


def _ranks(follows, before) -> list[int]:
    """The regions in reading order, from the model's scores for "directly after" (``follows``) and "somewhere before"."""
    import numpy as np

    n = len(follows)
    edges = _without_cycles({(int(a), int(b)): float(follows[a, b]) for a, b in zip(*np.nonzero(follows > 0)) if a != b})
    chance = 1 / (1 + np.exp(-np.clip(before.astype(float), -500, 500)))
    np.fill_diagonal(chance, 0)
    group = list(range(n))

    def root(k):
        while group[k] != k:
            k = group[k]
        return k

    for a, b in edges:
        group[root(a)] = root(b)
    groups = defaultdict(list)
    for k in range(n):
        groups[root(k)].append(k)
    votes = chance.sum(0)
    out = []
    for members in sorted(groups.values(), key=lambda members: float(np.mean(votes[members]))):
        waits = {k: sum(b == k for _, b in edges) for k in members}
        free = [k for k in members if not waits[k]]
        while free:
            best = max(free, key=lambda k: (sum(chance[k][o] for o in free if o != k), -k))
            free.remove(best)
            out.append(best)
            for a, b in edges:
                if a == best:
                    waits[b] -= 1
                    if not waits[b]:
                        free.append(b)
    return out


class PageLayout:
    """The model, loaded on the first page that needs it."""

    def __init__(self, path, name: str, sha256: str):
        self.path, self.name, self.sha256, self._session = path, name, sha256, None

    def regions(self, image, rtl: bool = True) -> list[Region]:
        """The page's regions in reading order. A Hebrew page is shown in the mirror: the model learned on pages read from the left."""
        import numpy as np
        from PIL import Image

        if self._session is None:
            import onnxruntime

            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = min(THREADS, os.cpu_count() or 1)
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            options.log_severity_level = 3
            self._session = onnxruntime.InferenceSession(str(self.path), options, providers=["CPUExecutionProvider"])
        page = image.convert("RGB")
        page.thumbnail((1700, 1700))  # a scan's grain would otherwise be sampled as it falls
        small = page.transform((SIDE, SIDE), Image.Transform.AFFINE, (page.width / SIDE, 0, 0, 0, page.height / SIDE, 0), Image.Resampling.BICUBIC)
        pixels = np.asarray(small, np.float32).transpose(2, 0, 1) / 255
        if rtl:
            pixels = pixels[:, :, ::-1]
        one = np.ones((1, 2), np.float32)
        found, _, asked, before, follows = self._session.run(
            None, {"image": np.ascontiguousarray(pixels)[None], "im_shape": one * SIDE, "scale_factor": one})[:5]
        kept: list[tuple[int, Region]] = []
        wide, high = image.width / SIDE, image.height / SIDE
        for k in np.argsort(-found[:, 1], kind="stable"):
            if found[k][1] < SURE:
                break
            xs, ys = [float(v) for v in found[k][2::2]], [float(v) for v in found[k][3::2]]
            left, right = (SIDE - max(xs), SIDE - min(xs)) if rtl else (min(xs), max(xs))
            box = (left * wide, min(ys) * high, right * wide, max(ys) * high)
            if all(_overlap(other.box, box) <= SAME for _, other in kept):
                kept.append((int(k), Region(int(found[k][0]), float(found[k][1]), box)))
        if not kept:
            return []
        at = asked.reshape(-1)[[k for k, _ in kept]]  # a box's place in the two tables of order
        return [kept[k][1] for k in _ranks(follows[0][at][:, at], before[0][at][:, at])]


def for_document(doc, required: bool = False) -> PageLayout | None:
    """The document's model, or None where it is not downloaded or not wanted. A required model that is missing is a ValueError."""
    from heocr.models import PAGE_LAYOUT, ModelError, locate

    if not doc._layout_check:
        return None
    key = ("page_layout",)
    if key not in doc._ocr_engines:
        try:
            import numpy  # noqa: F401
            import onnxruntime  # noqa: F401

            doc._ocr_engines[key] = PageLayout(locate(PAGE_LAYOUT), PAGE_LAYOUT.name, PAGE_LAYOUT.sha256)
        except (ImportError, ModelError) as exc:
            if required:
                raise ValueError(f"the page layout model was asked for and cannot be used: {exc}") from exc
            doc._ocr_engines[key] = None
    return doc._ocr_engines[key]


def _middle(box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def refused(table, regions) -> bool:
    """Whether at least half of a table's letters and digits stand where the model sees running text and no table."""
    text = [(sum(c.isalnum() for c in word.text), *_middle(word.bbox)) for line in table.lines for word in line.words]
    total = sum(n for n, _, _ in text)
    running = 0
    for n, x, y in text:
        kinds = {region.kind for region in regions if region.holds(x, y)}
        running += n if kinds & WORDS and TABLE not in kinds else 0
    return total > 0 and running >= REFUSED * total


def _region_of(box, regions) -> int:
    """The smallest region that holds the middle of the box, else the nearest one."""
    x, y = _middle(box)
    inside = [k for k, region in enumerate(regions) if region.holds(x, y)]
    if inside:
        return min(inside, key=lambda k: (regions[k].box[2] - regions[k].box[0]) * (regions[k].box[3] - regions[k].box[1]))
    return min(range(len(regions)), key=lambda k: max(regions[k].box[0] - x, 0, x - regions[k].box[2]) ** 2
               + max(regions[k].box[1] - y, 0, y - regions[k].box[3]) ** 2)


def in_order(lines, regions):
    """The lines in the order of the regions, cut where they run on from one region into the next; None when they stay as they are."""
    from heocr.ocr import ordernet

    if len(lines) < 3 or not regions or not all(line.words for line in lines):
        return None
    pieces, height = ordernet.cut(lines)
    places = []  # each piece's region
    parts = []
    for piece in pieces:
        run, here = [], -1
        for word in piece.words:
            at = _region_of(word.bbox, regions)
            # A word that only leans out of its region is no reason to cut: a cut needs a space as wide as between columns.
            if run and at != here and _space(run[-1].bbox, word.bbox) > ordernet.GAP * height:
                parts.append(ordernet._Piece(piece.line, piece.number, run))
                run = []
            if not run:
                here = at
            run.append(word)
        parts.append(ordernet._Piece(piece.line, piece.number, run))
    for part in parts:
        votes: dict[int, int] = defaultdict(int)
        for word in part.words:
            votes[_region_of(word.bbox, regions)] += len(word.text)
        places.append(max(votes, key=votes.__getitem__))
    order = []
    for at in range(len(regions)):
        order += _rows([k for k, place in enumerate(places) if place == at], parts, height)
    return ordernet.rebuilt(lines, parts, order)


def _space(a, b) -> float:
    return max(a[0], b[0]) - min(a[2], b[2])


def _rows(members, pieces, height) -> list[int]:
    """The pieces of one region: row under row, each row from the right."""
    rows: list[tuple[float, list[int]]] = []
    for k in sorted(members, key=lambda k: pieces[k].y0 + pieces[k].y1):
        y = (pieces[k].y0 + pieces[k].y1) / 2
        if rows and y - rows[-1][0] < height / 2:
            rows[-1][1].append(k)
        else:
            rows.append((y, [k]))
    return [k for _, row in rows for k in sorted(row, key=lambda k: -pieces[k].x1)]
