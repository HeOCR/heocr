"""The reading order of a page's lines, by a small network that sees all of them at once.

Lines that run on over the space between two columns are cut there first. The network then says of every two pieces which is read
first and which follows directly, and the order that agrees best with all of that is taken.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from dataclasses import replace
from functools import lru_cache
from statistics import median

GAP, WIDE, SUPPORT = 0.5, 2.5, 2  # line heights: a space is a cut when it goes on as white in this many rows around, or is very wide
MOST = 400  # pieces
AFTER = 2.0  # weight of "follows directly" beside "is read before"


@lru_cache(maxsize=2)
def _session(path: str):
    from heocr._onnx import runtime

    ort = runtime()
    options = ort.SessionOptions()
    options.log_severity_level = 3  # errors only: its warnings are about the model file, not the document
    options.intra_op_num_threads = 1
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


class _Piece:
    def __init__(self, line, number, words):
        self.line, self.number, self.words = line, number, words
        self.x0, self.y0 = min(w.bbox[0] for w in words), min(w.bbox[1] for w in words)
        self.x1, self.y1 = max(w.bbox[2] for w in words), max(w.bbox[3] for w in words)
        self.text = " ".join(w.text for w in words)


def _leads(text: str) -> bool:
    """Dots that lead from an entry to its page number."""
    return len(text) >= 2 and (set(text) <= set(".…·_ ") or text.startswith("..") or text.endswith(".."))


def cut(lines):
    """The lines in pieces, and the usual line height."""
    height = median(line.bbox[3] - line.bbox[1] for line in lines)
    words = sorted(((w.bbox, k) for k, line in enumerate(lines) for w in line.words), key=lambda w: w[0][1])

    def white(low, high, y):
        found = 0
        for way in (1, -1):
            rows: dict[int, list] = {}
            for box, _ in words:
                off = way * ((box[1] + box[3]) / 2 - y)
                if 0.5 * height < off < 3.4 * height:
                    rows.setdefault(round(off / (1.25 * height)), []).append(box)
            for key in sorted(rows)[:2]:
                row = rows[key]
                found += (not any(b[0] < high - 0.1 * height and b[2] > low + 0.1 * height for b in row)
                          and any(b[2] <= low + 0.2 * height for b in row) and any(b[0] >= high - 0.2 * height for b in row))
        return found

    pieces = []
    for number, line in enumerate(lines):
        current = []
        for word in line.words:
            if current:
                a, b = current[-1].bbox, word.bbox
                low, high = (b[2], a[0]) if a[0] >= b[2] else (a[2], b[0])
                if (high - low > WIDE * height or high - low > GAP * height and white(low, high, (a[1] + a[3]) / 2) >= SUPPORT) and not (
                        _leads(current[-1].text) or _leads(word.text)):
                    pieces.append(_Piece(line, number, current))
                    current = []
            current.append(word)
        if current:
            pieces.append(_Piece(line, number, current))
    return pieces, height


def _marks(text: str) -> list[float]:
    s = text.strip()
    n = max(1, len(s))
    last, first = s[-1:], s[:1]
    return [min(n, 120) / 60, len(s.split()) / 10, last in ".!?", last in ",;", last == ":", last in "-–", first.isdigit(),
            first in "•■●*-–▪", first in "([", sum(c.isdigit() for c in s) / n, sum("א" <= c <= "ת" for c in s) / n,
            sum("a" <= c.lower() <= "z" for c in s) / n, s[1:2] in ".)" and n > 1]


CHARACTERS = " אבגדהוזחטיךכלםמןנסעףפץצקרשת0123456789.,:;-\"'()[]?!/%₪*=+&abcdefghijklmnopqrstuvwxyz"
CODE = {c: i + 3 for i, c in enumerate(CHARACTERS)}
SAME = str.maketrans({"״": '"', "׳": "'", "־": "-", "—": "-", "–": "-", "”": '"', "“": '"', "„": '"', "’": "'"})
SEEN = 48  # characters of a piece's end and of its beginning that the text part reads


def _codes(texts):
    """The last and the first characters of each text as numbers, as the network's text part learned them."""
    import numpy as np

    other = len(CHARACTERS) + 3
    ends, starts = np.zeros((len(texts), SEEN), np.int64), np.zeros((len(texts), SEEN), np.int64)
    for k, text in enumerate(texts):
        codes = [CODE.get(c, other) for c in text.lower().translate(SAME)]
        tail, head = codes[-SEEN:], codes[:SEEN]
        ends[k, SEEN - len(tail):] = tail
        starts[k, :len(head)] = head
    return ends, starts


def scores(pieces, height, path: str):
    import numpy as np

    session = _session(path)
    letters = [c for p in pieces for c in p.text if c.isalpha()]
    # The network learned from Hebrew pages. An English page is one in the mirror: its first column is the left one.
    mirrored = sum("א" <= c <= "ת" for c in letters) * 2 < len(letters)
    boxes = [[-p.x1, p.y0, -p.x0, p.y1] if mirrored else [p.x0, p.y0, p.x1, p.y1] for p in pieces]
    given = {"box": np.array(boxes, np.float32), "H": np.array([height], np.float32),
             "line": np.array([p.number for p in pieces], np.int64), "tf": np.array([_marks(p.text) for p in pieces], np.float32)}
    wanted = {item.name for item in session.get_inputs()}
    if "ea" in wanted:
        given["ea"], given["eb"] = _codes([p.text for p in pieces])
    before, after = session.run(None, {key: value for key, value in given.items() if key in wanted})
    return before.astype(float), after.astype(float)


UNSURE = 0.3  # where the network gives one step of its order a lower chance than this, the rules' order of the page stays
LAST: dict = {}  # how sure the network was of the last order it gave (``sureness``)


def sureness(before, order) -> dict:
    """How sure the network is of an order: of each piece and the next, the chance it gives that they stand so; the mean and
    the least of these."""
    import numpy as np

    p = 1 / (1 + np.exp(-np.clip(np.array([before[a, b] for a, b in zip(order, order[1:])]), -30, 30)))
    return {"mean": round(float(p.mean()), 4), "least": round(float(p.min()), 4), "pieces": len(order)} if len(p) else {}


def best_order(before, after, rounds: int = 60) -> list[int]:
    """The order with the highest sum of "before" over all pairs and of "directly after" over neighbours: from the pieces' own sums
    on, neighbouring runs of pieces change places as long as that gains something."""
    import numpy as np

    n = len(before)
    p = np.clip(before, -8, 8)
    np.fill_diagonal(p, 0)
    off = np.where(np.eye(n, dtype=bool), -1e9, after)
    follows = (np.maximum(after - np.logaddexp.reduce(off, 1, keepdims=True), -8) + np.maximum(after - np.logaddexp.reduce(off, 0, keepdims=True), -8)) / 2
    order = list(np.argsort(-(1 / (1 + np.exp(-p))).sum(1), kind="stable"))
    for _ in range(rounds):
        placed, chain = p[np.ix_(order, order)], follows[np.ix_(order, order)]
        total = np.zeros((n + 1, n + 1))
        total[1:, 1:] = placed.cumsum(0).cumsum(1)
        # links[i, j] joins the piece before cut i to the one after cut j.
        # The outside edges of the page have no neighbour. Pad those once
        # so every possible swap can use slices instead of full index grids.
        links = np.zeros((n + 1, n + 1), dtype=chain.dtype)
        links[1:, :n] = chain
        adjacent = links.diagonal()
        best = (1e-3, 0, 0, 0)
        for b in range(1, n):  # the runs [a, b) and [b, c) change places
            # Rows enumerate a < b, columns enumerate c > b, as in the tie break below.
            gain = -2 * (total[b, b + 1:] - total[:b, b + 1:] - total[b, b] + total[:b, b, None])
            old = adjacent[:b, None] + adjacent[b] + adjacent[b + 1:]
            new = links[:b, b, None] + links[b + 1:, :b].T + links[b, b + 1:]
            gain = gain + AFTER * (new - old)
            k = int(gain.argmax())
            if gain.flat[k] > best[0]:
                i, j = np.unravel_index(k, gain.shape)
                best = (gain.flat[k], int(i), b, int(j) + b + 1)
        _, a, b, c = best
        if not c:
            break
        order = order[:a] + order[b:c] + order[a:b] + order[c:]
    return [int(k) for k in order]


def _intact_crossing(pieces, order, first, last, above, below, height):
    """Confirm a single swap of complete runs across an unsplit heading."""
    title = pieces[order[first]]
    middle = (title.x0 + title.x1) / 2
    # The title extends into both columns. Check the outside neighbours
    # as well, so a right-column subheading cannot draw in a left sidebar.
    if (max(pieces[k].x1 for k in above) < title.x0 + height
            or min(pieces[k].x0 for k in below) > title.x1 - height):
        return False
    prev, following = pieces[order[first - 1]], pieces[order[last + 1]]
    if not (prev.x0 > middle and prev.y1 < title.y0 and following.x1 < middle and following.y0 > title.y1):
        return False
    # The source has upper left / title / lower right. Only undo the
    # model's title / lower right / upper left, with no internal reordering.
    return (order[first + 1:last + 1] == below + above
            and [*above, order[first], *below] == list(range(order[first - 1] + 1, order[last + 1])))


def _spanning_headings(pieces, order, height):
    """Keep a short centred title between the two sets of columns it separates.

    A space in the title can line up with the gutter. The network may read
    its right half, or the entire title, before the preceding left column.
    Require both geometry and the original line sequence to contradict the jump.
    """
    positions = {}
    for i, k in enumerate(order):
        positions.setdefault(pieces[k].number, []).append(i)
    for number, places in positions.items():
        first = places[0]
        if len(places) == 2:
            last = places[1]
            right, left = pieces[order[first]], pieces[order[last]]
            if not (0 < right.x0 - left.x1 <= height and min(len(right.words), len(left.words)) >= 2):
                continue
            middle = (right.x0 + left.x1) / 2
            stop = last
        elif len(places) == 1 and number - 1 in positions:
            # An intact title can jump over a short left column. The final
            # displaced piece must finish the source line just before the title.
            last = positions[number - 1][-1]
            left = right = pieces[order[first]]
            if not first or last + 1 >= len(order) or len(right.words) < 2:
                continue
            middle = (right.x0 + right.x1) / 2
            stop = last + 1
        else:
            continue
        if stop - first < 7:
            continue
        top, bottom = min(left.y0, right.y0), max(left.y1, right.y1)
        above, below = [], []
        for k in order[first + 1:stop]:
            piece = pieces[k]
            if piece.number < number and piece.x1 < middle and piece.y1 < top:
                above.append(k)
            elif piece.number > number and piece.x0 > middle and piece.y0 > bottom:
                below.append(k)
            else:
                break
        else:
            # The heading is inset at both ends. A row of two aligned cells is
            # not a heading, nor is a fragment of a line crossing the boundary.
            if (left.x0 - min((pieces[k].x0 for k in above), default=left.x0) < 2 * height
                    or max((pieces[k].x1 for k in below), default=right.x1) - right.x1 < 2 * height):
                continue
            groups = [{pieces[k].number for k in group} for group in (above, below)]
            if any(len(group) < 3 for group in groups):
                continue
            if any(positions[n][0] <= first or positions[n][-1] >= stop for group in groups for n in group):
                continue
            if len(places) == 1 and not _intact_crossing(pieces, order, first, last, above, below, height):
                continue
            order[first:last + 1] = [*above, *(order[i] for i in places), *below]
            break  # positions refer to the original permutation


def _finish_right_column(lines, pieces, order, height):
    """Restore a run of right-column lines stranded after the left column starts.

    Require the input to be two separate, aligned Hebrew prose columns already
    in right-to-left order. A spanning line or a return just for a footer is
    not evidence of a broken column.
    """
    if height <= 0:
        return
    middle = (min(line.bbox[0] for line in lines) + max(line.bbox[2] for line in lines)) / 2
    split = next((i for i, line in enumerate(lines) if line.bbox[2] < middle), len(lines))
    right, left = lines[:split], lines[split:]
    if min(len(right), len(left)) < 8 or abs(right[0].bbox[1] - left[0].bbox[1]) > 2 * height:
        return
    left_edge = max(line.bbox[2] for line in left)
    right_edge = min(line.bbox[0] for line in right)
    if not left_edge <= middle <= right_edge or right_edge - left_edge < height:
        return
    first = next(i for i, k in enumerate(order) if pieces[k].number >= split)
    late = [k for k in order[first:] if pieces[k].number < split]
    if not late or pieces[order[first]].number != split:
        return
    # Only move one continuous interval of whole source lines, in downward
    # order. Keep the network's other decisions, including within each side.
    start, end = min(late), max(late)
    if not start or end - start + 1 != len(late) or pieces[start - 1].number == pieces[start].number:
        return
    if pieces[end].number == pieces[end + 1].number:
        return
    run = lines[pieces[start].number:pieces[end].number + 1]
    bottom = min(max(line.bbox[3] for line in side) for side in (right, left))
    if sum(line.bbox[1] < bottom - 3 * height for line in run) < 3:
        return
    if any(a.bbox[1] > b.bbox[1] for a, b in zip(run, run[1:])):
        return
    for side in (right, left):
        if sum(len(line.words) >= 3 and sum("א" <= c <= "ת" for c in line.text) >= 10 for line in side) < 8:
            return
    # The original neighbours must still be together at the insertion point.
    at = order.index(start - 1) + 1
    if at >= len(order) or order[at] != end + 1:
        return
    order[at:] = [*range(start, end + 1), *(k for k in order[at:] if not start <= k <= end)]


def in_order(lines, path: str):
    """The lines in reading order, cut where they run on over a space between columns; None when they stay as they are."""
    lines_ = [line for line in lines if line.words]
    if len(lines_) < 3 or len(lines_) != len(lines):
        return None
    pieces, height = cut(lines)
    if not 3 <= len(pieces) <= MOST:
        return None
    before, after = scores(pieces, height, path)
    order = best_order(before, after)
    LAST.clear()
    LAST.update(sureness(before, order))
    if LAST.get("least", 1.0) < UNSURE:
        return None
    _spanning_headings(pieces, order, height)
    _finish_right_column(lines, pieces, order, height)
    runs: list[list] = []  # pieces of one line that follow one another are one line again
    for k in order:
        piece = pieces[k]
        if runs and runs[-1][-1][1].number == piece.number:
            runs[-1].append((k, piece))
        else:
            runs.append([(k, piece)])
    parts = []
    for run in runs:
        run.sort(key=lambda item: item[0])
        part = [run[0]]
        for item in run[1:]:
            if item[0] == part[-1][0] + 1:
                part.append(item)
            else:
                parts.append([piece for _, piece in part])
                part = [item]
        parts.append([piece for _, piece in part])
    runs = parts
    out, paragraph, last, counted = [], 0, None, set()
    first = {id(line): line.paragraph for line in lines}  # Tesseract's paragraphs, before they are renumbered here
    for run in runs:
        line, whole = run[0].line, len(run) == sum(p.number == run[0].number for p in pieces)
        if last is None or first[id(last[0])] != first[id(line)] or not whole or not last[1] or run[0].number != last[2] + 1:
            paragraph += 1
        last = (line, whole, run[0].number)
        words = [word for piece in run for word in piece.words]
        box = [f(w.bbox[k] for w in words) for k, f in ((0, min), (1, min), (2, max), (3, max))]
        if whole:  # the same line, so that what later steps know of it by its identity stays with it
            line.paragraph = ("order", str(paragraph))
            out.append(line)
            continue
        # What was counted on the line goes with its first part read, once: the others would count it again.
        once = id(line) not in counted
        counted.add(id(line))
        out.append(
                   replace(line, text=" ".join(w.text for w in words), words=words, confidences=[w.confidence for w in words], bbox=box,
                           paragraph=("order", str(paragraph)), numbers_replaced=line.numbers_replaced if once else 0,
                           number_readings=list(line.number_readings) if once else [],
                           latin_runs_reread=line.latin_runs_reread if once else 0,
                           marks_turned=line.marks_turned if once else Counter(), marks_unsure=line.marks_unsure if once else 0))
    return out


ROW, WORD = 0.5, 1.2  # line heights: pieces this level and this near are one line
NEXT = 3.0  # ... and a line this far below goes on a block


class _Level:
    """A piece as the photo route has it: a line with a box on the levelled page."""

    def __init__(self, box, number):
        self.x0, self.y0, self.x1, self.y1 = box[:4]
        self.line, self.number, self.text = box[4], number, box[4].text


def groups(boxes, path: str, lean: float = 0.0):
    """Levelled boxes ``[x0, y0, x1, y1, line]`` in reading order, as blocks of rows of lines (``pieces.in_order``); None for too few."""
    if not 3 <= len(boxes) <= MOST:
        return None
    pieces = [_Level([b[0] + lean * (b[1] + b[3]) / 2, b[1], b[2] + lean * (b[1] + b[3]) / 2, b[3], b[4]], k) for k, b in enumerate(boxes)]
    height = median(p.y1 - p.y0 for p in pieces)
    blocks, last = [], None
    before, after = scores(pieces, height, path)
    order = best_order(before, after)
    LAST.clear()
    LAST.update(sureness(before, order))
    if LAST.get("least", 1.0) < UNSURE:
        return None
    for k in order:
        piece = pieces[k]
        if last is not None and abs(piece.y0 + piece.y1 - last.y0 - last.y1) < 2 * ROW * height and 0 <= last.x0 - piece.x1 + 0.5 * height <= (WORD + 0.5) * height:
            blocks[-1][-1].append(piece.line)
        elif (last is not None and 0 < (piece.y0 + piece.y1 - last.y0 - last.y1) / 2 < NEXT * height
              and min(piece.x1, last.x1) > max(piece.x0, last.x0)):
            blocks[-1].append([piece.line])
        else:
            blocks.append([[piece.line]])
        last = piece
    return blocks


SHA256 = "23b2ce2cf41075262239af1542a4dbacb6a2c5356cde52d91bce05a064b6b4ad"  # order.onnx as pinned in the repository
PATH = os.environ.get("HEOCR_ORDER", str(Path(__file__).resolve().parent.parent / "models_data" / "order.onnx"))


def available() -> bool:
    """Whether the model file and onnxruntime are there."""
    try:
        import numpy  # noqa: F401
        from heocr._onnx import runtime

        runtime()
    except ImportError:
        return False
    return bool(PATH) and Path(PATH).is_file()


@lru_cache(maxsize=1)
def sha256() -> str:
    import hashlib

    return hashlib.sha256(Path(PATH).read_bytes()).hexdigest()
