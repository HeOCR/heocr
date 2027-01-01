"""A photographed page read piece by piece: a text detector finds the pieces of text (lines, and the cells of a table),
each is cut out straight and read by the page's own Tesseract model, and their positions give the reading order.

Tesseract's own page layout is made for flat scans. On a photo the sheet is tilted and bent, its light is uneven and the desk
shows around it, and ruled tables lose their rules: Tesseract then drops lines, joins table cells or reads them column by
column. A detector trained on photographs finds the text itself, so nothing depends on rules or straight rows.

The detector is PP-OCRv5 mobile (PaddlePaddle, Apache-2.0), run on the CPU by onnxruntime. Any model that gives a text
probability map can take its place (``Detector``). numpy and onnxruntime are imported only when a photo is read."""
from __future__ import annotations

import hashlib
import math
import os
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median

LONG_SIDE = 1440  # pixels: the size the page is shown to the detector at
PROBABILITY = 0.3  # a pixel is text from this probability ...
SCORE = 0.6  # ... and a piece is kept when its pixels average this much
GROW = 1.5  # the detector draws pieces thinner than the text: each grows by this times its area over its outline
BEND_FROM = 4.0  # times as long as high: a shorter piece is taken as straight
MIN_SIDE = 3  # pixels at the detector's size: anything thinner is dropped
MAX_PIECES = 3000
MARGIN_ENDS = 0.15  # of a piece's height, added at both ends of its cut ...
MARGIN_SIDES = 0.10  # ... and above and below it, or
MARGIN_NEAR = 0.05  # this much where another piece is closer than that
POINTED_BELOW = 0.15  # and this much more below it for the pointed reader's marks, where ``crnn.pointed_room`` is on (not by
# default): the detector's boxes hold the letters, and vowel marks hang lower. On 755 lines of 61 photos of a pointed book (training pages), 5.7 wrong marks per 100 became 1.7; 0.1 to
# 0.3 did about the same.
THREADS = 4  # of the detector, at most: left to itself it takes one per core of the machine, in every process
BATCH = 40  # pieces per Tesseract call
TOLD_BATCH = 16  # the same when a caller wants to know how far the reading is
RAW_DPI = 2  # a cut Tesseract found no line in is read as one line at this many times the page's resolution ...
RAW_WORDS = 3  # ... and that reading kept when it has this many words
DOUBTFUL = 60.0  # a piece whose words average less counts as unread ...
UNREAD_SHARE = 0.10  # ... and text may be missing from a page when this much of its text, by length, is unread
WAY_LINES = 6  # long lines read to see which way up a page is
WAY_SURE = 80.0  # a word counts from this confidence
WAY_PLAIN = 0.7  # of the letters sure as the page stands: it is the right way up
WAY_TIMES = 1.5  # the other way up needs this many times the sure letters ...
WAY_LETTERS = 20  # ... and this many
CLEARLY = 3.0  # times as much length one way as the other says which way the lines run; else the pieces' sizes do
LONG_PIECE = 4.0  # times as long as high is a long piece, and to be clear that lines run across a page, its long pieces ...
LONG_ACROSS = 0.5  # ... reach over this share of its width, together
COLUMNS_ROWS = 8  # rows of several columns side by side: fewer, and they may be the cells of a wide table
COLUMN_ROWS = 3  # rows a column of running text has at least
COLUMN_WIDTH = 8.0  # line heights: a narrower column is table cells or list numbers, read row by row
CLOSE_OVER = 0.4  # line heights: columns may stand so close that the detector's boxes, which are larger than the text, overlap by twice this
CLOSE_OUT = 0.12  # ... and a long line may reach over by this share of its length: a letter of the other column, or the rule between them
OUT, TOUCHING = 0.2, 0.1  # a line that reaches into the space between two columns, or a little over it, by this share of its length is its own column's, when at most this share of the lines does
CLOSE_ROWS = 6  # ... when each has this many lines ...
CLOSE_EDGE = 0.7  # ... and where they meet, their lines end within this many line heights of one place ...
CLOSE_STRAIGHT = 0.5  # ... this share of them
CLOSE_MORE = 2  # ... and they have this many times as many lines as columns further apart that were found
BESIDE_REACH = 18  # line heights up and down, whose lines say where the columns beside a piece end
BESIDE_SPACE = 4  # line heights between two columns, at most, for a piece to have been joined over it
WIDE = 0.15  # as many lines as the shorter column has may go further than that over the place where columns seem to meet
PART = 1.3  # times as long as its column's lines is a part of a cut piece, at most
GAP_SEEN = 0.3  # of that space must be bare of ink in the piece: a heading over both columns has at most a word's space there
SAME_GAP = 1.5  # line heights: two places this near are the same space between two columns, and the one that more lines stand at is taken
CLOSE_ROUNDS = 3  # of cutting joined lines, at most
STRIP = 0.3  # line heights: a strip of bare paper between two columns is at least this wide: more than between two letters ...
STRIP_LINES = 10  # ... and runs through this many lines
STRIP_MISS = 3  # a line it does not run through counts as this many that it does
STRIP_ALONE = 0.6  # no other place in those lines is bare in this share as many: letters of one width stand in a grid, with many strips
RULE_INK = 0.9  # of the height of the lines it runs through, an upright rule between two columns is ink this much, at least
RULE_WIDTH = 0.15  # line heights: and is this narrow, at most
RULE_GAP = 0.2  # line heights: the parts of a piece cut at a rule stand this far from it
RULE_BARE = 0.1  # a line is cut there only when beside the rule, that far on each side, at most this share of it is ink: a heading over both columns goes on through the rule
FULL_ROWS, FULL_LINES = 12, 0.6  # rows a column has, and this share of them fills its width, for it to be no table's
FILLED = 0.4  # of a column's height is lines
WORD_SPACE = 1.0  # line heights between two pieces of one line, at most
COLUMN_SINGLE = 0.7  # of a column's rows are one piece ...
COLUMN_FILL = 0.6  # ... and its middle row is this long against its longest
COLUMN_FULL, COLUMN_FULL_WIDTH = 0.33, 14.0  # or this share of its rows is nearly as long as the longest, and that is this many line heights long
BESIDE_ROWS = 5  # rows a narrow column has at least, to be told from a table's by where its lines stand
BESIDE_MATCH = 0.6  # of the shorter column's rows stand level with one of the other's, after the best shift: rows of a table
BESIDE_WIDE = 7.0  # line heights: one of the two sides has lines about this long, at least; two narrow ones are a table's
BESIDE_NEAR = 0.2  # line heights: rows this near are level
CUT_SAME = 0.8  # of the narrower one's width: a column and the one below it lie under one another ...
CUT_OVER = 0.2  # of the narrower one's width, at most, may two columns that stand side by side overlap
CUT_GAP = 1.5  # ... at most this many line heights apart: they are one column that was cut across
COLUMN_CROSSED = 0.05  # of the pieces may cross the empty strip between two columns
_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Unavailable(RuntimeError):
    """The detector cannot run here: its file, onnxruntime or numpy is missing."""


@dataclass
class Piece:
    """One piece of text, in page pixels: a rectangle turned to run along it, and how far its middle bends away from that."""

    centre: tuple[float, float]
    width: float  # along the text
    height: float  # of the text, not of the rectangle a bent line fills
    angle: float  # radians, clockwise on the page (y grows downwards); the text runs within 45 degrees of level
    bend: tuple[float, ...] = ()  # a polynomial (highest power first) of the place along the text, -1 to 1: the middle's offset

    def offset(self, along: float) -> float:
        """How far below the rectangle's middle line the text's middle is, ``along`` pixels from the centre."""
        place, value = max(-1.0, min(1.0, 2 * along / self.width)), 0.0
        for factor in self.bend:
            value = value * place + factor
        return value

    def corners(self) -> list[tuple[float, float]]:
        """Top left, top right, bottom right, bottom left."""
        c, s = math.cos(self.angle), math.sin(self.angle)
        (x, y), w, h = self.centre, self.width / 2, self.height / 2
        return [(x + a * w * c - b * h * s, y + a * w * s + b * h * c) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

    def bbox(self) -> list[float]:
        xs, ys = zip(*self.corners())
        return [min(xs), min(ys), max(xs), max(ys)]


def detector_for(doc, flag: bool = True) -> Detector | None:
    """The document's detector, loaded once; None, with a document flag, when it cannot run here. Without ``flag`` the page is
    no photo, and the document says nothing."""
    from heocr.api import IMAGE_FORMATS
    from heocr.models import PHOTO_DETECTOR, ModelError, locate

    key = ("photo_detector",)
    if key not in doc._ocr_engines:
        try:
            try:
                path = locate(PHOTO_DETECTOR)  # the cache or $HEOCR_MODELS, then the copy in the package: the pinned one
            except (ModelError, OSError) as exc:
                raise Unavailable("cannot locate the photo detector") from exc
            single_image = doc.format in IMAGE_FORMATS and doc.page_count == 1
            doc._ocr_engines[key] = Detector(path, PHOTO_DETECTOR.sha256, single_image=single_image)
            doc.components[f"photo_detector:{PHOTO_DETECTOR.name}"] = f"sha256:{PHOTO_DETECTOR.sha256}"
        except Unavailable:
            doc._ocr_engines[key] = None
    if flag and doc._ocr_engines[key] is None and "photo_detector_unavailable" not in doc.flags:
        doc.flags.append("photo_detector_unavailable")
    return doc._ocr_engines[key]


class Detector:
    """The text detector: ``find(image)`` gives the pieces of a PIL image."""

    def __init__(self, path: Path, sha256: str, threads: int = THREADS, *, single_image: bool = False):
        try:
            import numpy  # noqa: F401
            from heocr._onnx import runtime

            onnxruntime = runtime()
        except (ImportError, OSError) as exc:
            raise Unavailable("cannot load the photo reader's runtime") from exc
        try:
            data = Path(path).read_bytes()
        except OSError as exc:
            raise Unavailable("cannot read the photo detector") from exc
        if hashlib.sha256(data).hexdigest() != sha256:
            raise Unavailable("the detector's file is not the pinned one")
        try:
            options = onnxruntime.SessionOptions()
            if single_image:
                # No next page to reuse the buffers. Leave room for flattening the image and reading its lines.
                options.enable_cpu_mem_arena = False
            options.intra_op_num_threads = min(threads, os.cpu_count() or 1)
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")  # idle threads sleep: other work may need the CPU
            options.log_severity_level = 3
            from heocr._image_batch import photo_session

            self._session = photo_session(
                lambda: onnxruntime.InferenceSession(data, options, providers=["CPUExecutionProvider"])
            )
            self._input = self._session.get_inputs()[0].name
        except Exception as exc:
            # ONNX Runtime has its own exception types for invalid graphs and unavailable providers.
            raise Unavailable("cannot open the photo detector") from exc
        self.sha256 = sha256
        self._last: tuple | None = None  # the last image looked at, as a digest, and its pieces

    def probabilities(self, image):
        """The text probability map of the page at the detector's size, and the page's pixels per map pixel (x, y)."""
        import numpy as np
        from PIL import Image

        scale = LONG_SIDE / max(image.size)
        size = tuple(max(32, round(edge * scale / 32) * 32) for edge in image.size)
        small = image.convert("RGB").resize(size, Image.Resampling.BILINEAR, reducing_gap=2.0)
        pixels = np.asarray(small, np.float32)[:, :, ::-1] / 255
        pixels = ((pixels - np.array(_MEAN, np.float32)) / np.array(_STD, np.float32)).transpose(2, 0, 1)[None]
        found = self._session.run(None, {self._input: np.ascontiguousarray(pixels)})[0][0, 0]
        return found, (image.width / size[0], image.height / size[1])

    def find(self, image) -> list[Piece]:
        """The pieces of ``image``. A page may be asked about twice in a row, for its numbers and for its turn: it is looked at once."""
        rgb = image.convert("RGB")
        key = rgb.size, hashlib.blake2b(rgb.tobytes(), digest_size=16).digest()
        last = getattr(self, "_last", None)
        if last is None or last[0] != key:
            found, scale = self.probabilities(rgb)
            last = self._last = key, pieces_in(found, scale)
        return [replace(piece) for piece in last[1]]


def _components(mask):
    """The connected groups (8 neighbours) of a mask's pixels: ``(rows, first columns, last columns)`` of each one's runs."""
    import numpy as np

    padded = np.zeros((mask.shape[0], mask.shape[1] + 2), np.int8)
    padded[:, 1:-1] = mask
    step = np.diff(padded, axis=1)
    rows, first = np.nonzero(step == 1)
    last = np.nonzero(step == -1)[1] - 1
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    starts = np.searchsorted(rows, np.arange(mask.shape[0] + 1)).tolist()
    a, b = first.tolist(), last.tolist()
    for y in range(1, mask.shape[0]):
        i, j = starts[y - 1], starts[y]
        while i < starts[y] and j < starts[y + 1]:
            if a[i] <= b[j] + 1 and a[j] <= b[i] + 1:
                one, two = root(i), root(j)
                if one != two:
                    parent[max(one, two)] = min(one, two)
            if b[i] < b[j]:
                i += 1
            else:
                j += 1
    roots = np.array([root(i) for i in range(len(parent))], np.int64)
    order = np.argsort(roots, kind="stable")
    cuts = np.nonzero(np.diff(roots[order]))[0] + 1
    for group in np.split(order, cuts) if len(order) else ():
        yield rows[group], first[group], last[group]


def _hull(points):
    """The convex hull of integer points, in order."""
    points = sorted(set(points))
    if len(points) < 3:
        return points

    def half(points):
        out = []
        for p in points:
            while len(out) >= 2 and (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) <= (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0]):
                out.pop()
            out.append(p)
        return out[:-1]

    return half(points) + half(points[::-1])


def _tightest(hull):
    """The smallest rectangle around a hull: centre, the sides along and across its angle, and the angle."""
    import numpy as np

    points = np.array(hull, float)
    edges = np.roll(points, -1, axis=0) - points
    angles = np.unique(np.arctan2(edges[:, 1], edges[:, 0]) % (math.pi / 2)) if len(points) > 1 else np.zeros(1)
    c, s = np.cos(angles), np.sin(angles)
    along = points @ np.stack([c, s])
    across = points @ np.stack([-s, c])
    width, height = np.ptp(along, axis=0), np.ptp(across, axis=0)
    k = int(np.argmin(width * height))
    u, v = (along[:, k].max() + along[:, k].min()) / 2, (across[:, k].max() + across[:, k].min()) / 2
    return (u * c[k] - v * s[k], u * s[k] + v * c[k]), float(width[k]), float(height[k]), float(angles[k])


def pieces_in(found, scale=(1.0, 1.0)) -> list[Piece]:
    """The pieces of text a probability map shows, in page pixels (``scale``: page pixels per map pixel)."""
    import numpy as np

    out = []
    sums = np.concatenate([np.zeros((found.shape[0], 1)), np.cumsum(found, axis=1, dtype=np.float64)], axis=1)
    for rows, first, last in _components(found > PROBABILITY):
        if len(out) >= MAX_PIECES:
            break
        count = int((last - first + 1).sum())
        if (sums[rows, last + 1] - sums[rows, first]).sum() / count < SCORE:
            continue
        hull = _hull([*zip(first.tolist(), rows.tolist()), *zip(last.tolist(), rows.tolist())])
        (x, y), width, height, angle = _tightest(hull)
        if min(width, height) < MIN_SIDE:
            continue
        outline = sum(math.dist(p, q) for p, q in zip(hull, hull[1:] + hull[:1]))
        area = max(1.0, count - outline / 2 - 1)  # inside the line through the outer pixels' centres, as the outline is
        grow = 2 * GROW * area / outline
        width, height = width + grow, height + grow
        if angle > math.pi / 4:  # the side nearer to level is the text's own
            width, height, angle = height, width, angle - math.pi / 2
        out.append(_scaled(_bent(Piece((x, y), width, height, angle), grow, rows, first, last), scale))
    return out


def _bent(piece: Piece, grow: float, rows, first, last) -> Piece:
    """The piece with the bend its pixels show, and the height of its text alone. A short piece stays straight."""
    import numpy as np

    length = piece.width - grow
    if length < BEND_FROM * (piece.height - grow):
        return piece
    count = last - first + 1
    xs = np.repeat(first - np.concatenate([[0], np.cumsum(count)[:-1]]), count) + np.arange(count.sum()) - piece.centre[0]
    ys = np.repeat(rows, count) - piece.centre[1]
    c, s = math.cos(piece.angle), math.sin(piece.angle)
    along, across = xs * c + ys * s, ys * c - xs * s
    place = np.clip(np.floor(along + length / 2).astype(int), 0, int(length))
    thick = np.bincount(place)
    middle = np.bincount(place, across) / np.maximum(thick, 1)
    inner = (thick > 0) & (np.abs(np.arange(len(thick)) - len(thick) / 2) < 0.48 * len(thick))
    if inner.sum() < 12:
        return piece
    thickness = float(np.median(thick[inner]))
    x = (np.nonzero(inner)[0] + 0.5 - length / 2) * 2 / piece.width
    ratio = length / max(thickness, 1.0)
    bend = np.polyfit(x, middle[inner], 2 if ratio < 20 else 3 if ratio < 60 else 4)
    return Piece(piece.centre, piece.width, min(piece.height, thickness + grow_of(thickness)), piece.angle, tuple(bend.tolist()))


def grow_of(thickness: float) -> float:
    """What a long piece this thick grows by, both sides together: its area is half its outline's length times its thickness."""
    return 2 * GROW * thickness / 2


def _scaled(piece: Piece, scale) -> Piece:
    sx, sy = scale
    c, s = math.cos(piece.angle), math.sin(piece.angle)
    along, across = math.hypot(c * sx, s * sy), math.hypot(s * sx, c * sy)
    return Piece((piece.centre[0] * sx, piece.centre[1] * sy), piece.width * along, piece.height * across, math.atan2(s * sy, c * sx),
                 tuple(factor * across for factor in piece.bend))


def upright(pieces) -> bool:
    """Whether the text runs level rather than standing on its side: most of the pieces' length lies along the rows. A figure
    alone in its cell is taller than wide on a page that stands, so a table of them can be about even. There the text is as
    high as its sizes are alike: words differ in length, not in height."""
    level, standing = _lengths(pieces)
    if max(level, standing) >= CLEARLY * min(level, standing):
        return level >= standing
    return _spread([p.height for p in pieces]) <= _spread([p.width for p in pieces])


def _lengths(pieces) -> tuple[float, float]:
    """How much length lies along the rows, and how much along the columns: a piece that is about as high as long says neither."""
    return (sum(p.width for p in pieces if p.width > 1.5 * p.height), sum(p.height for p in pieces if p.height > 1.5 * p.width))


def clearly_level(pieces, page_width: float) -> bool:
    """Whether the text clearly runs level: ``CLEARLY`` times as much length along the rows as along the columns, and enough
    of it in long pieces. Where dark ruled lines hide the writing only scraps are found, and scraps of a page on its side
    can be a little wider than high."""
    level, standing = _lengths(pieces)
    long = sum(p.width for p in pieces if p.width >= LONG_PIECE * p.height)
    return level >= CLEARLY * standing and long >= LONG_ACROSS * page_width


def _spread(sizes) -> float:
    """How unlike sizes are: the upper quarter against the lower."""
    sizes = sorted(sizes)
    return sizes[3 * len(sizes) // 4] / sizes[len(sizes) // 4]


def cut_apart(image, pieces) -> list[Piece]:
    """The pieces with those cut in two that join a line of one column to the line beside it in the other. Where columns stand
    close, the detector can take both lines for one. The lines above and below tell where the two columns meet."""
    pieces = _cut_at_rule(image, _cut_at_strip(image, pieces))
    for _ in range(CLOSE_ROUNDS):  # what was cut tells more about the lines beside it
        before, pieces = len(pieces), _cut_beside(image, pieces)
        if len(pieces) == before:
            break
    return pieces


def _cut_beside(image, pieces) -> list[Piece]:
    """Pieces that reach over the space between two columns, cut there: the lines above and below tell where columns end and
    begin. One piece can reach over several such spaces."""
    if len(pieces) < 4 * CLOSE_ROWS:
        return pieces
    boxes, height = Level(pieces).boxes, median(piece.height for piece in pieces)
    leans = _leans(boxes, height)
    stood, page_x = (boxes, lambda x, y: x) if leans is None else (_stood(boxes, leans), _leaning_again(boxes, leans))
    out, gray = [], None
    for i, (piece, box) in enumerate(zip(pieces, stood)):
        cuts = []
        if box[2] - box[0] >= 1.3 * COLUMN_WIDTH * height and piece.height <= 1.6 * height:
            near = sorted((b for k, b in enumerate(stood) if k != i and abs(b[1] - box[1]) <= BESIDE_REACH * height and b[2] - b[0] > 2 * height),
                          key=lambda b: abs(b[1] - box[1]))
            edges = sorted(_edges_near(box, near, height))
            ends = [box[0], *(value for left, right, *_ in edges for value in (left, right)), box[2]]
            # Each part has to be a line of its column. Broken-off words that happen to end at one place make no column.
            if any(ends[2 * k + 1] - ends[2 * k] > PART * width or ends[2 * k + 3] - ends[2 * k + 2] > PART * other
                   for k, (_, _, width, other) in enumerate(edges)):
                edges = []
            for left, right, *_ in edges:
                gray = gray or image.convert("L")
                y = (box[1] + box[3]) / 2
                x = _gap_in(gray, piece, page_x(left, y), page_x(right, y))
                if x is not None and x[1] >= max(0.12 * piece.height, GAP_SEEN * (right - left)):
                    cuts.append(x[0])
        places = [-piece.width / 2, *sorted(cuts), piece.width / 2]
        out += [_part(piece, a, b) for a, b in zip(places, places[1:]) if b - a > 0.5 * height] if cuts else [piece]
    return out


def _edges_near(box, near, height) -> list[tuple[float, float, float, float]]:
    """Where, inside a piece's box, one column ends and the next begins, as the lines near it show: the left one's right edge and
    the right one's left edge, and how long their lines are. The lines of one of the two stand in a straight edge there, those of the other may be ragged, and
    hardly any line goes over it."""
    found = []
    for side in (2, 0):  # the straight edge is the left column's right one, or the right column's left one
        ends = sorted(b[side] for b in near if box[0] + 2 * height < b[side] < box[2] - 2 * height)
        while len(ends) >= CLOSE_ROWS:
            at = _most_near(ends, CLOSE_EDGE * height)
            edge = median([x for x in ends if abs(x - at) <= CLOSE_EDGE * height])
            ends = [x for x in ends if abs(x - at) > 3 * height]
            left = [b for b in near if b[2] <= edge + height and b[2] >= edge - 12 * height]
            right = [b for b in near if b[0] >= edge - height and b[0] <= edge + 12 * height]
            over = sum(b[0] < edge - 2 * height and b[2] > edge + 2 * height for b in near)
            if min(len(left), len(right)) < CLOSE_ROWS or over > 0.5 * min(len(left), len(right)):
                continue
            own, other = (left, right) if side == 2 else (right, left)
            if (sum(abs(b[side] - edge) <= CLOSE_EDGE * height for b in own) < CLOSE_STRAIGHT * len(own)
                    or min(long := [sorted(b[2] - b[0] for b in part)[3 * len(part) // 4] for part in (left, right)]) < COLUMN_WIDTH * height
                    or box[2] - box[0] < 1.2 * max(long)):  # no longer than a line of one column
                continue
            # Lines that go far over a whole column on either side are the page's own: its text stands in one wide column.
            wide = sum(b[0] < edge - 2 * height and b[2] > edge + 2 * height and (edge - b[0] > PART * long[0] or b[2] - edge > PART * long[1]) for b in near)
            if wide >= 2 and wide > WIDE * min(len(left), len(right)):
                continue
            # Two lines joined reach to the outer edge of one of the columns, or nearly; a heading over both stands in the middle.
            outer = max(sorted(b[2] for b in right)[::-1][len(right) // 8] - box[2], 0.0), max(box[0] - sorted(b[0] for b in left)[len(left) // 8], 0.0)
            if min(outer) > 2 * height:
                continue
            # A fold moves the columns a little: the nearest lines say where the edge is at this piece.
            edge = median([b[side] for b in own if abs(b[side] - edge) <= 2 * CLOSE_EDGE * height][:CLOSE_ROWS])
            reach = sorted((b[0] if side == 2 else -b[2]) for b in other[:2 * CLOSE_ROWS])[min(2 * CLOSE_ROWS, len(other)) // 5]
            a, b = (edge, reach) if side == 2 else (-reach, edge)
            if -2 * CLOSE_OVER * height <= b - a <= BESIDE_SPACE * height and not any(abs(a - c) < 2 * height for c, *_ in found):
                found.append((a, b, *long))
    return found


def _cut_at_rule(image, pieces) -> list[Piece]:
    """The pieces with those cut in two that an upright printed rule runs through, when it runs unbroken from the first to the last
    of ``STRIP_LINES`` lines or more: columns of verse set on one leading, with a rule between them, are joined by the detector line by
    line, and the rule leaves no bare strip. A letter's stroke is no rule: it does not go on between the lines."""
    import numpy as np

    if len(pieces) < STRIP_LINES:
        return pieces
    height = median(piece.height for piece in pieces)
    wide = [i for i, p in enumerate(pieces) if p.width >= 2.2 * COLUMN_WIDTH * height and p.height <= 1.6 * height]
    if len(wide) < STRIP_LINES:
        return pieces
    gray = np.asarray(image.convert("L"), dtype=np.int16)
    paper, ink = np.percentile(gray, 60), np.percentile(gray, 2)
    if paper - ink < 40:
        return pieces
    dark = gray < (paper + ink) / 2
    span = max(1, round(RULE_WIDTH * height / 2))
    near = dark.copy()  # a rule some pixels wide, and not quite upright, is still found at one place
    for k in range(1, span + 1):
        near[:, k:] |= dark[:, :-k]
        near[:, :-k] |= dark[:, k:]
    slope = math.tan(median(pieces[i].angle for i in wide))  # sideways per pixel down, for a rule square to the lines
    top = max(0, round(min(pieces[i].centre[1] for i in wide)))
    bottom = min(gray.shape[0], round(max(pieces[i].centre[1] for i in wide)))
    if bottom - top < STRIP_LINES * height:
        return pieces
    rows = np.arange(top, bottom, 2)
    middle = (top + bottom) / 2
    shift = np.rint(-slope * (rows - middle)).astype(int)
    xs = np.arange(gray.shape[1])
    places = xs[None, :] + shift[:, None]
    inside = (places >= 0) & (places < gray.shape[1])
    covered = np.where(inside, near[rows[:, None], np.clip(places, 0, gray.shape[1] - 1)], False).mean(0)
    rules = [int(x) for x in np.flatnonzero(covered >= RULE_INK)]
    if not rules:
        return pieces
    groups, out = [], []
    for x in rules:  # the places of one rule, each rule once
        if groups and x - groups[-1][-1] <= 2 * span + 1:
            groups[-1].append(x)
        else:
            groups.append([x])
    lines = {i for i in wide}
    for i, piece in enumerate(pieces):
        cuts = []
        if i in lines:
            c, s = math.cos(piece.angle), math.sin(piece.angle)
            for group in groups:
                x = (group[0] + group[-1]) / 2 - slope * (piece.centre[1] - middle)
                along = (x - piece.centre[0]) / c if c else 0.0
                if abs(along) <= piece.width / 2 - COLUMN_WIDTH * height and _bare_beside(dark, x, piece, span, RULE_GAP * height):
                    cuts.append(along)
        if not cuts:
            out.append(piece)
            continue
        gap = RULE_GAP * height
        places = [-piece.width / 2, *sorted(cuts), piece.width / 2]
        stretches = [(a + (gap if k else 0), b - (gap if k < len(places) - 2 else 0)) for k, (a, b) in enumerate(zip(places, places[1:]))]
        out += [_part(piece, a, b) for a, b in stretches if b - a > 0.5 * height]  # between the strokes of a double rule: no line
    return out


def _bare_beside(dark, x: float, piece: Piece, span: int, reach: float) -> bool:
    """Whether a line has bare paper on both sides of a rule at ``x``: ink at most ``RULE_BARE`` of its height, ``reach`` wide."""
    top, bottom = max(0, round(piece.centre[1] - piece.height / 2)), min(dark.shape[0], round(piece.centre[1] + piece.height / 2))
    if bottom <= top:
        return False
    for a, b in ((x - span - 1 - reach, x - span - 1), (x + span + 1, x + span + 1 + reach)):
        a, b = max(0, round(a)), min(dark.shape[1], round(b))
        if b <= a or dark[top:bottom, a:b].mean() > RULE_BARE:
            return False
    return True


def _cut_at_strip(image, pieces) -> list[Piece]:
    """The pieces with those cut in two that a strip of bare paper runs through, when it runs through the lines of two columns the
    detector joined all the way down: no line then tells where they meet. Spaces between words are as wide, but do not stand one
    under another through ``STRIP_LINES`` lines. The strip stands square to the lines, also on a tilted page."""
    import numpy as np

    if len(pieces) < STRIP_LINES:
        return pieces
    height = median(piece.height for piece in pieces)
    wide = sorted((i for i, p in enumerate(pieces) if p.width >= 2.2 * COLUMN_WIDTH * height and p.height <= 1.6 * height),
                  key=lambda i: pieces[i].centre[1])
    if len(wide) < STRIP_LINES:
        return pieces
    gray = image.convert("L")
    slope = -math.tan(median(pieces[i].angle for i in wide))
    gaps = {i: _gaps(gray, pieces[i]) for i in wide}
    step = max(1.0, STRIP * height / 4)
    best = None
    for lean in (slope + k * 0.003 for k in range(-3, 4)):
        # Where each line has bare paper, moved as if the strip stood upright.
        left = min(pieces[i].centre[0] - lean * pieces[i].centre[1] - pieces[i].width / 2 for i in wide)
        right = max(pieces[i].centre[0] - lean * pieces[i].centre[1] + pieces[i].width / 2 for i in wide)
        places = np.arange(left, right, step)
        bare = np.zeros((len(wide), len(places)), bool)
        within = np.zeros_like(bare)
        for row, i in enumerate(wide):
            piece = pieces[i]
            moved = lean * piece.centre[1]
            edge = COLUMN_WIDTH * height
            within[row] = (places > piece.centre[0] - moved - piece.width / 2 + edge) & (places < piece.centre[0] - moved + piece.width / 2 - edge)
            for a, b in gaps[i]:
                bare[row] |= (places >= a - moved + STRIP * height / 2) & (places <= b - moved - STRIP * height / 2)
        for k in np.flatnonzero((bare & within).sum(0) >= STRIP_LINES):
            total = first = 0
            for row in range(len(wide)):  # the stretch of lines with the most of it; a line without it weighs as several with it
                if not within[row, k]:
                    continue  # a line of one column: it says nothing
                total += 1 if bare[row, k] else -STRIP_MISS
                if total <= 0:
                    total, first = 0, row + 1
                elif total >= STRIP_LINES and (best is None or total > best[0]):
                    lines = bare[first:row + 1] & within[first:row + 1]
                    others = lines.sum(0)[np.abs(places - places[k]) > height]
                    if not len(others) or others.max() < STRIP_ALONE * lines[:, k].sum():
                        best = total, lean, float(places[k]), first, row
    if best is None:
        return pieces
    _, lean, place, first, last = best
    inside = set(wide[first:last + 1])
    out = []
    for i, piece in enumerate(pieces):
        x = place + lean * piece.centre[1]
        gap = next(((a, b) for a, b in gaps[i] if a <= x <= b), None) if i in inside else None
        if gap is None:
            out.append(piece)
        else:
            along = ((gap[0] + gap[1]) / 2 - piece.centre[0]) / math.cos(piece.angle)
            out += [_part(piece, -piece.width / 2, along), _part(piece, along, piece.width / 2)]
    return out


def _gaps(gray, piece: Piece) -> list[tuple[float, float]]:
    """From where to where, in the page's x, there is no ink in the piece's line: its spaces between words, or between columns."""
    image, back = cut(gray, piece)
    inner = image.crop((0, image.height // 5, image.width, image.height - image.height // 5))
    low, high = inner.getextrema()
    ink = [value > 255 * 0.04 for value in inner.point(lambda v: 255 if v < low + 0.55 * (high - low) else 0).resize((image.width, 1), 4).tobytes()]
    out, start = [], None
    for k, dark in enumerate([*ink, True]):
        if not dark and start is None:
            start = k
        elif dark and start is not None:
            if k - start >= STRIP * piece.height:
                out.append((back(start, image.height / 2)[0], back(k, image.height / 2)[0]))
            start = None
    return out


def _gap_in(gray, piece: Piece, left: float, right: float) -> tuple[float, float] | None:
    """The middle, along the piece, and the width of the widest gap in its ink about where the left column ends and the right one begins; a thin
    rule may stand in the gap."""
    image, back = cut(gray, piece)
    if image.width < 4 * image.height:
        return None
    inner = image.crop((0, image.height // 5, image.width, image.height - image.height // 5))
    low, high = inner.getextrema()
    ink = [value > 255 * 0.04 for value in inner.point(lambda v: 255 if v < low + 0.55 * (high - low) else 0).resize((image.width, 1), 4).tobytes()]
    ends = sorted(min(range(image.width), key=lambda k, at=at: abs(back(k, image.height / 2)[0] - at)) for at in (left, right))
    first, last = max(0, round(ends[0] - piece.height)), min(image.width, round(ends[1] + piece.height))
    gaps, start = [], None
    for k in range(first, last + 1):
        blank = k < last and not ink[k]
        if blank and start is None:
            start = k
        elif not blank and start is not None:
            gaps.append([start, k])
            start = None
    joined: list[list[int]] = []
    for gap in gaps:  # over a rule
        if joined and gap[0] - joined[-1][1] <= max(2, 0.08 * piece.height):
            joined[-1][1] = gap[1]
        else:
            joined.append(gap)
    joined = [gap for gap in joined if gap[1] - gap[0] >= 0.12 * piece.height
              and gap[0] <= ends[1] + 0.2 * piece.height and gap[1] >= ends[0] - 0.2 * piece.height]  # where the columns meet
    if not joined:
        return None
    a, b = max(joined, key=lambda gap: gap[1] - gap[0])
    return (a + b) / 2 - image.width / 2, float(b - a)


CUT_THROUGH = 0.02  # of a piece's height (at least 2 pixels): ink that goes on this far past an edge is cut through by it


def cut_through(roomy, height: int, piece: Piece) -> bool:
    """Whether the lower edge of a piece's own cut (``height`` rows) goes through ink, seen in ``roomy``, the same cut with more
    room below: then part of a vowel mark (or of a long letter) is missing from the piece's own cut."""
    import numpy as np

    gray = np.asarray(roomy.convert("L")).astype(float)
    body = gray[max(0, height - round(piece.height)) : height]
    ink = gray[height - 1 : height + max(2, round(CUT_THROUGH * piece.height))] < (np.median(gray) + np.percentile(body, 3)) / 2
    ink[:, : round(MARGIN_ENDS * piece.height) // 2] = False
    reached = ink[0]
    for row in ink[1:]:
        wide = reached.copy()
        wide[1:] |= reached[:-1]
        wide[:-1] |= reached[1:]
        reached = row & wide
    return bool(reached.any())


def _part(piece: Piece, start: float, end: float) -> Piece:
    """The stretch of a piece from ``start`` to ``end`` (pixels along it, from its middle)."""
    import numpy as np

    along, c, s = (start + end) / 2, math.cos(piece.angle), math.sin(piece.angle)
    bend = ()
    if piece.bend:
        places = np.linspace(-1, 1, 9)
        bend = tuple(float(v) for v in np.polyfit(places, [piece.offset(along + place * (end - start) / 2) for place in places], len(piece.bend) - 1))
    return Piece((piece.centre[0] + along * c, piece.centre[1] + along * s), end - start, piece.height, piece.angle, bend)


def frame(piece: Piece, near: bool = False, below: float = 0.0):
    """The size of a piece's level image, with its margins, and ``back(x, y)``: the page position of a position in that image.
    ``below`` adds that share of the piece's height under it."""
    ends, sides = MARGIN_ENDS * piece.height, (MARGIN_NEAR if near else MARGIN_SIDES) * piece.height
    width, height = max(8, round(piece.width + 2 * ends)), max(8, round(piece.height + 2 * sides))
    c, s = math.cos(piece.angle), math.sin(piece.angle)
    middle = height / 2
    height += round(below * piece.height)

    def back(x, y):
        along, across = x - width / 2, y - middle
        if piece.bend:
            across += piece.offset(along)
        return piece.centre[0] + c * along - s * across, piece.centre[1] + s * along + c * across

    return width, height, back


def cut(gray, piece: Piece, near: bool = False, paper: int = 255, below: float = 0.0):
    """The piece as a level image at the page's own resolution, and ``back`` (``frame``, also for ``below``). Where the cut
    reaches past the page it is filled with ``paper``."""
    from PIL import Image

    width, height, back = frame(piece, near, below)
    if piece.bend:
        step = max(4, round(piece.height / 2))
        edges = [*range(0, width, step), width]
        patches = [((x0, 0, x1, height), [v for x, y in ((x0, 0), (x0, height), (x1, height), (x1, 0)) for v in back(x, y)])
                   for x0, x1 in zip(edges, edges[1:])]
        image = gray.transform((width, height), Image.Transform.MESH, patches, Image.Resampling.BICUBIC, fillcolor=paper)
    else:
        c, s = math.cos(piece.angle), math.sin(piece.angle)
        x0, y0 = back(0, 0)
        image = gray.transform((width, height), Image.Transform.AFFINE, (c, -s, x0, s, c, y0), Image.Resampling.BICUBIC, fillcolor=paper)
    return image, back


def _near(pieces, i: int) -> bool:
    x0, y0, x1, y1 = pieces[i].bbox()
    reach = MARGIN_SIDES * pieces[i].height
    return any(min(x1, b[2]) > max(x0, b[0]) and b[1] < y1 + reach and b[3] > y0 - reach
               for j, other in enumerate(pieces) if j != i for b in (other.bbox(),))


def stand(engine, image, pieces, find, vote=None):
    """Which way up the page is, before it is read: ``(degrees, image, pieces)``, turned counter-clockwise by ``degrees`` so
    that it stands, with its pieces found again (``find``). Lines that run up and down show a page on its side. Its head is
    found by reading a few long lines both ways up; a page whose lines read well as they are costs that one small reading.
    ``vote(cuts)``, when given, is asked first: 1 (they stand: nothing is read), -1 (they are on their heads: believed
    unless they read well as they are), or 0 when it cannot tell."""
    from PIL import Image

    degrees = 0
    if not upright(pieces):
        degrees, image = 90, image.transpose(Image.Transpose.ROTATE_90)
        pieces = find(image)
    longest = sorted(pieces, key=lambda p: p.width / max(p.height, 1) ** 0.5, reverse=True)[:WAY_LINES]
    if not longest:
        return 0, None, []
    gray = image.convert("L")
    cuts = [cut(gray, piece)[0] for piece in longest]

    def sure(images):
        results = engine.recognize_batch(images, 300, psm=7)
        words = [word for result in results for line in result.lines for word in line.words]
        letters = [(sum(ch.isalnum() for ch in word.text), word.confidence) for word in words]
        total = sum(count for count, _ in letters)
        return sum(count for count, confidence in letters if confidence >= WAY_SURE), total

    answer = vote(cuts) if vote is not None else 0
    if answer < 1:
        read, total = sure(cuts)
        if total and read >= WAY_PLAIN * total:
            answer = 1  # lines that read well stand, whatever the vote
        elif answer == 0:
            other, _ = sure([c.transpose(Image.Transpose.ROTATE_180) for c in cuts])
            answer = -1 if other > WAY_TIMES * read and other >= WAY_LETTERS else 1
    if answer < 0:
        degrees, image = degrees + 180, image.transpose(Image.Transpose.ROTATE_180)
        pieces = find(image)
    return degrees, image, pieces


LEVEL_EVEN = (0.3, 0.0, 3.0)  # how many long lines' weight says that the tilt is the same all over the page: tried in turn ...
LEVEL_BETTER = 1.05  # ... and one is taken when it stacks the pieces in rows this many times as well as the first


CURL_EVEN = (0.3, 0.03, 0.003)  # the same for a sheet that curls ...
PRESSED = 0.02  # of the pieces may come to lie over one another, more than on the sheet taken as flat: else the slope is wrong
CURL_PIECES = 30  # ... with this many long lines, at least ...
CURL_BETTER = 1.1  # ... which is taken for one when that stacks the pieces in rows this many times as well


class Level:
    """The page with its rows made level: a camera held at an angle tilts them by an amount that changes over the page.
    ``boxes`` are the pieces' boxes there, and ``lean`` is how far the columns lean (``_lean``)."""

    def __init__(self, pieces):
        self.lean = _lean(pieces)
        tilts = _tilts(pieces)
        ways = [[self._box(piece, tilt) for piece in pieces] for tilt in tilts]
        # A few long lines set at a hair must not bend a flat table; a curled sheet is bent. The rows tell.
        stacked = [_in_rows(way) for way in ways] if len(ways) > 1 else [1.0]
        best = max(range(len(ways)), key=lambda k: stacked[k] * (1 if k else LEVEL_BETTER))
        # A sheet that curls has a slope no even change describes: the rows have to say so more clearly.
        for tilt in _curls(pieces) if len(ways) > 1 else ():
            way = [self._box(piece, tilt) for piece in pieces]
            if _pressed(way) > _pressed(ways[0]) + PRESSED * len(pieces):
                continue
            if (score := _in_rows(way)) > CURL_BETTER * stacked[best] or len(tilts) > len(LEVEL_EVEN) and score > stacked[best]:
                tilts, ways, stacked, best = [*tilts, tilt], [*ways, way], [*stacked, score], len(ways)
        self.boxes = ways[best]
        self._pieces, self._tilt = pieces, tilts[best]

    def rows(self) -> list[list[float]]:
        """The pieces' boxes with the tilt moved until they stand in rows best: for tables, whose short cells say little about the
        slope by themselves. Running text has no rows across its columns, and keeps ``boxes``."""
        tilt = _by_rows(self._pieces, self.boxes, self._tilt)
        return self.boxes if tilt == self._tilt else [self._box(piece, tilt) for piece in self._pieces]

    @staticmethod
    def _box(piece, plane):
        a, b, c, *curl = plane
        xs = [x for x, _ in piece.corners()]
        bend = [piece.offset(place * piece.width / 2) for place in (-0.8, -0.4, 0.0, 0.4, 0.8)]
        x, y = piece.centre[0], piece.centre[1] + sum(bend) / len(bend)
        y -= a * x + b * x * x / 2 + c * x * y + (_curled(x, y, *curl) if curl else 0.0)
        return [min(xs), y - piece.height / 2, max(xs), y + piece.height / 2]


def _tilts(pieces):
    """What the long pieces say about the slope of the rows, as ``a + b * x + c * y``: one answer, or one for each ``LEVEL_EVEN``."""
    import numpy as np

    slope = np.tan([p.angle for p in pieces])
    centres = np.array([p.centre for p in pieces], float)
    long = np.array([p.width > 3 * p.height and abs(math.tan(p.angle)) < 0.6 for p in pieces])
    if long.sum() < 6:
        return [(float(np.median(slope[long])) if long.any() else 0.0, 0.0, 0.0)]
    origin, spread = centres.mean(0), max(1.0, np.abs(centres - centres.mean(0)).max())
    design = np.c_[np.ones(len(pieces)), (centres - origin) / spread]
    length = np.array([p.width for p in pieces]) * long
    planes = []
    for lines in LEVEL_EVEN:
        even = math.sqrt(lines * float(np.median(length[long])) / 0.01) * np.eye(3)[1:]
        weight = length
        for _ in range(8):  # the middle plane, not the mean: a title set at a slant does not tilt the page
            root = np.sqrt(weight)
            plane = np.linalg.lstsq(np.r_[design * root[:, None], even], np.r_[slope * root, 0, 0], rcond=None)[0]
            weight = length / np.maximum(np.abs(design @ plane - slope), 0.003)
        b, c = (plane[1:] / spread).tolist()
        planes.append((float(plane[0]) - b * origin[0] - c * origin[1], b, c))
    return planes


def _curled(x: float, y: float, middle, spread: float, curl) -> float:
    """How far the rows have risen at a place, beyond what a slope that changes evenly explains: the sum of ``_curls`` along x."""
    x, y = (x - middle[0]) / spread, (y - middle[1]) / spread
    return spread * sum(v * t for v, t in zip(curl, (x ** 3 / 3, x * x * y / 2, x * y * y, x ** 4 / 4, x ** 3 * y / 3)))


def _curls(pieces):
    """What the long pieces say about the slope of the rows on a sheet that curls: a slope that also changes unevenly across and
    down the page, as ``(a, b, c, middle, spread, curl)``; one answer for each ``CURL_EVEN``."""
    import numpy as np

    slope = np.tan([p.angle for p in pieces])
    centres = np.array([p.centre for p in pieces], float)
    long = np.array([p.width > 3 * p.height and abs(math.tan(p.angle)) < 0.6 for p in pieces])
    if long.sum() < CURL_PIECES:
        return []
    middle, spread = centres.mean(0), max(1.0, np.abs(centres - centres.mean(0)).max())
    x, y = ((centres - middle) / spread).T
    design = np.stack([np.ones(len(pieces)), x, y, x * x, x * y, y * y, x ** 3, x * x * y], 1)
    length = np.array([p.width for p in pieces]) * long
    out = []
    for lines in CURL_EVEN:
        even = math.sqrt(lines * float(np.median(length[long])) / 0.01) * np.eye(design.shape[1])[1:]
        weight = length
        for _ in range(8):
            root = np.sqrt(weight)
            fit = np.linalg.lstsq(np.r_[design * root[:, None], even], np.r_[slope * root, np.zeros(len(even))], rcond=None)[0]
            weight = length / np.maximum(np.abs(design @ fit - slope), 0.003)
        b, c = (fit[1:3] / spread).tolist()
        out.append((float(fit[0]) - b * middle[0] - c * middle[1], b, c, middle.tolist(), float(spread), fit[3:].tolist()))
    return out


def _pressed(boxes) -> int:
    """How many boxes lie over one another at one height: lines that a levelling has pressed into one, which no page has."""
    height = median(box[3] - box[1] for box in boxes)
    ordered, found = sorted(boxes, key=lambda b: b[1] + b[3]), 0
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            if b[1] + b[3] - a[1] - a[3] > height:  # twice the distance of their middles
                break
            found += min(a[2], b[2]) - max(a[0], b[0]) > 0.5 * min(a[2] - a[0], b[2] - b[0])
    return found


def _in_rows(boxes) -> float:
    """How well boxes stand in rows: the pairs of them at one height, counted in strips half a line high at two offsets."""
    import numpy as np

    height = median(box[3] - box[1] for box in boxes)
    place = np.array([(box[1] + box[3]) / 2 for box in boxes]) / (0.5 * height)
    return float(sum(int((np.unique(np.floor(place + start), return_counts=True)[1] ** 2).sum()) for start in (0.0, 0.5)))


ROWS_PIECES = 12  # fewer pieces say nothing about rows
ROWS_BETTER = 1.1  # times as well in rows as before, or the tilt is left
ROWS_ROUNDS = 4  # of moving it: in steps of half a line across the page, halved when none helps


def _by_rows(pieces, boxes, tilt):
    import numpy as np

    if len(pieces) < ROWS_PIECES:
        return tilt
    height = median(p.height for p in pieces)
    a, b, c, *curl = tilt
    x = np.array([p.centre[0] for p in pieces], float)
    levelled = np.array([(box[1] + box[3]) / 2 for box in boxes])
    y = np.array([p.centre[1] for p in pieces], float)
    wide, tall = max(1.0, float(np.ptp(x))), max(1.0, float(np.ptp(y)))

    def rows(moved):
        place = (levelled - (moved[0] * x + moved[1] * x * x / 2 + moved[2] * x * y)) / (0.5 * height)
        return sum(int((np.unique(np.floor(place + start), return_counts=True)[1] ** 2).sum()) for start in (0.0, 0.25, 0.5, 0.75))

    moved = np.zeros(3)
    first = best = rows(moved)
    step = np.array([0.5 * height / wide, 2 * height / wide ** 2, 0.5 * height / (wide * tall)])
    middle = (0.0, float(x.mean()), float(y.mean()))  # a change of slope across or down the page turns about its middle
    for _ in range(ROWS_ROUNDS):
        before = best
        for k in range(3):
            for way in (1, -1):
                tried = moved.copy()
                tried[k] += way * step[k]
                tried[0] -= way * step[k] * middle[k]
                score = rows(tried)
                if score > 1.01 * best:
                    moved, best = tried, score
        if best == before:
            step = step / 2
    return (*(np.array([a, b, c]) + moved).tolist(), *curl) if best > ROWS_BETTER * first else tilt


LEANS = 25  # sideways moves tried, per pixel down the page ...
LEAN_MOST = 0.15  # ... up to this much either way
LEAN_ACROSS = 0.5  # of the jumps from side to side may be left when the columns are taken as leaning
LEAN_BETTER = 1.1  # times as well stacked as without one: else the columns stand


def _lean(pieces) -> float:
    """How far the columns lean: the sideways move, per pixel down the page, that stacks the ends of the long pieces best."""
    import numpy as np

    long = [p for p in pieces if p.width > 4 * p.height]
    if len(long) < 2 * COLUMN_ROWS:
        return 0.0
    height = median(p.height for p in long)
    ends = np.array([[(p.centre[0] + side * math.cos(p.angle) * p.width / 2, p.centre[1] + side * math.sin(p.angle) * p.width / 2) for p in long]
                     for side in (-1, 1)])

    def stacked(lean):
        total = 0
        for x, y in ((side[:, 0], side[:, 1]) for side in ends):
            place = (x + lean * y) / height
            for start in (0.0, 0.5):  # bins a line high, at two offsets
                total += int((np.unique(np.floor(place + start), return_counts=True)[1] ** 2).sum())
        return total

    leans = np.linspace(-LEAN_MOST, LEAN_MOST, LEANS).tolist()
    best = max(leans, key=lambda lean: (stacked(lean), -abs(lean)))
    return best if stacked(best) > LEAN_BETTER * stacked(0.0) else 0.0


LEAN_STEPS = (0.05, 0.025, 0.0125, 0.006)  # a camera at an angle: the columns lean otherwise at the page's two sides; both are searched together
LEAN_SIDES = 0.5  # ... up to this much either way


def _leans(boxes, height) -> tuple[float, float, float, float] | None:
    """How far the columns lean at the left and at the right of levelled boxes, in pixels sideways per pixel down, with the two
    sides: what stacks the ends of the long pieces best. None where nothing is gained by it."""
    import numpy as np

    long = np.array([b[:4] for b in boxes if b[2] - b[0] > 4 * height], float)
    if len(long) < 2 * COLUMN_ROWS:
        return None
    left, right = float(long[:, 0].min()), float(long[:, 2].max())
    y = (long[:, 1] + long[:, 3]) / 2
    y = y - y.mean()

    def stacked(a, b):
        total = 0
        for side in (0, 2):
            x = long[:, side]
            place = (x + (a + (b - a) * (x - left) / (right - left)) * y) / height
            total += sum(int((np.unique(np.floor(place + start), return_counts=True)[1] ** 2).sum()) for start in (0.0, 0.5))
        return total

    first = stacked(0.0, 0.0)
    best, at = first, (0.0, 0.0)
    grid = np.arange(-LEAN_SIDES, LEAN_SIDES + 1e-9, LEAN_STEPS[0]).tolist()
    tried = ((a, b) for a in grid for b in grid)
    for step in (*LEAN_STEPS[1:], None):
        for a, b in tried:
            score = stacked(a, b)
            if score > best or score == best and abs(a) + abs(b) < abs(at[0]) + abs(at[1]):
                best, at = score, (a, b)
        if step is not None:
            tried = [(at[0] + i * step, at[1] + j * step) for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2)]
    return (*at, left, right) if best > LEAN_BETTER * first else None


def _stood(boxes, leans):
    """The boxes with the columns upright, as ``_leans`` found them to lean."""
    a, b, left, right = leans
    middle = sum(box[1] + box[3] for box in boxes) / (2 * len(boxes))

    def moved(x, y):
        return x + (a + (b - a) * (x - left) / (right - left)) * (y - middle)

    return [[moved(box[0], (box[1] + box[3]) / 2), box[1], moved(box[2], (box[1] + box[3]) / 2), box[3], *box[4:]] for box in boxes]


def _leaning_again(boxes, leans):
    """``x(stood, y)``: the place on the page of a place among the boxes ``_stood`` made upright."""
    a, b, left, right = leans
    middle = sum(box[1] + box[3] for box in boxes) / (2 * len(boxes))
    return lambda x, y: (x - (a - (b - a) * left / (right - left)) * (y - middle)) / (1 + (b - a) / (right - left) * (y - middle))


def _rows(boxes):
    """Boxes ``(x0, y0, x1, y1, item)`` in rows, top to bottom, each right to left."""
    rows = []
    for box in sorted(boxes, key=lambda b: b[1] + b[3]):
        middle, height = (box[1] + box[3]) / 2, box[3] - box[1]
        if rows and abs(middle - rows[-1][0]) <= 0.5 * min(height, rows[-1][1]):
            rows[-1][2].append(box)
        else:
            rows.append((middle, height, [box]))
    return [sorted(row, key=lambda b: -b[2]) for _, _, row in rows]


def read(engine, image, pieces, dpi: int, prepare=None, cut=cut, around=None, progress=None):
    """The pieces' texts as Tesseract lines in the page's own pixels, read in batches, and the index of each one's piece.
    A piece with no text is left out. ``engine`` has Tesseract's ``recognize_batch``; another reader can stand in for it.
    ``prepare(image, piece)`` makes a cut ready for it. ``progress`` is called after each batch with the number of
    pieces done, and the batches are smaller then: Tesseract reads every image of a list by itself, so the texts are the same."""
    from heocr.ocr.tesseract import OcrLine, OcrUnavailable, OcrWord

    gray = image.convert("L")
    paper = int(median(gray.resize((32, 32)).tobytes()))
    every = pieces if around is None else around  # all of the page's pieces, when only some are read
    places = {id(piece): i for i, piece in enumerate(every)}
    cuts = [cut(gray, piece, _near(every, places[id(piece)]), paper) for piece in pieces]
    if prepare is not None:  # an image of the same size
        cuts = [(prepare(image, piece), back) for (image, back), piece in zip(cuts, pieces)]
    results = {}
    size = BATCH if progress is None else TOLD_BATCH
    for start in range(0, len(cuts), size):
        results.update(enumerate(engine.recognize_batch([c for c, _ in cuts[start:start + size]], dpi, psm=7), start))
        if progress is not None:  # one with no word is done when it was read again, below
            progress(sum(any(line.words for line in result.lines) for result in results.values()))
    # Faint or thin type falls apart into specks, and Tesseract's own look for a line in a cut finds none. Told the cut is one
    # line, it reads it, at a higher resolution, where it does not take the specks of small type for dirt. A cut of the grain of
    # a desk or a picture gives a word or two so: such a reading is left.
    empty = [i for i, result in results.items() if not any(line.words for line in result.lines)]
    try:
        for start in range(0, len(empty), size):
            chosen = empty[start:start + size]
            for i, result in zip(chosen, engine.recognize_batch([cuts[i][0] for i in chosen], RAW_DPI * dpi, psm=13)):
                if sum(len(line.words) for line in result.lines) >= RAW_WORDS:
                    results[i] = result
            if progress is not None:
                progress(len(cuts) - len(empty) + start + len(chosen))
    except OcrUnavailable:
        pass  # the first readings stand
    lines = []
    for i, result in sorted(results.items()):
        words = [word for line in result.lines for word in line.words]
        if not words:
            continue
        back = cuts[i][1]
        on_page = []
        for word in words:
            x0, y0, x1, y1 = word.bbox
            xs, ys = zip(*(back(x, y) for x in (x0, x1) for y in (y0, y1)))
            on_page.append(OcrWord(word.text, [min(xs), min(ys), max(xs), max(ys)], word.confidence, marks_shown=word.marks_shown))
        lines.append((OcrLine(" ".join(w.text for w in words), pieces[i].bbox(), [w.confidence for w in words],
                              (str(i), "0"), on_page,
                              word_order_restored=any(line.word_order_restored for line in result.lines),
                              marks_turned=sum((line.marks_turned for line in result.lines), Counter()),
                              marks_unsure=sum(line.marks_unsure for line in result.lines)), i))
    return lines


def unread_share(pieces, read) -> float:
    """How much of the text found, by its length along the lines, gave no words or only doubtful ones (averaging under
    ``DOUBTFUL``). By length, a code or a logo weighs little, and the grain of a desk, which stands on end, next to nothing."""
    sure = {i for line, i in read if line.confidences and sum(line.confidences) / len(line.confidences) >= DOUBTFUL}
    total = sum(piece.width for piece in pieces)
    return round(sum(piece.width for i, piece in enumerate(pieces) if i not in sure) / total, 4) if total else 0.0


PARALLEL_TEXT = True  # independent check in the final, non-table grouping only


def _parallel(block, height, following):
    """Two texts set in different sizes, with a narrow, unbroken gutter. A few rows happen to line up,
    but the other lines follow a different pitch. Keep the rest of the block in its original rows."""
    gaps = [(i, (a[0] + b[2]) / 2) for i, row in enumerate(block) for a, b in zip(row, row[1:])
            if 0 < a[0] - b[2] <= 1.25 * height and min(a[3] - a[1], b[3] - b[1]) >= height / 2]
    if len(gaps) < COLUMN_ROWS:
        return [block]
    x = _most_near(sorted(m for _, m in gaps), height / 4)
    hits = [i for i, m in gaps if abs(m - x) <= height / 4]
    if len(set(hits)) < COLUMN_ROWS:
        return [block]
    start, end = min(hits), max(hits) + 1

    def clear(row):
        return all(b[0] >= x or b[2] <= x for b in row)

    if not all(clear(row) for row in block[start:end]):
        return [block]
    while end < len(block) and clear(block[end]):
        end += 1
    band = block[start:end]
    right = [[b for b in row if b[0] >= x] for row in band]
    left = [[b for b in row if b[2] <= x] for row in band]
    right, left = list(filter(None, right)), list(filter(None, left))

    def measure(rows):
        # Disregard specks only for the measurement. Keep every piece in the returned rows.
        lines = [[b for b in row if b[3] - b[1] >= 0.6 * height] for row in rows]
        lines = [row for row in lines if row]
        if len(lines) < COLUMN_ROWS:
            return None
        heights = [max(b[3] - b[1] for b in row) for row in lines]
        size = median(heights)
        centres = [median((b[1] + b[3]) / 2 for b in row) for row in lines]
        steps = [b - a for a, b in zip(centres, centres[1:])]
        widths = [max(b[2] for b in row) - min(b[0] for b in row) for row in lines]
        texts = [' '.join(b[4].text for b in row).strip() for row in lines]
        labels = sum(bool(re.match(r"(?:[•–-]|(?:[0-9]+|[א-ת])[.)]|[0-9]+\s)", t)) for t in texts)
        if (median(widths) < BESIDE_WIDE * size or min(steps) < 0.6 * size or max(steps) > 1.8 * size
                or sum(_whole(row, size * 2) for row in lines) < 0.8 * len(lines)
                or sum(sum(c.isalpha() for c in t) >= 8 for t in texts) < COLUMN_SINGLE * len(lines)
                or labels >= max(2, len(lines) / 3)):
            return None
        return len(lines), size, median(steps)

    a, b = measure(right), measure(left)
    if not a or not b:
        return [block]
    few, many = sorted((a, b))
    if many[0] < few[0] + 2 or few[1] < 1.15 * many[1] or few[2] < 1.2 * many[2]:
        return [block]

    def continues(upper, lower, size):
        # One of the pieces at the cut can reach into the first line below it.
        u = [b for row in upper for b in row]
        v = [b for row in lower for b in row]
        return (len(lower) >= COLUMN_ROWS
                and abs(min(b[0] for b in u) - min(b[0] for b in v)) < height
                and abs(max(b[2] for b in u) - max(b[2] for b in v)) < height
                and -size <= min(b[1] for b in v) - max(b[3] for b in u) <= CUT_GAP * size)

    # The regular column finder may already have separated the rest of these same two columns.
    if (end == len(block) and len(following) >= 2
            and continues(right, following[-1], a[1]) and continues(left, following[-2], b[1])):
        right.extend(following.pop())
        left.extend(following.pop())
    return [part for part in (block[:start], right, left, block[end:]) if part]


def in_order(boxes, rtl: bool = True, lean: float = 0.0, *, prose: bool = False) -> list[list[list]]:
    """Levelled boxes ``[x0, y0, x1, y1, item]`` as blocks in reading order, each a list of rows of items. Columns of running
    text are read one after the other, the first one first; anything else row by row. On a page seen from the side or turned a
    little, the strip between two columns can lean and seem crossed: columns are looked for along ``lean`` too, and those taken
    that leave far fewer jumps from one to the other."""
    if not boxes:
        return []
    height = median(b[3] - b[1] for b in boxes)
    if not rtl:
        boxes, lean = [[-b[2], b[1], -b[0], b[3], b[4]] for b in boxes], -lean
    blocks = _one_under_another(_blocks(boxes, height, 0), height)
    if (across := _across(blocks)) >= 2:  # one jump is from a column to the next
        ways = [[[b[0] + lean * (b[1] + b[3]) / 2, b[1], b[2] + lean * (b[1] + b[3]) / 2, b[3], b[4]] for b in boxes]] if lean else []
        if (leans := _leans(boxes, height)) is not None:
            ways.append(_stood(boxes, leans))
        for way in ways:
            leaning = _one_under_another(_blocks(way, height, 0), height)
            fewer = _across(leaning)
            if any(len(block) >= COLUMN_ROWS and sum(len(row) == 1 for row in block) >= COLUMN_SINGLE * len(block) and not _filled([b for row in block for b in row], height, COLUMN_ROWS) for block in leaning[1:]):
                continue  # notes in a margin, taken for a column
            if fewer <= LEAN_ACROSS * across or fewer <= across and len(leaning) < len(blocks):
                blocks, across = leaning, fewer
    if prose and rtl and PARALLEL_TEXT:
        following = []
        for block in reversed(blocks):
            following.extend(reversed(_parallel(block, height, following)))
        blocks = reversed(following)
    return [[[b[4] for b in row] for row in block] for block in blocks]


def running_columns(boxes, rtl: bool = True, lean: float = 0.0) -> list:
    """The items of levelled boxes ``[x0, y0, x1, y1, item]`` that stand in columns of running text side by side: no table's
    cells, though their rows may be level. Most lines of such a column reach from its one side to the other."""
    if len(boxes) < 2 * FULL_ROWS:
        return []
    height, place = median(b[3] - b[1] for b in boxes), {id(b[4]): b for b in boxes}
    full = []
    for block in in_order(boxes, rtl, lean):
        rows = [[place[id(item)] for item in row] for row in block]
        widths = [max(b[2] for b in row) - min(b[0] for b in row) for row in rows]
        longest = sorted(widths)[-1 - len(widths) // 10]
        if (len(rows) >= FULL_ROWS and longest >= COLUMN_WIDTH * height and sum(w >= 0.85 * longest for w in widths) >= FULL_LINES * len(rows)
                and sum(_whole(sorted(row, key=lambda b: -b[2]), height) for row in rows) >= COLUMN_SINGLE * len(rows)):
            full.append((min(b[0] for row in rows for b in row), min(b[1] for row in rows for b in row),
                         max(b[2] for row in rows for b in row), max(b[3] for row in rows for b in row), block))
    return [item for i, a in enumerate(full) if any(k != i and min(a[3], b[3]) > max(a[1], b[1]) and min(a[2], b[2]) - max(a[0], b[0]) < 0.2 * (a[2] - a[0])
                                                    for k, b in enumerate(full)) for row in a[4] for item in row]


def _one_under_another(blocks, height):
    """Columns that were cut across, put together again. On a folded or curled sheet the strip between two columns bends, so
    that a line of one seems to cross it, and the page falls into pieces one below the other, each with the two columns. Where
    nothing stands between two such pieces, the first column goes on in the lower one."""
    def bounds(block):
        boxes = [b for row in block for b in row]
        return [f(b[i] for b in boxes) for i, f in enumerate((min, min, max, max))]

    def column(block):
        return len(block) >= COLUMN_ROWS and sum(len(row) == 1 for row in block) >= COLUMN_SINGLE * len(block)

    def goes_on(upper, lower):
        a, b = bounds(upper), bounds(lower)
        return (min(a[2], b[2]) - max(a[0], b[0]) >= CUT_SAME * min(a[2] - a[0], b[2] - b[0])
                and -height <= b[1] - a[3] <= CUT_GAP * height)

    def side_by_side(right, left):
        a, b = bounds(right), bounds(left)
        return a[0] + a[2] > b[0] + b[2] and min(a[2], b[2]) - max(a[0], b[0]) <= CUT_OVER * min(a[2] - a[0], b[2] - b[0]) and a[1] < b[3] and b[1] < a[3]

    def same_columns(upper, lower):
        pairs = list(zip(upper, lower))
        return (all(map(column, (*upper, *lower))) and all(side_by_side(a, b) for half in (upper, lower) for a, b in zip(half, half[1:]))
                and all(goes_on(a, b) for a, b in pairs)
                and not any(goes_on(a, b) for k, a in enumerate(upper) for m, b in enumerate(lower) if k != m))

    blocks, i = list(blocks), 0
    while i + 3 < len(blocks):
        for count in (3, 2):
            upper, lower = blocks[i:i + count], blocks[i + count:i + 2 * count]
            if len(lower) == count and same_columns(upper, lower):
                blocks[i:i + 2 * count] = [a + b for a, b in zip(upper, lower)]
                break
        else:
            i += 1
    return blocks


def _across(blocks) -> int:
    """How often the reading jumps sideways, from a piece to one that is not above or below it: between a table's cells, between
    columns that were not told apart, and once from each column to the next."""
    pieces = [piece for block in blocks for row in block for piece in row]
    return sum(a[0] >= b[2] or b[0] >= a[2] for a, b in zip(pieces, pieces[1:]))


def _filled(side, height, least: int = CLOSE_ROWS) -> bool:
    """Whether lines fill a side from its top to its bottom, as they do in a column; notes in a margin stand here and there."""
    rows = _rows(side)
    return len(rows) >= least and len(rows) * height >= FILLED * (max(b[3] for b in side) - min(b[1] for b in side))


def _whole(row, height) -> bool:
    """Whether a row is one line of text: one piece, or several with no more than a word's space between them, as the detector
    leaves the words of a line set wide. The cells of a table stand further apart."""
    return all(a[0] - b[2] <= WORD_SPACE * height for a, b in zip(row, row[1:]))


def _running(side, height, depth: int = 0) -> bool:
    """Whether a side of the page is running text: a column of it, or several side by side, as on the two pages of an open
    book. A column has rows of one piece each, long ones, that fill it. Rows of several pieces, or of short ones, are a
    table's, however well they keep to a column."""
    rows = _rows(side)
    widths = [max(b[2] for b in row) - min(b[0] for b in row) for row in rows]
    longest = sorted(widths)[-1 - len(widths) // 10] if widths else 0.0  # not a stray piece's reach
    if (len(rows) >= COLUMN_ROWS and median(widths) >= COLUMN_WIDTH * height
            and sum(len(row) == 1 or len(rows) >= FULL_ROWS and _whole(row, height) for row in rows) >= COLUMN_SINGLE * len(rows)
            and (median(widths) >= COLUMN_FILL * longest
                 or longest >= COLUMN_FULL_WIDTH * height and sum(w >= 0.85 * longest for w in widths) >= max(COLUMN_ROWS, COLUMN_FULL * len(rows)))):
        return True
    if depth >= 2 or len(rows) < COLUMNS_ROWS:
        return False
    for x in _gutters(side, height):
        right, left = [b for b in side if b[0] >= x], [b for b in side if b[2] <= x]
        if min(len(right), len(left)) >= COLUMN_ROWS and _running(right, height, depth + 1) and _running(left, height, depth + 1):
            return True
    for x in _close_gutters(side, height):
        right, left = [b for b in side if b[0] + b[2] >= 2 * x], [b for b in side if b[0] + b[2] < 2 * x]
        if min(len(right), len(left)) >= CLOSE_ROWS and _straight(right, left, height, x) and _running(right, height, depth + 1) and _running(left, height, depth + 1):
            return True
    return False


def _most_near(ends, reach):
    """The first of the sorted ``ends`` with the most others within ``reach`` of it."""
    best, most, first, after = ends[0], 0, 0, 0
    for x in ends:
        while abs(x - ends[first]) > reach:
            first += 1
        while after < len(ends) and (ends[after] <= x or abs(x - ends[after]) <= reach):
            after += 1
        if after - first > most:
            best, most = x, after - first
    return best


def _close_gutters(side, height) -> list[float]:
    """Where many lines end in a straight edge that hardly a line goes over: columns that stand closer than ``_gutters`` sees."""
    ends, found = sorted(b[2] for b in side), []
    while len(ends) >= CLOSE_ROWS and len(found) < 4:
        at = _most_near(ends, CLOSE_EDGE * height)
        near = [x for x in ends if abs(x - at) <= CLOSE_EDGE * height]
        if len(near) < CLOSE_ROWS:
            break
        x = median(near)
        if sum(min(x - b[0], b[2] - x) > max(CLOSE_OVER * height, CLOSE_OUT * (b[2] - b[0])) for b in side) <= COLUMN_CROSSED * len(side):
            found.append(x)
        ends = [end for end in ends if abs(end - at) > 2 * height]
    return found


def _beside(right, left, height) -> bool:
    """Whether two sides are columns set on their own, however narrow: the side column of a CV, its lines at heights of their
    own. The rows of a table stand level on both sides, perhaps all of them moved by the same amount on a curled sheet."""
    sides = [_rows(side) for side in (right, left)]
    if min(map(len, sides)) < BESIDE_ROWS or any(sum(len(row) == 1 for row in rows) < COLUMN_SINGLE * len(rows) for rows in sides):
        return False
    if max(median(row[0][2] - row[0][0] for row in rows) for rows in sides) < BESIDE_WIDE * height:
        return False
    few, many = sorted(([(row[0][1] + row[0][3]) / 2 for row in rows] for rows in sides), key=len)
    shifts = {0.0} | {b - a for a in few for b in many if abs(b - a) <= height}
    return max(sum(any(abs(a + shift - b) <= BESIDE_NEAR * height for b in many) for a in few) for shift in shifts) < BESIDE_MATCH * len(few)


def _straight(right, left, height, x=None) -> bool:
    """Whether two sides that nearly touch are columns all the same: the lines of both begin and end in straight edges where they
    meet. The words of one line that the detector took apart stand at other places from line to line. ``x``, where the page is cut,
    has to be there too: further to one side it would pass beside a heading that stands over both columns."""
    edges = [min(b[0] for b in row) for row in _rows(right)], [max(b[2] for b in row) for row in _rows(left)]
    if not (edges[0] and edges[1]):
        return False
    if x is not None and abs(x - (median(edges[0]) + median(edges[1])) / 2) > CLOSE_EDGE * height:
        return False
    return all(sum(abs(x - median(side)) <= CLOSE_EDGE * height for x in side) >= CLOSE_STRAIGHT * len(side) for side in edges)


def _over_gap(right, left, height) -> bool:
    """Whether a short line taken for one column's goes on over the space between the two, further than that column's lines
    end there: a heading over both, centred, that the detector drew a little off the middle."""
    for side, sign in ((right, -1), (left, 1)):
        long = [b for b in side if b[2] - b[0] >= COLUMN_WIDTH * height]
        if long:
            edge = sign * max(sign * b[1 + sign] for b in long)
            if any(b[2] - b[0] < COLUMN_WIDTH * height and sign * (b[1 + sign] - edge) > CLOSE_EDGE * height for b in side):
                return True
    return False


def _gutters(side, height) -> list[float]:
    """The middles of the side's empty strips, a line high or wider, that hardly a piece crosses; the widest first."""
    few = COLUMN_CROSSED * len(side)
    edges = sorted([(b[0], 1) for b in side] + [(b[2], -1) for b in side])
    found, over, start = [], 0, None
    for x, step in edges:
        if start is not None and x - start >= height:
            found.append((x - start, (x + start) / 2))
        over += step
        start = x if over <= few else None
    return [x for _, x in sorted(found, reverse=True)[:4]]


def _sweep(boxes, down, places, reach, slack):
    """Each of the sorted ``places`` to cut at, with the numbers of the boxes that come nearer to it than ``reach``, and
    with a 1 for each box, in the order ``down`` the page, whose middle is left of it. A page has two places for each box: going
    from one to the next, only the boxes that change are looked at."""
    starts, ends = sorted(range(len(boxes)), key=lambda i: boxes[i][0]), sorted(range(len(boxes)), key=lambda i: boxes[i][2])
    halves = sorted((boxes[i][0] + boxes[i][2], k) for k, i in enumerate(down))
    begun = ended = passed = 0
    touching, over, on_left = set(), set(), bytearray(len(boxes))
    for x in places:
        while ended < len(ends) and boxes[ends[ended]][2] <= x - reach + slack:
            over.add(ends[ended])
            touching.discard(ends[ended])
            ended += 1
        while begun < len(starts) and boxes[starts[begun]][0] < x + reach - slack:
            if starts[begun] not in over:
                touching.add(starts[begun])
            begun += 1
        while passed < len(halves) and halves[passed][0] < 2 * x:
            on_left[halves[passed][1]] = 1
            passed += 1
        yield x, touching, on_left


def _blocks(boxes, height, depth):
    if not boxes:
        return []
    best = None
    known = {}  # many places to cut at have the same boxes on a side

    def middle(b):
        return (b[1] + b[3]) / 2

    def running(side):
        key = tuple(map(id, side))
        if key not in known:
            known[key] = _running(side, height)
        return known[key]

    if len(boxes) >= 2 * COLUMN_ROWS and depth < 12:
        down = sorted(range(len(boxes)), key=lambda i: middle(boxes[i]))
        middles = [middle(boxes[i]) for i in down]
        usual = 1.2 * sorted(b[2] - b[0] for b in boxes)[3 * len(boxes) // 4]  # a line longer than this is a heading over columns, or two lines joined
        # Columns a line's height apart; else those that stand closer, as in a periodical with a thin rule between them.
        # Short last lines leave wide spaces between those too: a few rows of wide columns don't stand against many close ones.
        for half, least in ((height / 2, COLUMN_ROWS), (-CLOSE_OVER * height, CLOSE_ROWS)):
            found, best = best, None
            places = sorted({b[2] + half for b in boxes} | {b[0] - half for b in boxes})
            for x, touching, on_left in _sweep(boxes, down, places, *((half, 1e-6) if half > 0 else (0.0, 0.0))):
                out = OUT if half > 0 and len(touching) <= TOUCHING * len(boxes) else 0.0 if half > 0 else CLOSE_OUT
                crossing = sorted(middle(b) for b in (boxes[i] for i in touching)
                                  if min(x - b[0], b[2] - x) > max(-half, out * (b[2] - b[0])) or half > 0 and (not out or b[2] - b[0] > usual))
                for low, high in zip([-math.inf, *crossing], [*crossing, math.inf]):
                    first, end = bisect_right(middles, low), bisect_left(middles, high)
                    count = end - first
                    if count < 2 * least or best is not None and (count // 2, count) <= best[0]:
                        continue  # too few lines, however they are shared out
                    lefts = on_left.count(1, first, end)
                    size = min(count - lefts, lefts), count
                    if size[0] < least or best is not None and size <= best[0]:
                        continue
                    right, left = [], []
                    for k in sorted(range(first, end), key=down.__getitem__):
                        (left if on_left[k] else right).append(boxes[down[k]])
                    if out and half > 0 and len(crossing) < len(touching) and not (_filled(right, height) and _filled(left, height)):
                        continue
                    if (running(right) and running(left)
                            and not _over_gap(right, left, height)
                            and (half > 0 or size[0] >= (found[0][0] * (1 if abs(x - found[5]) <= SAME_GAP * height else CLOSE_MORE) if found else 0)
                                 and _straight(right, left, height, x))):
                        best = size, low, high, right, left, x
            best = best or found
        for x in _gutters(boxes, height) if best is None else ():
            crossing = sorted(middle(b) for b in boxes if b[0] < x < b[2])
            cuts = [-math.inf, *crossing, math.inf]
            for low, high in zip(cuts, cuts[1:]):
                between = [b for b in boxes if low < middle(b) < high]
                right, left = [b for b in between if b[0] >= x], [b for b in between if b[2] <= x]
                size = min(len(right), len(left)), len(between)
                if (best is None or size > best[0]) and _beside(right, left, height):
                    best = size, low, high, right, left, x
    if best is None:
        return [_rows(boxes)]
    _, low, high, right, left, _ = best
    parts = [b for b in boxes if middle(b) <= low], right, left, [b for b in boxes if middle(b) >= high]
    return [block for part in parts for block in _blocks(part, height, depth + 1)]
