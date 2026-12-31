"""Photos in uneven or weak light, out of focus, smeared, folded or taken from the side: how a piece of text is made ready for the
reader, and which readings are kept. A piece's light is evened out, its contrast stretched and its edges sharpened a little. A photo
that still reads badly is tried with softer preparations, and with none, on a few pieces; a doubtful piece is read a second time."""
from __future__ import annotations

PAPER, INK = 235, 20  # grey levels a piece's paper and ink are brought to
LIGHT = 0.3  # of a piece's height: the paper's light is measured in squares this large
DARKEST, PAPER_SHARE = 2, 85  # per cent of a piece's pixels: the levels taken as its ink and its paper
SHARPEN = 0.07, 1.5  # the blur taken away, in heights, and how many times over
SOFTEN, RESHARPEN = 0.03, (0.12, 2.0)  # the softer preparation: blurred first, then sharpened wider
PAGE_SURE = 85.0  # a photo whose pieces average less is tried with the other preparations ...
TRIED = 12  # ... on this many long pieces, and read again with one that is ...
BETTER = 2.0  # ... surer by this much
PIECE_SURE = 80.0  # a piece read less surely than this is read once more; the surer reading stays ...
KEEPS = 0.7  # ... when it has at least this share of the other's letters


def _blurred(image, radius):
    from PIL import ImageFilter

    return image.filter(ImageFilter.GaussianBlur(radius))


def _evened(image, height: float):
    """The piece's grey levels between its own ink and paper, with the paper's light taken out."""
    import numpy as np
    from PIL import Image, ImageFilter

    square = max(1.0, LIGHT * height)
    small = image.resize((max(1, round(image.width / square)), max(1, round(image.height / square))), Image.Resampling.BOX)
    paper = np.asarray(small.filter(ImageFilter.MaxFilter(3)).resize(image.size, Image.Resampling.BILINEAR), np.float32)
    level = np.asarray(image, np.float32) / np.maximum(paper, 8)
    ink, white = np.percentile(level, [DARKEST, PAPER_SHARE])
    return Image.fromarray(np.clip(INK + (PAPER - INK) * (level - ink) / max(float(white - ink), 0.03), 0, 255).astype(np.uint8))


def _sharpened(image, height: float, radius: float, times: float):
    import numpy as np
    from PIL import Image

    level = np.asarray(image, np.float32)
    soft = np.asarray(_blurred(image, radius * height), np.float32)
    return Image.fromarray(np.clip(level + times * (level - soft), 0, 255).astype(np.uint8))


def sharp(image, piece):
    return _sharpened(_evened(image, piece.height), piece.height, *SHARPEN)


def softer(image, piece):
    return _sharpened(_blurred(_evened(image, piece.height), SOFTEN * piece.height), piece.height, *RESHARPEN)


def plain(image, piece):
    return _evened(image, piece.height)


def _surely(line) -> float:
    return sum(line.confidences) / len(line.confidences) if line.confidences else 0.0


def _letters(line) -> int:
    return sum(ch.isalnum() for ch in line.text)


def read(engine, image, found, dpi: int, more=lambda: True, count=lambda total: None, *, slopes=None):
    """``pieces.read`` with every piece made straight and ready first, and the second readings a hard photo needs. The first
    readings stand when ``more()`` says there is no time for others, or when Tesseract fails at one. ``count(total)`` is asked
    before each reading of ``total`` pieces, and gives what to call with the number done so far, or None. ``slopes`` can supply
    the leans already measured for this image and these pieces in order."""
    from heocr.ocr import pieces
    from heocr.ocr.tesseract import OcrUnavailable

    if slopes is None:
        slopes = leans(image.convert("L"), found)
    lean = {id(piece): value for piece, value in zip(found, slopes)}
    straight = {}

    def cut(gray, piece, near=False, paper=255):
        if id(piece) not in straight:
            straight[id(piece)] = straightened(gray, piece, near, paper, lean=lean[id(piece)])
        return straight[id(piece)]

    def leaning(gray, piece, near=False, paper=255):  # the letters as they lean: slashes in a column of dates look like a lean
        return straightened(gray, piece, near, paper) if lean[id(piece)] else cut(gray, piece, near, paper)

    def again(chosen, prepare, cut=cut):
        told = {"progress": tell} if (tell := count(len(chosen))) is not None else {}
        lines = pieces.read(engine, image, [found[i] for i in chosen], dpi, prepare, pieces.cut if prepare is None else cut, around=found, **told)
        return {chosen[i]: line for line, i in lines}

    every = list(range(len(found)))
    lines = again(every, sharp)
    try:
        other, previous = softer, {}
        if lines and more() and sum(map(_surely, lines.values())) / len(lines) < PAGE_SURE:
            lines, other, previous = _page_again(found, lines, again)
        doubtful = [i for i in every if i not in lines or _surely(lines[i]) < PIECE_SURE]
        if doubtful and more():
            # With no lean the retry uses exactly the earlier cut. Keep successful readings
            # from that preparation, but try missing lines and genuinely different cuts again.
            reused = {i: previous[i] for i in doubtful if i in previous and not lean[id(found[i])]}
            retry = [i for i in doubtful if i not in reused]
            fresh = again(retry, other, leaning) if retry else {}
            for i in doubtful:
                line = reused.get(i) or fresh.get(i)
                if line is None:
                    continue
                first = lines.get(i)
                if first is None or _surely(line) > _surely(first) and _letters(line) >= KEEPS * _letters(first):
                    lines[i] = line
    except OcrUnavailable:
        pass
    return [(lines[i], i) for i in every if i in lines]


def _page_again(found, lines, again):
    """The page's lines from the preparation that suits it best, by a few long pieces, the one to read doubtful pieces from,
    and the readings already made with that preparation."""
    long = sorted(range(len(found)), key=lambda i: -found[i].width / max(found[i].height, 1) ** 0.5)[:TRIED]

    def sure(read):
        return sum(_surely(read[i]) if i in read else 0.0 for i in long) / len(long)

    tried = {way: again(long, way) for way in (softer, plain, None)}  # None: as it was photographed
    best = max(tried, key=lambda way: sure(tried[way]))
    if sure(tried[best]) <= sure(lines) + BETTER:
        return lines, softer, tried[softer]
    rest = [i for i in range(len(found)) if i not in long]
    return {**tried[best], **(again(rest, best) if rest else {})}, sharp, lines


ROWS = 24  # rows a piece's height is measured in
REACH_ROWS = 9  # how far, in rows, a place in the line may be moved up or down
WINDOW, STEP = 1.6, 0.5  # heights: the stretch of line measured at once, and how far apart
STIFF = 0.035  # the cost of one row's change from one stretch to the next
MARGIN = 0.45  # heights added above and below a cut the line is followed in
MOVED = 2  # rows: a line that moves less than this stays as it was cut


def wobble(image, piece):
    """How far the line in a level cut (``image``, with ``MARGIN`` of its height added above and below) still goes up and down:
    places along the cut and the offset there, in pixels of the cut, or None when it is straight. Each stretch of the line is
    moved to where its rows of ink fall on those of the whole line; neighbours may differ only a little."""
    import numpy as np
    from PIL import Image

    tall = round(ROWS * image.height / piece.height)
    step = max(1.0, STEP * piece.height)
    count = int(image.width / step)
    if count < 6:
        return None
    cells = 4  # columns of ink per step
    small = np.asarray(image.resize((count * cells, tall), Image.Resampling.BOX), np.float32)
    paper = np.percentile(small, 85, axis=0)
    wide = np.ones(4 * cells + 1) / (4 * cells + 1)
    paper = np.convolve(np.pad(paper, 2 * cells, mode="edge"), wide, "valid")
    ink = np.clip(1 - small / np.maximum(paper, 8) - 0.06, 0, 1)
    half = round(WINDOW / STEP * cells / 2)
    sums = np.concatenate([np.zeros((tall, 1)), np.cumsum(np.pad(ink, ((0, 0), (half, half))), axis=1)], axis=1)
    centres = np.arange(count) * cells + cells // 2
    profile = (sums[:, centres + 2 * half] - sums[:, centres]).T  # stretch, row
    profile = profile / max(float(np.median(profile.sum(1)[profile.sum(1) > 0])) if profile.any() else 1.0, 1e-6)
    middle = (np.arange(tall) - (tall - 1) / 2) / ROWS
    look = np.exp(-(np.maximum(0, np.abs(middle) - 0.35) / 0.18) ** 2)  # the line above and the one below count for nothing
    moves = np.arange(-REACH_ROWS, REACH_ROWS + 1)
    moved = np.stack([np.roll(profile, -m, axis=1) for m in moves], 1) * look  # stretch, move, row
    size = np.linalg.norm(moved, axis=2) + 0.05
    cost = STIFF * np.abs(moves[:, None] - moves[None, :]) + (np.abs(moves[:, None] - moves[None, :]) > 4) * 1e3
    path = np.full(count, REACH_ROWS)
    for _ in range(4):
        whole = moved[np.arange(count), path].mean(0)
        whole = np.convolve(whole, [0.25, 0.5, 0.25], "same")
        fit = (moved @ whole) / (size * max(float(np.linalg.norm(whole)), 1e-6))
        fit = fit * np.minimum(1, profile.sum(1))[:, None] - 0.003 * np.abs(moves)
        best, back = fit[0].copy(), []
        for i in range(1, count):
            total = best[None, :] - cost
            back.append(total.argmax(1))
            best = total.max(1) + fit[i]
        new = [int(best.argmax())]
        for b in reversed(back):
            new.append(int(b[new[-1]]))
        new = np.array(new[::-1])
        if (new == path).all():
            break
        path = new
    rows = moves[path].astype(float)
    if np.ptp(rows) < MOVED:
        return None
    rows = np.convolve(np.pad(rows, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    return (np.arange(count) + 0.5) * image.width / count, rows * image.height / tall


def straightened(gray, piece, near: bool = False, paper: int = 255, rounds: int = 2, lean: float = 0.0):
    """``pieces.cut`` with what its ink shows of the line's ups and downs taken out: folded and crumpled paper."""
    import numpy as np
    from PIL import Image

    from heocr.ocr import pieces

    width, height, back = pieces.frame(piece, near)
    if piece.width < 4 * piece.height or round(piece.height * (1 + 2 * MARGIN)) < 1 or width < 1:
        rounds = 0  # too small to follow (a line image only a few pixels high would give an empty cut)
    places, offsets = np.array([0.0, width]), np.zeros(2)

    def along(tall: int):
        """The cut ``tall`` pixels high about the line's middle as it is known now."""
        middle = (tall - height) / 2
        step = max(4, round(piece.height / 4))
        edges = [*range(0, width, step), width]
        moved = np.interp(edges, places, offsets).tolist()
        patches = []
        for x0, x1, m0, m1 in zip(edges, edges[1:], moved, moved[1:]):
            aside = lean * tall / 2
            corners = ((x0 + aside, m0 - middle), (x0 - aside, m0 - middle + tall), (x1 - aside, m1 - middle + tall), (x1 + aside, m1 - middle))
            patches.append(((x0, 0, x1, tall), [v for x, y in corners for v in back(x, y)]))
        return gray.transform((width, tall), Image.Transform.MESH, patches, Image.Resampling.BICUBIC, fillcolor=paper)

    tall = round(piece.height * (1 + 2 * MARGIN))
    for turn in range(rounds):
        found = wobble(along(tall), piece)
        if found is None:
            break
        at = np.union1d(places, found[0])
        offsets = np.interp(at, places, offsets) + np.interp(at, *found)
        places = at
    if not offsets.any() and not lean:
        return pieces.cut(gray, piece, near, paper)
    half = height / 2
    return along(height), lambda x, y: back(x + lean * (half - y), y + float(np.interp(x, places, offsets)))


LEANS = 33  # sideways moves tried, per pixel up the letters ...
LEAN_MOST = 0.64  # ... up to this much either way
LEAN_PIECES, LEAN_LONG = 40, 16  # the longest pieces are measured, over this many heights of each
LEAN_FROM = 0.06  # a smaller one is left


def leans(gray, found) -> list[float]:
    """How far the letters of each piece lean on the page (pixels to the right per pixel up), as a photo taken from the side makes
    them: each long piece is sheared until its strokes stand, and a plane over the page is laid through the answers."""
    import numpy as np
    from PIL import Image

    from heocr.ocr import pieces

    tall, tries = 32, np.linspace(-LEAN_MOST, LEAN_MOST, LEANS)
    places, answers, weights = [], [], []
    for piece in sorted((p for p in found if p.width > 4 * p.height), key=lambda p: -p.width / p.height)[:LEAN_PIECES]:
        image, _ = pieces.cut(gray, piece)
        part = min(image.width, round(LEAN_LONG * image.height))  # the middle of a long line is enough
        image = image.crop(((image.width - part) // 2, 0, (image.width - part) // 2 + part, image.height))
        wide = round(image.width * tall / image.height)
        ink = np.asarray(image.resize((wide, tall), Image.Resampling.BOX if image.height > tall else Image.Resampling.BICUBIC), np.float32)
        ink = np.clip(1 - ink / max(float(np.percentile(ink, 85)), 8) - 0.06, 0, 1)[3:-3]
        ink = (ink + np.roll(ink, 1, 1) + np.roll(ink, -1, 1)) / 3  # else the lean that moves whole pixels looks the sharpest
        rows, sums = np.arange(len(ink)) - (len(ink) - 1) / 2, []
        for lean in tries:  # the ink of the letters' columns, sharpest where the strokes stand
            at = np.arange(wide) - (lean * rows)[:, None]
            low = np.floor(at).astype(int)
            share = at - low
            row = np.arange(len(ink))[:, None]
            column = (ink[row, np.clip(low, 0, wide - 1)] * (1 - share) + ink[row, np.clip(low + 1, 0, wide - 1)] * share).sum(0)
            sums.append(float((np.diff(column) ** 2).sum()))
        sums = np.array(sums)
        top = int(sums.argmax())
        if 0 < top < LEANS - 1 and sums[top] > 1.15 * np.median(sums):
            places.append(piece.centre)
            answers.append(tries[top])
            weights.append(min(piece.width / piece.height, 30.0))
    if len(answers) < 5:
        return [0.0] * len(found)
    places, answers, weights = np.array(places), np.array(answers), np.array(weights)
    origin, spread = places.mean(0), max(1.0, float(np.abs(places - places.mean(0)).max()))
    design = np.c_[np.ones(len(places)), (places - origin) / spread]
    weight = weights.copy()
    for _ in range(10):
        root = np.sqrt(weight)
        plane = np.linalg.lstsq(np.r_[design * root[:, None], np.diag([0, 1.0, 1.0])], np.r_[answers * root, np.zeros(3)], rcond=None)[0]
        weight = weights / np.maximum(np.abs(design @ plane - answers), 0.03)
    centres = np.array([p.centre for p in found])
    out = np.clip(np.c_[np.ones(len(found)), (centres - origin) / spread] @ plane, -LEAN_MOST, LEAN_MOST)
    return [float(v) if abs(v) >= LEAN_FROM else 0.0 for v in out]
