"""Whether an image of one line can hold handwriting at all.

A line reader always looks for letters, so it can write some for an empty box, a ruled line, a bar code or specks. Before
a handwriting reading replaces what the print readers found (or did not find), the image itself is asked (``judge``):

- ``NO``: nothing in it can be handwriting. It is a mere strip (``MIN_HEIGHT``), or no ink the size of a letter is left once
  straight rules and the sides of boxes are taken out. Even then a reading stays when the line router is ``CERTAIN`` of
  handwriting, or finds it likely and the reader is sure (``READ_WELL``). Or both doubt it: the router is not ``SURE`` of
  handwriting, and the reader is not sure of its text (``READ_SURELY``), as with a blurred printed line. Or the router is
  sure, but only just (under ``QUITE_SURE``), and the reader can hardly read it (under ``READ_POORLY``). A row of number
  boxes beside the writing is left out of both looks (``without_boxes``). Where print OCR
  read the line fairly well and the router finds print likelier, the reader must be surer still (``READ_OVER_PRINT``). The
  router alone never refuses: it can take a hand it doesn't know for print.
- ``YES``: the ink fills at least ``MIN_LETTERS`` letter places, or one when the router is ``SURE`` (a short word can run
  together), and the router finds handwriting at least as likely as not (``LIKELY``).
- ``MAYBE``: everything between. Losing real writing is worse than keeping made-up letters, so such a reading is kept, and
  marked as uncertain.

What counts as ink follows the contrast of the image, so that pencil, a thin pen and a pale photo count too.
The limits were set on pictures drawn for the purpose and on training lines only (12-29).
"""

from __future__ import annotations

from heocr.ocr import line_router

NO, MAYBE, YES = "no", "maybe", "yes"
LIKELY = 0.5  # the router's handwriting score: handwriting is at least as likely as not
SURE = 0.9  # ... sure enough that one letter place will do
QUITE_SURE = 0.95  # ... sure enough that a poor reading is a hard hand, not stained print or a grey drawing
CERTAIN = 0.98  # ... so sure that writing too faint to measure may be there
READ_WELL = 0.8  # the handwriting reader's confidence: letters made up for rules and boxes seldom reach it
READ_POORLY = 0.75  # ... under this it can hardly read the line
READ_SURELY = 0.9  # ... and letters made up for damaged print, where the router is not sure either, seldom reach this
READ_OVER_PRINT = 0.97  # ... and those it makes up for clean print, against the router, haven't reached this
MIN_LETTERS = 2  # letter places the ink must fill
MIN_HEIGHT = 12  # pixels: a lower strip is a rule cut out as a line, not a line of writing
_SAMPLE = (1200, 160)  # the image is looked at in at most this size
_INK = 0.75  # a pixel under this share of the paper's brightness around it is ink
_PALE = 0.5  # in a pale image: one darker than the middle between its paper and its darkest ink ...
_PALE_STEP, _PALE_NOISE = 0.06, 1.8  # ... if that is this much darker than the paper, and this many times its noise
_EDGE = 3  # in a pale image the soft edge of a rule, this many pixels wide in all, goes with it
_RULE = 0.9  # a level run of ink this many times the height long is a rule, not a stroke
_ROW_RULE = 0.4  # ... and in an image of several rows, one over this share of the width
_SIDE = 0.75  # an upright run over this share of the height is the side of a box or a bar
_BOXES = 3  # this many equal boxes side by side are number boxes
_BOX_TALL, _BOX_SHAPE = 0.2, (0.4, 2.5)  # a box: at least this share of the height tall, and its width over its height
_BOX_SIDE, _BOX_EVEN = 0.7, 0.2  # the share of each side that is drawn, and how much neighbours may differ
_TALL, _WIDE = 0.12, 0.06  # smaller pieces of ink, as shares of the height, are specks and dots


def _brightest(grey, size: int):
    """The brightest pixel in the ``size`` x ``size`` square around each (what Pillow's MaxFilter gives, many times faster
    for a large square)."""
    import numpy as np

    reach = size // 2
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (reach, reach)
        wide = np.moveaxis(np.pad(grey, pad, mode="edge"), axis, 0)
        have = 1
        while have < size:
            step = min(have, size - have)
            wide = np.maximum(wide[:-step], wide[step:])
            have += step
        grey = np.moveaxis(wide, 0, axis)
    return grey


def _without_runs(ink, longest: int):
    """``ink`` without its level runs of ``longest`` pixels or more."""
    import numpy as np

    left = ink.copy()
    padded = np.pad(ink, ((0, 0), (1, 1)))
    rows, edges = np.nonzero(padded[:, 1:] != padded[:, :-1])
    for row, start, end in zip(rows[::2].tolist(), edges[::2].tolist(), edges[1::2].tolist()):
        if end - start >= longest:
            left[row, start:end] = False
    return left


def without_rules(image):
    """``image`` in grey with its ruled lines painted over as paper, or None when it has none. The rules of a ledger or a
    notebook are darker and longer than its writing, and look like lines of text of their own."""
    import numpy as np
    from PIL import Image, ImageFilter

    grey = np.asarray(image.convert("L")).copy()
    paper = np.percentile(grey, 90)
    ink = grey < _INK * paper
    rules = ink & ~_without_runs(ink, max(20, int(_ROW_RULE * image.width)))
    if not rules.any():
        return None
    # the paler edge of a rule goes with it
    wide = np.asarray(Image.fromarray((rules * 255).astype("uint8")).filter(ImageFilter.MaxFilter(5))) > 0
    grey[wide] = int(paper)
    return Image.fromarray(grey)


def without_boxes(image):
    """``image`` in grey with its rows of number boxes painted over as paper, or None when it has none."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    sample = image.convert("L")
    sample.thumbnail(_SAMPLE, Image.Resampling.BOX)
    grey = np.asarray(sample)
    around = max(5, (sample.height // 4) | 1)
    paper = Image.fromarray(_brightest(grey, around)).filter(ImageFilter.GaussianBlur(around))
    ink = grey < _INK * np.maximum(1, np.asarray(paper, float))
    rows = _box_rows(ink)
    if not rows:
        return None
    left = image.convert("L")
    pen, across, down = ImageDraw.Draw(left), image.width / sample.width, image.height / sample.height
    for top, bottom, first, last in rows:
        pad = max(2, (bottom - top) // 10)
        box = (int((first - pad) * across), int((top - pad) * down), int((last + pad) * across), int((bottom + pad) * down))
        pen.rectangle(box, fill=int(np.percentile(grey, 80)))
    return left


def _box_rows(ink) -> list[tuple[int, int, int, int]]:
    """(top, bottom, first, last) of each row of number boxes: ``_BOXES`` equal ones with four sides, or evenly spaced
    uprights between them, as in a comb that is open at the top."""
    import numpy as np
    from PIL import Image, ImageFilter

    from heocr.ocr.pointed_hint import _components

    height = ink.shape[0]
    closed = np.asarray(Image.fromarray((ink * 255).astype("uint8")).filter(ImageFilter.MaxFilter(3))) > 0
    cells = []
    for top, bottom, first, last, *_ in _components(~closed):
        tall, wide = bottom - top, last - first
        if not (_BOX_TALL * height <= tall < height - 2 and _BOX_SHAPE[0] <= wide / tall <= _BOX_SHAPE[1]):
            continue
        inner = ~closed[top:bottom, first:last]
        rim_y, rim_x = max(1, tall // 8), max(1, wide // 8)
        if min(inner[:rim_y].any(0).mean(), inner[-rim_y:].any(0).mean(),
               inner[:, :rim_x].any(1).mean(), inner[:, -rim_x:].any(1).mean()) >= _BOX_SIDE:
            cells.append((top, bottom, first, last))
    bars = _without_runs(ink, max(12, int(_BOX_TALL * height)))
    uprights = [(top, bottom, first, last) for top, bottom, first, last, *_ in _components(bars)
                if bottom - top >= _BOX_TALL * height and last - first <= max(3, (bottom - top) // 6)]
    return _even_rows(cells, _BOXES, touching=True) + _even_rows(uprights, _BOXES + 1, touching=False)


def _even_rows(parts, least: int, *, touching: bool) -> list[tuple[int, int, int, int]]:
    """The rows of at least ``least`` parts of one size at one height and at even steps."""
    rows, left = [], sorted(parts, key=lambda part: part[2])
    while left:
        row = [left.pop(0)]
        for part in list(left):
            last = row[-1]
            tall, step = last[1] - last[0], part[2] - last[2]
            usual = row[1][2] - row[0][2] if len(row) > 1 else None
            if (max(abs(part[0] - last[0]), abs(part[1] - last[1])) <= _BOX_EVEN * tall
                    and (usual is None and _BOX_SHAPE[0] * tall <= step <= 2 * _BOX_SHAPE[1] * tall
                         or usual is not None and abs(step - usual) <= max(2, _BOX_EVEN * usual))
                    and (not touching or abs((part[3] - part[2]) - (last[3] - last[2])) <= max(2, _BOX_EVEN * (last[3] - last[2])))):
                row.append(part)
                left.remove(part)
        if len(row) >= least:
            rows.append((min(p[0] for p in row), max(p[1] for p in row), row[0][2], max(p[3] for p in row)))
    return rows


def letter_places(image) -> int:
    """How many letters side by side the ink of ``image`` has room for, rules and box sides aside. Writing that runs
    together counts by its width."""
    import numpy as np
    from PIL import Image, ImageFilter

    from heocr.ocr.pointed_hint import _components

    if image.height < MIN_HEIGHT:
        return 0
    sample = image.convert("L")
    sample.thumbnail(_SAMPLE, Image.Resampling.BOX)
    height = sample.height
    grey = np.asarray(sample)
    soft = np.asarray(sample.filter(ImageFilter.GaussianBlur(0.7)), float)
    most = 0
    for share in (4, 12):  # the closer look at the paper finds writing on a grey field or in a shadow beside brighter paper
        around = max(5, (height // share) | 1)
        paper = Image.fromarray(_brightest(grey, around)).filter(ImageFilter.GaussianBlur(around))
        paper = np.maximum(1, np.asarray(paper, float))
        looks = [(grey < _INK * paper, 0)]
        limit = _pale_limit(grey / paper, soft / paper)
        if limit > _INK:
            looks.append((soft < limit * paper, _EDGE))
        for ink, edge in looks:
            ink = _writing(ink, max(20, int(_RULE * height)), edge)
            ink = _writing(ink.T, max(12, int(_SIDE * height)), edge).T
            if ink.any():
                sizes = [(box[1] - box[0], box[3] - box[2]) for box in _components(ink)]
                most = max(most, sum(max(1, width // tall) for tall, width in sizes
                                     if tall >= _TALL * height and width >= _WIDE * height))
    return most


def _pale_limit(sharp, soft) -> float:
    """The share of the paper's brightness under which a pixel is ink in this image, by its own contrast and noise."""
    import numpy as np

    middle, dark = float(np.median(soft)), float(np.percentile(soft, 1))
    noise = 1.48 * float(np.median(np.abs(sharp - np.median(sharp))))
    return min(middle - _PALE_STEP - _PALE_NOISE * noise, middle - _PALE * (middle - dark))


def _writing(ink, longest: int, edge: int):
    """``ink`` without its level runs of ``longest`` pixels or more, and without what lies within their soft ``edge``."""
    import numpy as np
    from PIL import Image, ImageFilter

    left = _without_runs(ink, longest)
    runs = ink & ~left
    if edge and runs.any():
        left &= np.asarray(Image.fromarray((runs * 255).astype("uint8")).filter(ImageFilter.MaxFilter(edge))) == 0
    return left


def judge(image, confidence: float | None = None, *, over_print: bool = False) -> str:
    """Whether ``image``, read by the handwriting reader with ``confidence``, can hold handwriting: ``NO``, ``MAYBE`` or
    ``YES``. ``over_print``: print OCR read the line fairly well. Without the router's file the ink decides."""
    places = letter_places(image)
    found = line_router.scores(image) if image.height >= MIN_HEIGHT else None
    if found is None:
        return YES if places >= MIN_LETTERS else MAYBE if places else NO
    likely = found[0]
    needed = READ_OVER_PRINT if over_print and likely < LIKELY else READ_SURELY
    if confidence is not None and (likely < SURE and confidence < needed or likely < QUITE_SURE and confidence < READ_POORLY):
        # before the second look: a margin makes some damaged print look like handwriting. A row of number boxes beside
        # the writing looks like print: without it the router can be sure
        alone = without_boxes(image)
        if alone is None or letter_places(alone) < MIN_LETTERS or line_router.scores(alone)[0] < SURE:
            return NO
        return YES
    if not places:
        return MAYBE if likely >= CERTAIN or likely >= LIKELY and (confidence or 0.0) >= READ_WELL else NO
    if likely < LIKELY:  # a word cut close can look like print to the router
        likely = max(likely, line_router.scores(_with_margin(image))[0])
    return YES if likely >= (LIKELY if places >= MIN_LETTERS else SURE) else MAYBE


def _with_margin(image):
    """``image`` in grey with paper around it: the router can take a word cut close for print."""
    import numpy as np
    from PIL import Image

    grey = image.convert("L")
    margin = grey.height // 4
    paper = int(np.percentile(np.asarray(grey), 80))
    wider = Image.new("L", (grey.width + 2 * margin, grey.height + 2 * margin), paper)
    wider.paste(grey, (margin, margin))
    return wider


def judge_rows(rows, confidences=()) -> list[str]:
    """``judge`` for each row of one picture, with the reader's confidence in each where it is given. A row with room for
    letters that the router doubts is ``YES`` too when most rows with such room are."""
    judged = [judge(row, sure) for row, sure in zip(rows, confidences or [None] * len(rows))]
    room = [found == YES or letter_places(row) >= MIN_LETTERS for found, row in zip(judged, rows)]
    most = 2 * judged.count(YES) > sum(room)
    return [YES if most and has else found for found, has in zip(judged, room)]


def can_be_handwriting(image) -> bool:
    """True when nothing in the image speaks against handwriting."""
    return judge(image) == YES


def rows_can_be_handwriting(rows) -> list[bool]:
    """``can_be_handwriting`` for each row of one picture, judged together (``judge_rows``)."""
    return [found == YES for found in judge_rows(rows)]
