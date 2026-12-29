"""Whether an image of one line can hold handwriting at all.

A line reader always looks for letters, so it can write some for an empty box, a ruled line, a bar code or specks. Before
a handwriting reading replaces what the print readers found (or did not find), the image itself is asked (``judge``):

- ``NO``: nothing in it can be handwriting. It is a mere strip (``MIN_HEIGHT``), or no ink the size of a letter is left once
  straight rules and the sides of boxes are taken out, or the line router finds next to no sign of handwriting
  (``HARDLY``), in the image as it is and with a margin around it: a word cut close can look like print to it. The router
  can be wrong about a hand it doesn't know, so none of this holds against a reader that is sure (``READ_WELL``).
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
HARDLY = 0.05  # the router's handwriting score: next to no sign of handwriting
LIKELY = 0.5  # ... at least as likely as not
SURE = 0.9  # ... sure enough that one letter place will do
CERTAIN = 0.98  # ... so sure that writing too faint to measure may be there
READ_WELL = 0.8  # the handwriting reader's confidence: letters made up for rules and boxes seldom reach it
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


def judge(image, confidence: float = 0.0) -> str:
    """Whether ``image``, read by the handwriting reader with ``confidence``, can hold handwriting: ``NO``, ``MAYBE`` or
    ``YES``. Without the router's file the ink decides."""
    places = letter_places(image)
    found = line_router.scores(image) if image.height >= MIN_HEIGHT else None
    if found is None:
        return YES if places >= MIN_LETTERS else MAYBE if places else NO
    likely = found[0]
    if not places:
        return MAYBE if likely >= CERTAIN or likely >= LIKELY and confidence >= READ_WELL else NO
    if likely < LIKELY:
        likely = max(likely, line_router.scores(_with_margin(image))[0])
    if likely < HARDLY and confidence < READ_WELL:
        return NO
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
    """``judge`` for each row of one picture, with the reader's confidence in each where it is given. A row with room for letters that the router doubts or refuses is ``YES`` too when
    most rows with such room are."""
    judged = [judge(row, sure) for row, sure in zip(rows, confidences or [0.0] * len(rows))]
    room = [found == YES or letter_places(row) >= MIN_LETTERS for found, row in zip(judged, rows)]
    most = 2 * judged.count(YES) > sum(room)
    return [YES if most and has else found for found, has in zip(judged, room)]


def can_be_handwriting(image) -> bool:
    """True when nothing in the image speaks against handwriting."""
    return judge(image) == YES


def rows_can_be_handwriting(rows) -> list[bool]:
    """``can_be_handwriting`` for each row of one picture, judged together (``judge_rows``)."""
    return [found == YES for found in judge_rows(rows)]
