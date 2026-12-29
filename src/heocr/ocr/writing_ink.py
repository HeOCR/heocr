"""Whether an image of one line can hold handwriting at all.

A line reader always looks for letters, so it can write some for an empty box, a ruled line, a bar code or specks. Before
a handwriting reading replaces what the print readers found (or did not find), the image itself must speak for it:

- the line router finds handwriting at least as likely as not (``LIKELY``); and
- it is not a mere strip (``MIN_HEIGHT``), and once straight rules and the sides of boxes are taken out, the ink left
  fills at least ``MIN_LETTERS`` letter places.

The limits were set on pictures drawn for the purpose and on training lines only (12-29).
"""

from __future__ import annotations

from heocr.ocr import line_router

LIKELY = 0.5  # the router's handwriting score: at least as likely as not
MIN_LETTERS = 2  # letter places the ink must fill
MIN_HEIGHT = 12  # pixels: a lower strip is a rule cut out as a line, not a line of writing
_SAMPLE = (1200, 160)  # the image is looked at in at most this size
_INK = 0.75  # a pixel under this share of the paper's brightness around it is ink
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
    most = 0
    for share in (4, 12):  # the closer look at the paper finds writing on a grey field or in a shadow beside brighter paper
        around = max(5, (height // share) | 1)
        paper = Image.fromarray(_brightest(np.asarray(sample), around)).filter(ImageFilter.GaussianBlur(around))
        ink = np.asarray(sample, float) < _INK * np.maximum(1, np.asarray(paper, float))
        ink = _without_runs(ink, max(20, int(_RULE * height)))
        ink = _without_runs(ink.T, max(12, int(_SIDE * height))).T
        if ink.any():
            sizes = [(box[1] - box[0], box[3] - box[2]) for box in _components(ink)]
            most = max(most, sum(max(1, width // tall) for tall, width in sizes
                                 if tall >= _TALL * height and width >= _WIDE * height))
    return most


def can_be_handwriting(image) -> bool:
    """False when the image speaks against a handwriting reading. Without the router's file the ink alone decides."""
    found = line_router.scores(image)
    return (found is None or found[0] >= LIKELY) and letter_places(image) >= MIN_LETTERS


def rows_can_be_handwriting(rows) -> list[bool]:
    """``can_be_handwriting`` for each row of one picture. A row the router doubts still counts when it finds handwriting in
    most rows that have room for letters."""
    room = [letter_places(row) >= MIN_LETTERS for row in rows]
    found = [line_router.scores(row) if has else None for row, has in zip(rows, room)]
    sure = [score is None or score[0] >= LIKELY for score in found]
    most = 2 * sum(1 for has, yes in zip(room, sure) if has and yes) > sum(room)
    return [has and (yes or most) for has, yes in zip(room, sure)]
