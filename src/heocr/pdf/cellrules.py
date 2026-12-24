"""Printed lines left inside a scanned table cell: a dotted divider the grid does not have, the edge of a leaning rule.

OCR reads such a line as a letter or a sign. A cell with no other ink is empty. A line counts only when it is thin, straight
and runs from one side of the cell's image to another, and the cell is left as it is when any other ink stays."""

from __future__ import annotations

BAND_PT = 1.5  # the image is looked at in bands this wide; a dot or dash of a broken line falls in most of them
THICK_PT = 1.6  # at most, across the line
DRIFT_PT = 0.5  # sideways, from one band to the next ones: a line may lean
GAP_BANDS = 3  # a line goes on over this many bands
CROSSES = 0.9  # of the way across, at least
FILLED = 0.7  # of those bands hold ink
LONG_PT = 14.0  # a shorter line can be a "1" or a dash in a tight cell: it counts only against the image's edge
EDGE_PT = 1.5


def _spans(row) -> list[tuple[int, int]]:
    spans, start = [], None
    for x, value in enumerate([*row, 0]):
        if value and start is None:
            start = x
        elif not value and start is not None:
            spans.append((start, x))
            start = None
    return spans


def _upright_lines(ink, scale: float) -> list[tuple[int, int, int, int]]:
    """Boxes, band by band, of the lines that run from the top to the bottom of ``ink`` (255 where there is ink)."""
    width, height = ink.size
    count = max(1, height // max(2, round(BAND_PT * scale)))
    thick, drift = THICK_PT * scale + 1, max(1.5, DRIFT_PT * scale)
    lines: list[list[tuple[int, float, tuple[int, int, int, int]]]] = []
    for band in range(count):
        top, bottom = band * height // count, (band + 1) * height // count
        taken = set()
        for left, right in _spans(ink.crop((0, top, width, bottom)).getprojection()[0]):
            if right - left > thick:
                continue
            middle = (left + right) / 2
            near = [line for line in lines if id(line) not in taken and band - GAP_BANDS <= line[-1][0] < band
                    and abs(line[-1][1] - middle) <= drift * (band - line[-1][0])]
            line = min(near, key=lambda line: abs(line[-1][1] - middle), default=None)
            if line is None:
                lines.append(line := [])
            taken.add(id(line))
            line.append((band, middle, (left - 1, top, right + 1, bottom)))
    boxes, edge = [], EDGE_PT * scale
    for line in lines:
        across = line[-1][0] - line[0][0] + 1
        if len(line) < FILLED * across:
            continue
        beside = [m <= edge or m >= width - edge for _, m, _ in line]
        long = across / count * height >= LONG_PT * scale
        if across >= CROSSES * count:
            if not long and not all(beside):
                continue
        elif not (long and (line[0][0] == 0 or beside[0]) and (line[-1][0] == count - 1 or beside[-1])):
            continue  # nor does it lean out of the image at its side
        boxes += [box for _, _, box in line]
    return boxes


def only_lines(crop, scale: float, level: int, least: float) -> bool:
    """Whether a cell's image holds printed lines and, without them, fewer than ``least`` pixels darker than ``level``."""
    from PIL import Image

    ink = crop.convert("L").point(lambda value: 255 if value < level else 0)
    found = False
    for _ in range(2):  # the lines that stand, then those that lie
        boxes = _upright_lines(ink, scale)
        for box in boxes:
            ink.paste(0, box)
        found = found or bool(boxes)
        ink = ink.transpose(Image.Transpose.TRANSPOSE)
    return found and ink.histogram()[255] < least
