"""Printed lines left inside a scanned table cell: a dotted divider the grid does not have, the edge of a leaning rule.

OCR reads such a line as a letter or a sign. A line counts only when it is thin, straight and runs from one side of the
cell's image to another, and the cell is left as it is when any other ink stays. Someone who strikes out a cell with a pen
draws such a line too, and a scan does not tell the two apart. So only a cell whose lines lie along its sides, as the edge of
a rule does, is blank; with a line further in, the cell has ink that somebody must look at."""

from __future__ import annotations

BAND_PT = 1.5  # the image is looked at in bands this wide; a dot or dash of a broken line falls in most of them
THICK_PT = 1.6  # at most, across the line
DRIFT_PT = 0.5  # sideways, from one band to the next ones: a line may lean
GAP_BANDS = 3  # a line goes on over this many bands
CROSSES = 0.9  # of the way across, at least
FILLED = 0.7  # of those bands hold ink
LONG_PT = 14.0  # a shorter line can be a "1" or a dash in a tight cell
EDGE_PT = 1.5
MARK_WIDTH_PT = 7.0  # minimum reach, including a dash
MARK_AREA_PT2 = 11.0 ** 2  # a broad scribble can fill most of its box
OPEN_AREA_PT2 = 80.0  # a tick, cross or circle leaves much of its box white


def _spans(row) -> list[tuple[int, int]]:
    spans, start = [], None
    for x, value in enumerate([*row, 0]):
        if value and start is None:
            start = x
        elif not value and start is not None:
            spans.append((start, x))
            start = None
    return spans


def _mark_shape(band, scale: float, across: float, uncertain: bool) -> bool:
    """Look for a long stroke or an open shape. A wide, heavy letter can have very little paper inside its box."""
    _, first, _, last = band.getbbox()
    broad = band.width >= across and band.width >= 0.6 * (last - first)
    if not broad and not uncertain:
        return False
    for top, bottom in _spans(band.getprojection()[1]):
        # Do not count the paper between separate lines or the margins left by a speck on another line.
        run = band.crop((0, top, band.width, bottom))
        left, _, right, _ = run.getbbox()
        width, height = right - left, bottom - top
        if width < scale:
            continue
        wide = broad and width >= across and width >= 0.6 * height
        upright = uncertain and height >= across
        if not (wide or upright):
            continue
        # A dash may be almost solid. A narrow upright stroke needs more length to rule out a printed stem.
        if (wide and width >= 4 * height) or (upright and height >= max(12 * scale, 2 * width)):
            return True
        area = width * height
        if area >= MARK_AREA_PT2 * scale ** 2:
            return True
        paper = OPEN_AREA_PT2 * scale ** 2
        if area >= paper and area - run.histogram()[255] >= paper:
            return True
    return False


def _short_diagonals(ink, scale: float) -> bool:
    """A small tick or cross can be too short to pass the area check.

    Look for a pair of sloping strokes. A printed stem or bar fills most
    of a column or row. Several letters or the arms of a W can also make
    a wide box, but have more strokes across its interior.
    """
    from PIL import Image

    box = ink.getbbox()
    if not box:
        return False
    width, height = box[2] - box[0], box[3] - box[1]
    if width < MARK_WIDTH_PT * scale or not height <= width <= 2 * height:
        return False
    shape = ink.crop(box)
    for plane in (shape, shape.transpose(Image.Transpose.TRANSPOSE)):
        # In the binary mask the mean grey value is the fraction inked times 255.
        rows = plane.resize((1, plane.height), Image.Resampling.BOX)
        if rows.getextrema()[1] > 2 * 255 / 3:
            return False
        for y in (plane.height // 3, 2 * plane.height // 3):
            row = plane.crop((0, y, plane.width, y + 1))
            if len(_spans(row.getprojection()[0])) > 2:
                return False
    return True


def broad_mark(crop, scale: float, *, uncertain: bool = False) -> bool:
    """Measure the original cell before OCR padding or resizing. White gaps separate neighbouring letters."""
    from heocr.ocr.regions import INK_LEVEL

    across = max(MARK_WIDTH_PT * scale, min(crop.size) / 3)
    ink = crop.convert("L").point(lambda value: 255 if value < INK_LEVEL else 0)
    for left, right in _spans(ink.getprojection()[0]):
        width = right - left
        if width < scale or (width < across and not uncertain):
            continue
        band = ink.crop((left, 0, right, ink.height))
        if _mark_shape(band, scale, across, uncertain):
            return True
    return _short_diagonals(ink, scale)


def _upright_lines(ink, scale: float, at_side: bool) -> list[tuple[int, int, int, int]]:
    """Boxes, band by band, of the lines that run from the top to the bottom of ``ink`` (255 where there is ink); with
    ``at_side`` only of those along its left or right side."""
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

    def beside(middle):
        return middle <= edge or middle >= width - edge

    for line in lines:
        across = line[-1][0] - line[0][0] + 1
        if len(line) < FILLED * across:
            continue
        if across / count * height < LONG_PT * scale:
            continue
        if across < CROSSES * count:
            # A leaning rule may leave the crop at the side.
            first, last = line[0], line[-1]
            if not ((first[0] == 0 or beside(first[1])) and (last[0] == count - 1 or beside(last[1]))):
                continue
            if first[0] != 0 and last[0] != count - 1:
                # Partway along a side, keep a clipped stem. A broken hairline can span the same
                # distance, so measure ink per unit length rather than the enclosing box.
                length = last[2][3] - first[2][1]
                pixels = sum(ink.crop(box).histogram()[255] for _, _, box in line)
                if pixels >= 0.5 * scale * length:
                    continue
        if at_side and not beside(sorted(middle for _, middle, _ in line)[len(line) // 2]):
            continue
        boxes += [box for _, _, box in line]
    return boxes


def only_lines(crop, scale: float, level: int, least: float, at_side: bool = False) -> bool:
    """Whether a cell's image holds such lines (with ``at_side``, along its sides) and, without them, fewer than ``least``
    pixels darker than ``level``."""
    from PIL import Image

    ink = crop.convert("L").point(lambda value: 255 if value < level else 0)
    found = False
    for _ in range(2):  # the lines that stand, then those that lie
        boxes = _upright_lines(ink, scale, at_side)
        for box in boxes:
            ink.paste(0, box)
        found = found or bool(boxes)
        ink = ink.transpose(Image.Transpose.TRANSPOSE)
    return found and ink.histogram()[255] < least
