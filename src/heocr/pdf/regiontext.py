"""Evidence of missed raster text on pages read from a PDF text layer."""

from dataclasses import replace
from itertools import groupby
from math import ceil

import numpy as np
from PIL import Image

from heocr.ocr.regions import INK_LEVEL, paper_level
from heocr.ocr.tesseract import OcrUnavailable

MAX_MISSED_ROWS = 8  # read at most this many extra rows per image region
MIN_LINE_REREAD_CONFIDENCE = 80
SHORT_WORD_MIN_ASPECT = .6  # a short word's ink is at least this wide for its height
SHORT_WORD_ROW_PX = 2  # ink pixels that make a row of a short word
SHORT_WORD_MIN_HEIGHT_PX = 10
SHORT_WORD_FILL = (.12, .6)  # a word's ink fills this share of its box: less is speckle, more a solid mark
LIGHT_LEVEL = 200  # pixels lighter than this inside a solid dark bar are its text
LIGHT_TEXT_SHARE = (.03, .45)  # the share of a bar's interior that its text may light
SHAPE_SIDE_PT = 5.0  # a solid patch this wide and high is thicker than any letter's stroke in a cell
SHAPE_DELTA, SHAPE_TONE_DELTA = 30, 42  # grey levels below the page's paper: of a drawn shape's every pixel, and of its middle
# tone. A light shading near the first limit passes it in places only, and those patches are no shape.
SHAPE_TONE = 25  # a shape's fill is one tone: its pixels lie this close to its middle one ...
SHAPE_CONTENT_PT = 2.0  # ... but for this many square points; more of another tone, on the fill or as holes in it, is writing
SHAPE_LETTER_PT = 4.0  # light letters on a fill have it this near on their sides
SHAPE_CELL_SHARE = (.01, .85)  # of a cell: a shape that takes less is an arrow's end by a long text, one that takes more is shading
SHAPE_OUTLINE_PT = 1.5  # a shape's drawn outline, and its soft edge


def _row_strips(gray):
    """Each run of rows holding ink, as (ink strip, tight left, top, right, bottom) in pixels."""
    ink = gray.point(lambda value: 255 if value < INK_LEVEL else 0)
    rows = ink.resize((1, gray.height), Image.Resampling.BOX).tobytes()
    for dark, group in groupby(enumerate(rows), key=lambda row: row[1] >= 2):
        if not dark:
            continue
        bounds = [row[0] for row in group]
        top, bottom = bounds[0], bounds[-1] + 1
        height = bottom - top
        if height < 4 or height > gray.height / 4:
            continue
        strip = ink.crop((0, top, gray.width, bottom))
        bounds = strip.getbbox()
        if bounds is None:
            continue
        yield strip, bounds[0], top, bounds[2], bottom


def _separated_groups(strip, left, right):
    columns = strip.resize((strip.width, 1), Image.Resampling.BOX).tobytes()
    return sum(dark for dark, _ in groupby(columns[left:right], key=bool))


def text_bands(gray):
    """Tight pixel boxes for narrow rows of separated ink, excluding solid fills and rules."""
    for strip, left, top, right, bottom in _row_strips(gray):
        height, width = bottom - top, right - left
        if width < 2 * height or strip.histogram()[255] >= .6 * height * width:
            continue
        if _separated_groups(strip, left, right) >= 3:
            yield [left, top, right, bottom]


def short_word_bands(gray):
    """Tight boxes for a short word's ink: wider than tall but narrower than a text row's two heights.

    ``text_bands`` leaves these out: a one-word answer (a yes beside its question) is only about as wide
    as tall, and its rows hold too little of the page's width to count as ink rows. Alone such ink is also
    a stamp or a mark, so a reader accepts one only on a confident line read.
    """
    ink = np.asarray(gray) < INK_LEVEL
    counts = ink.sum(axis=1)
    start = None
    for row in range(len(counts) + 1):
        inked = row < len(counts) and counts[row] >= SHORT_WORD_ROW_PX
        if inked and start is None:
            start = row
        elif not inked and start is not None:
            top, bottom, start = start, row, None
            height = bottom - top
            if height < SHORT_WORD_MIN_HEIGHT_PX or height > gray.height / 4:
                continue
            columns = np.flatnonzero(ink[top:bottom].any(axis=0))
            if not len(columns):
                continue
            left, right = int(columns[0]), int(columns[-1]) + 1
            width = right - left
            fill = ink[top:bottom, left:right].mean()
            groups = int(1 + (np.diff(columns) > 1).sum())
            if SHORT_WORD_MIN_ASPECT * height <= width < 2 * height and SHORT_WORD_FILL[0] <= fill < SHORT_WORD_FILL[1] and groups >= 2:
                yield [left, top, right, bottom]


def light_text_bands(gray):
    """(text box, bar box) pairs for light text on a solid dark bar (a white heading on a coloured band).

    The bar is a solid fill, so ``text_bands`` skips it. Its text is the lighter pixels inside the fill:
    they must make a text-shaped row, a minor part of the bar, clear of its edges.
    """
    for strip, left, top, right, bottom in _row_strips(gray):
        height, width = bottom - top, right - left
        if width < 2 * height or strip.histogram()[255] < .6 * height * width:
            continue
        inset = max(2, height // 12)
        if width <= 2 * inset or height <= 2 * inset:
            continue
        inner = gray.crop((left + inset, top + inset, right - inset, bottom - inset))
        light = inner.point(lambda value: 255 if value > LIGHT_LEVEL else 0)
        total = inner.width * inner.height
        box = light.getbbox()
        if box is None or not LIGHT_TEXT_SHARE[0] <= light.histogram()[255] / total <= LIGHT_TEXT_SHARE[1]:
            continue
        box_height, box_width = box[3] - box[1], box[2] - box[0]
        if box_height < 4 or box_width < 2 * box_height or _separated_groups(light, box[0], box[2]) < 3:
            continue
        yield ([left + inset + box[0], top + inset + box[1], left + inset + box[2], top + inset + box[3]],
               [left, top, right, bottom])


def uncovered_bands(gray, covered):
    """Rows that do not meet any of the covered box's lines vertically."""
    return [band for band in text_bands(gray) if _clear_of(band, covered)]


def uncovered_extra_bands(gray, covered, rows):
    """(band, bar) pairs for short words and light-on-dark bar text that no covered line meets.

    ``bar`` is the dark bar to read inverted, or None for a short word. The plain detector skips these, so
    rows that ``uncovered_bands`` already lists (``rows``) are not repeated. A band here is evidence only
    if a confident line read confirms it; a failed read is not reported as lost body ink, but as an
    unconfirmed line (``layer_scan_line_unconfirmed``).
    """
    found = [(band, None) for band in short_word_bands(gray)] + list(light_text_bands(gray))
    return sorted((item for item in found
                   if _clear_of(item[0], covered) and not any(_overlaps(item[0], row) for row in rows)),
                  key=lambda item: (item[0][1], item[0][0]))


def inverted_bar(gray, bar):
    """A copy of ``gray`` with the dark bar's box inverted, so its light text reads dark on light."""
    from PIL import ImageOps

    copy = gray.copy()
    copy.paste(ImageOps.invert(gray.crop(tuple(bar))), (bar[0], bar[1]))
    return copy


REDACTION_DARK_LEVEL = 90  # pixels darker than this are the fill of a blacked-out box
REDACTION_TILE_PT = 1.5  # the fill is looked for in square tiles this many points wide
REDACTION_TILE_SOLID = .97  # of a tile's pixels dark: the tile is all fill
REDACTION_MIN_SIDE_PT = 8  # a box is at least this high and wide: thick rules, tick boxes and letter strokes are less
REDACTION_MIN_FILL = .7  # of its bounding box: a rectangle or a few joined ones, not a drawn shape
REDACTION_MAX_STD = 20  # grey levels over the fill: flat, as a photo's dark parts are not
REDACTION_RIM_PT = 2  # the rim around the box, in points
REDACTION_RIM_PAPER = .7  # of the rim is paper: a box drawn on the page, not the dark part of a picture
REDACTION_CELL_SIDE = .75  # of the least side: how much of a box lies in a table cell for the cell to be redacted
REDACTION_WHOLE_CELL = .9  # of a cell's area dark: the cell's own fill, not a box drawn over its text
REDACTION_PAD_PT = .75  # a blacked-out box is blanked this far beyond its fill, past its soft edge
REDACTION_MAX_SHARE = .25  # of the image: a larger dark area is a picture, not a blacked-out field


def solid_dark_boxes(gray, scale):
    """Pixel boxes of flat, dark filled rectangles on paper: fields blacked out on a scan, which hold no text.

    A box is a group of tiles all in dark fill (one rectangle, or a few joined, as when two strokes of a
    marker overlap), at least ``REDACTION_MIN_SIDE_PT`` high and wide, filling most of its bounding box,
    with no light hole inside (light text on a dark bar has its letters as holes), of a flat grey, and with
    paper around it (a dark part of a photo has the rest of the photo around it). OCR reads such a box as a
    symbol or two; nothing in it can be read.
    """
    image = np.asarray(gray if gray.mode == "L" else gray.convert("L"))
    tile = max(2, round(REDACTION_TILE_PT * scale))
    rows, cols = image.shape[0] // tile, image.shape[1] // tile
    min_side = REDACTION_MIN_SIDE_PT * scale
    if rows * tile < min_side or cols * tile < min_side:
        return []
    dark = image[:rows * tile, :cols * tile] < REDACTION_DARK_LEVEL
    solid = dark.reshape(rows, tile, cols, tile).mean(axis=(1, 3)) >= REDACTION_TILE_SOLID
    if not solid.any():
        return []
    label = np.zeros(solid.shape, dtype=np.int32)
    found = []
    for start in zip(*np.nonzero(solid)):
        if label[start]:
            continue
        number = len(found) + 1
        label[start] = number
        stack, members = [start], []
        while stack:
            r, c = stack.pop()
            members.append((r, c))
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < rows and 0 <= nc < cols and solid[nr, nc] and not label[nr, nc]:
                    label[nr, nc] = number
                    stack.append((nr, nc))
        found.append(members)
    rim = max(2, round(REDACTION_RIM_PT * scale))
    boxes = []
    for number, members in enumerate(found, 1):
        r0, c0 = min(r for r, _ in members), min(c for _, c in members)
        r1, c1 = max(r for r, _ in members) + 1, max(c for _, c in members) + 1
        if (r1 - r0 + 2) * tile < min_side or (c1 - c0 + 2) * tile < min_side:
            continue
        mine = label[r0:r1, c0:c1] == number
        if len(members) < REDACTION_MIN_FILL * mine.size or _enclosed(~mine):
            continue
        fill = image[r0 * tile:r1 * tile, c0 * tile:c1 * tile][np.kron(mine, np.ones((tile, tile), dtype=bool))]
        if fill.std() > REDACTION_MAX_STD:
            continue
        # The box itself: the tiles' rows and columns, out to the fill's edge in the tiles beside them.
        top, left = max(0, (r0 - 1) * tile), max(0, (c0 - 1) * tile)
        bottom, right = min(image.shape[0], (r1 + 1) * tile), min(image.shape[1], (c1 + 1) * tile)
        window = image[top:bottom, left:right] < REDACTION_DARK_LEVEL
        ys = np.flatnonzero(window.sum(axis=1) >= tile)
        xs = np.flatnonzero(window.sum(axis=0) >= tile)
        box = [int(left + xs[0]), int(top + ys[0]), int(left + xs[-1]) + 1, int(top + ys[-1]) + 1]
        width, height = box[2] - box[0], box[3] - box[1]
        if min(width, height) < min_side or width * height > REDACTION_MAX_SHARE * image.size:
            continue
        x0, y0 = max(0, box[0] - rim), max(0, box[1] - rim)
        x1, y1 = min(image.shape[1], box[2] + rim), min(image.shape[0], box[3] + rim)
        around = np.ones((y1 - y0, x1 - x0), dtype=bool)
        around[box[1] - y0:box[3] - y0, box[0] - x0:box[2] - x0] = False
        if not around.any() or (image[y0:y1, x0:x1][around] >= INK_LEVEL).mean() < REDACTION_RIM_PAPER:
            continue
        boxes.append(box)
    return boxes


def _enclosed(gaps) -> bool:
    """Whether any True cell of ``gaps`` (the tiles of a box that are not its fill) is cut off from the box's edge."""
    rows, cols = gaps.shape
    reached = np.zeros_like(gaps)
    stack = [(r, c) for r in range(rows) for c in (0, cols - 1)] + [(r, c) for r in (0, rows - 1) for c in range(cols)]
    stack = [cell for cell in stack if gaps[cell]]
    for cell in stack:
        reached[cell] = True
    while stack:
        r, c = stack.pop()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < rows and 0 <= nc < cols and gaps[nr, nc] and not reached[nr, nc]:
                reached[nr, nc] = True
                stack.append((nr, nc))
    return bool((gaps & ~reached).any())


def blank_boxes(gray, boxes, pad):
    """A copy of ``gray`` with the pixel boxes, grown by ``pad`` pixels, painted in the paper's grey."""
    from PIL import ImageDraw

    out = gray.copy()
    draw = ImageDraw.Draw(out)
    level = paper_level(gray)
    for x0, y0, x1, y1 in boxes:
        draw.rectangle([x0 - pad, y0 - pad, x1 + pad - 1, y1 + pad - 1], fill=level if out.mode == "L" else (level,) * len(out.mode))
    return out


def redacted_cells(gray, scale, grids):
    """Marks each cell of ``grids`` that holds a blacked-out box (``cell["redacted"]``), and returns the parts of the boxes
    inside those cells, in pixels: nothing in them can be read. A cell that is dark from edge to edge is not marked: that is
    as well the design of the table."""
    found = solid_dark_boxes(gray, scale) if grids else []
    inside = []
    for cell in (cell for grid in grids for row in grid.rows for cell in row if found and cell["box"]):
        x0, y0, x1, y1 = (v * scale for v in cell["box"])
        for a, b, c, d in found:
            part = [max(a, x0), max(b, y0), min(c, x1), min(d, y1)]
            width, height = part[2] - part[0], part[3] - part[1]
            if min(width, height) < REDACTION_CELL_SIDE * REDACTION_MIN_SIDE_PT * scale:
                continue
            if width * height >= REDACTION_WHOLE_CELL * (x1 - x0) * (y1 - y0):
                continue
            cell["redacted"] = True
            inside.append([round(v) for v in part])
    return inside


def _patches(mask, side):
    """Where a ``side`` x ``side`` square of ``mask`` is all set: the part of it that is solid."""
    height, width = mask.shape
    if height < side or width < side:
        return np.zeros_like(mask)
    full = _box_sums(mask, side) == side * side
    return _box_sums(np.pad(full, side - 1), side) > 0


def _box_sums(mask, side):
    total = np.pad(mask.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return total[side:, side:] - total[:-side, side:] - total[side:, :-side] + total[:-side, :-side]


def _grown(mask, by):
    return _box_sums(np.pad(mask, by), 2 * by + 1) > 0


def _held_in(dark, reach):
    """What is not ``dark`` but has something dark within ``reach`` pixels on three of its four sides or on all: light letters in
    a dark fill, also where the cell's edge cuts them."""
    sides = np.zeros(dark.shape, np.int8)
    for turned, count in ((dark, sides), (dark[::-1], sides[::-1]), (dark.T, sides.T), (dark.T[::-1], sides.T[::-1])):
        rows = np.arange(len(turned))[:, None]
        count += rows - np.maximum.accumulate(np.where(turned, rows, -reach - 1), 0) <= reach
    return ~dark & (sides >= 3)


def without_drawn_shapes(image, scale, grids):
    """The image with the drawn shapes that lie across cells of ``grids`` painted over (a block arrow through a row, the bar
    of a timeline), and those cells marked (``cell["shape"]``): OCR reads such a shape as a letter or a digit.

    A shape is a patch of one even tone, thicker than a letter's stroke, that comes in from the cell's edge. Left as they are:
    a cell shaded from edge to edge, a large cell that a shape only touches, a fill with text on it, and a mark that
    stands inside its cell, such as a filled box."""
    cells = [cell for grid in grids for row in grid.rows for cell in row if cell["box"]]
    if not cells:
        return image
    gray = image.convert("L")
    pixels, paper, side = np.asarray(gray), paper_level(gray), round(SHAPE_SIDE_PT * scale)
    pad, out = max(1, round(SHAPE_OUTLINE_PT * scale)), None
    for cell in cells:
        x0, y0, x1, y1 = cell["box"]
        x0, y0, x1, y1 = max(0, round(x0 * scale)), max(0, round(y0 * scale)), round(x1 * scale), round(y1 * scale)
        y0, y1, x0, x1 = y0 + pad, y1 - pad, x0 + pad, x1 - pad
        # A bar on the line between two rows shows each cell a strip of itself: it is measured with what lies past the cell's edge.
        top, left = max(0, y0 - side), max(0, x0 - side)
        around = pixels[top:y1 + side, left:x1 + side]
        cell_part = (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))
        dark = around < paper - SHAPE_DELTA
        if dark.sum() < side * side:
            continue
        patches = _patches(dark, side)
        shape = patches[cell_part]
        if not SHAPE_CELL_SHARE[0] <= shape.mean() < SHAPE_CELL_SHARE[1]:
            continue
        if max(edge.sum() for edge in (shape[0], shape[-1], shape[:, 0], shape[:, -1])) < side:
            continue
        inner, heart = around[cell_part], ~_grown(~patches, pad)[cell_part]  # the heart: without the outline
        if not heart.any():
            continue
        tone = float(np.median(inner[heart]))
        if tone > paper - SHAPE_TONE_DELTA:
            continue
        near = _grown(patches, side)[cell_part]
        written = ((heart & (abs(inner - tone) > SHAPE_TONE)) | (near & _held_in(dark[cell_part], round(SHAPE_LETTER_PT * scale)))).sum()
        if written > SHAPE_CONTENT_PT * scale * scale:
            continue
        # The outline goes with the shape, and so do its thin ends, such as an arrow's tip, in its own tone or lighter.
        over = _grown(patches, pad)[cell_part] | (near & (inner >= tone - SHAPE_TONE))
        if out is None:
            out = np.array(image)
        out[y0:y1, x0:x1][over] = paper
        cell["shape"] = True
    return image if out is None else Image.fromarray(out)


def _clear_of(band, covered):
    return not any(bottom > band[1] and top < band[3] for _, top, _, bottom in covered)


def _overlaps(first, second):
    return first[0] < second[2] and second[0] < first[2] and first[1] < second[3] and second[1] < first[3]


def _same_line(band, box):
    return min(band[3], box[3]) - max(band[1], box[1]) >= .5 * min(band[3] - band[1], box[3] - box[1])


def _bad_hebrew_end(text):
    words = text.split()
    for word in words[:1] + words[-1:]:
        word = word.strip(".,;:!?()[]{}")
        if len(word) >= 3 and all("א" <= c <= "ת" for c in word) and word[-1] in "כמנפצ":
            return True
    return False


def _extended_line(engine, gray, dpi, band, original):
    """Accept only the existing text extended at its ends by a confident line read."""
    line = _read_line(engine, gray, dpi, band)
    if line is None:
        return None
    before, after = " ".join(original.text.split()), " ".join(line.text.split())
    if (not before or before == after or not (after.startswith(before) or after.endswith(before))
            or [c for c in before if c.isdigit()] != [c for c in after if c.isdigit()]
            or _bad_hebrew_end(after)):
        return None
    return replace(line, paragraph=original.paragraph)


def _read_line(engine, gray, dpi, band):
    """Read a text-shaped band with space around the full line, in region pixels."""
    height = band[3] - band[1]
    margin = ceil(height / 3)
    x0, y0 = max(0, band[0] - margin), max(0, band[1] - margin)
    x1, y1 = min(gray.width, band[2] + margin), min(gray.height, band[3] + margin)
    try:
        result = engine.recognize(gray.crop((x0, y0, x1, y1)), dpi=dpi, psm=7)
    except OcrUnavailable:
        return None
    if len(result.lines) != 1 or (result.mean_confidence or 0) < MIN_LINE_REREAD_CONFIDENCE:
        return None
    line = result.lines[0]

    def move(box):
        return [box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0]

    return replace(line, bbox=move(line.bbox), words=[replace(w, bbox=move(w.bbox)) for w in line.words])


def _edge_sliver(gray, band):
    """A thin disconnected upright stroke at a line end can be a clipped glyph."""
    x0, y0, x1, y1 = band
    height = y1 - y0
    columns = gray.crop(band).point(lambda value: 255 if value < INK_LEVEL else 0)
    runs = [(bool(ink), len(list(group))) for ink, group in groupby(
        columns.resize((x1 - x0, 1), Image.Resampling.BOX).tobytes(), key=bool
    )]
    for direction in (runs, runs[::-1]):
        if len(direction) >= 3 and direction[0][0] and direction[0][1] <= .06 * height <= direction[1][1] <= .65 * height:
            width = direction[0][1]
            edge = columns.crop((0, 0, width, height) if direction is runs else (columns.width - width, 0, columns.width, height))
            bounds = edge.getbbox()
            if bounds and bounds[3] - bounds[1] >= .6 * height:
                return True
    return False


def read_uncovered_band(engine, gray, dpi, band):
    """Read one uncovered row only if OCR locates its usable text across the ink."""
    line = _read_line(engine, gray, dpi, band)
    tol = max(2, .07 * (band[3] - band[1]))
    if (line is None or not any(ch.isalnum() for ch in line.text) or not _same_line(band, line.bbox)
            or band[0] < line.bbox[0] - tol or band[2] > line.bbox[2] + tol
            or _edge_sliver(gray, band) or _bad_hebrew_end(line.text)):
        return None
    return line


def check_lines(gray, result, engine, dpi, stop):
    """Reread clipped ends and wholly missed rows where a region has visible line ink."""
    lines = list(result.lines)
    unread = []
    missing_reads = 0
    for row, band in enumerate(text_bands(gray)):
        matched = [i for i, line in enumerate(lines) if _same_line(band, line.bbox)]
        tol = max(2, .07 * (band[3] - band[1]))
        if not matched:
            # Bound extra OCR on large images. Further rows are still listed as unread.
            line = None
            if missing_reads < MAX_MISSED_ROWS and not stop():
                missing_reads += 1
                line = read_uncovered_band(engine, gray, dpi, band)
            if line is None:
                unread.append(band)
                continue
            # Insert without reordering the first pass's other lines.
            position = next((i for i, other in enumerate(lines) if other.bbox[1] >= band[3]), len(lines))
            lines.insert(position, replace(line, paragraph=("recovered", str(row))))
            continue
        if len(matched) != 1:
            continue  # multiple columns may share the same row
        i = matched[0]
        line = lines[i]
        short = band[0] < line.bbox[0] - tol or band[2] > line.bbox[2] + tol
        clipped = _edge_sliver(gray, band)
        if not (short or clipped or _bad_hebrew_end(line.text)):
            continue
        repaired = None if stop() else _extended_line(engine, gray, dpi, band, line)
        if repaired is not None:
            lines[i] = repaired
        # A reread can restore an intact word while a sliver at the other end
        # still lacks the pixels needed to identify its letter.
        if clipped or repaired is None or band[0] < repaired.bbox[0] - tol or band[2] > repaired.bbox[2] + tol:
            unread.append(band)
    return replace(result, lines=lines), unread
