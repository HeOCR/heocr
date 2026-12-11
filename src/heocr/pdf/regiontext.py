"""Evidence of missed raster text on pages read from a PDF text layer."""

from dataclasses import replace
from itertools import groupby
from math import ceil

from PIL import Image

from heocr.ocr.regions import INK_LEVEL
from heocr.ocr.tesseract import OcrUnavailable

MAX_MISSED_ROWS = 8  # read at most this many extra rows per image region
MIN_LINE_REREAD_CONFIDENCE = 80


def text_bands(gray):
    """Tight pixel boxes for narrow rows of separated ink, excluding solid fills and rules."""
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
        left, _, right, _ = bounds
        width = right - left
        if width < 2 * height or strip.histogram()[255] >= .6 * height * width:
            continue
        columns = strip.resize((gray.width, 1), Image.Resampling.BOX).tobytes()
        groups = sum(dark for dark, _ in groupby(columns[left:right], key=bool))
        if groups >= 3:
            yield [left, top, right, bottom]


def uncovered_bands(gray, covered):
    """Rows that do not meet any of the covered box's lines vertically."""
    return [band for band in text_bands(gray)
            if not any(bottom > band[1] and top < band[3] for _, top, _, bottom in covered)]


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
