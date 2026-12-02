"""Tables a finder proposes on an image page, put in the place of the page text they cover.

The page is read whole, as if it had no table. A proposed table then takes the place of the lines whose centres
lie inside its outline, but only when its cells, read one by one, hold at least as many letters and digits read
with confidence as those lines do. No word is given twice, and a page without a table is read as it always was.
"""

from __future__ import annotations

from statistics import median

from PIL import Image

from heocr.ocr.regions import INK_LEVEL, paper_level
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord
from heocr.pdf.ocrrows import TableRows
from heocr.pdf.ocrtables import FAINT_INK_DELTA

SURE = 70.0  # a word's confidence for its letters and digits to count
MIN_PAGE_SHARE = 0.01  # a smaller outline is a piece of a QR code or a drawing
MIN_CELLS = 6  # rows times columns; two by two is also what a QR code's corner looks like


MIN_BAND = 6  # pixel rows; a lower band of ink is a speck or a rule
SMALL_TEXT = 0.85  # of the wanted height: text above it is left as it is
MAX_ENLARGE = 4.0
BATCH = 40  # crops per Tesseract process


def _large(outline, rows, columns, size) -> bool:
    area = abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(outline, (*outline[1:], outline[0])))) / 2
    return rows >= 2 and columns >= 2 and rows * columns >= MIN_CELLS and area >= MIN_PAGE_SHARE * size[0] * size[1]


def bent(image) -> list[tuple]:
    from heocr.pdf.bent_rules import bent_grids

    return [(g.mask, g) for g in bent_grids(image) if _large(g.mask, len(g.grid.rows), len(g.grid.xs) - 1, image.size)]


def learned(image, scale, grids) -> list[tuple]:
    out = []
    for grid in grids:
        x0, y0, x1, y1 = (v * scale for v in grid.bbox)
        outline = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        if _large(outline, len(grid.rows), max((len(row) for row in grid.rows), default=0), image.size):
            out.append((outline, grid))
    return out


def text_height(crop) -> float | None:
    """The ink height of the crop's text lines in pixels: the median band of rows with ink, specks and rules left out."""
    gray = crop.convert("L")
    cut = max(INK_LEVEL, paper_level(gray) - FAINT_INK_DELTA)
    rows = gray.point(lambda v: 255 if v < cut else 0).resize((1, gray.height), Image.Resampling.BOX).tobytes()
    bands, start = [], None
    for y, value in enumerate((*rows, 0)):
        if value and start is None:
            start = y
        elif not value and start is not None:
            bands.append(y - start)
            start = None
    bands = [b for b in bands if b >= MIN_BAND]
    return median(bands) if bands else None


def enlarged(crop, target: float):
    """The crop with its text at ``target`` pixels of ink height, when it is smaller."""
    height = text_height(crop)
    if height is None or height >= SMALL_TEXT * target:
        return crop
    factor = min(target / height, MAX_ENLARGE)
    return crop.resize((max(1, round(crop.width * factor)), max(1, round(crop.height * factor))), Image.Resampling.BICUBIC)


class _Ahead:
    """Stands in for the engine: notes the crops asked for, then gives their readings."""

    def __init__(self, engine):
        self._engine = engine
        self._asked: dict = {}
        self._read: dict = {}
        self.noting = True

    def __getattr__(self, name):
        return getattr(self._engine, name)

    @staticmethod
    def _key(image, dpi, psm):
        return image.mode, image.size, hash(image.tobytes()), dpi, psm

    def recognize(self, image, dpi=300, psm=None, **options):
        key = self._key(image, dpi, psm)
        if self.noting:
            self._asked[key] = image
            word = OcrWord("\u05d0", [0, 0, *image.size], 99.0)
            return OcrResult([OcrLine(word.text, word.bbox, [99.0], words=[word])])
        return self._read[key] if key in self._read else self._engine.recognize(image, dpi=dpi, psm=psm, **options)

    def fetch(self):
        self.noting = False
        calls: dict = {}
        for key, image in self._asked.items():
            calls.setdefault(key[-2:], []).append((key, image))
        for (dpi, psm), items in calls.items():
            for first in range(0, len(items), BATCH):
                batch = items[first:first + BATCH]
                try:
                    results = self._engine.recognize_batch([image for _, image in batch], dpi, psm=psm)
                except (OcrUnavailable, ValueError):
                    continue  # read one by one
                self._read.update(zip((key for key, _ in batch), results))


def read_ahead(doc, engine, read):
    """``read(engine)`` with its crops recognized in a few batches instead of one process each."""
    ahead = _Ahead(engine)
    before = len(doc.unread)
    read(ahead)
    del doc.unread[before:]
    ahead.fetch()
    return read(ahead)


def _inside(outline, box) -> bool:
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    inside = False
    for (x0, y0), (x1, y1) in zip(outline, (*outline[1:], outline[0])):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def sure_chars(lines) -> int:
    return sum(sum(ch.isalnum() for ch in word.text) for line in lines
               for word, confidence in zip(line.words, line.confidences) if confidence >= SURE)


def replace(doc, proposals, lines, unruled: list[TableRows], read_cells):
    """(table blocks, their characters, the lines left, the unruled tables left, the two counts per proposal)."""
    blocks, chars, weighed = [], 0, []
    lines = list(lines)
    for outline, candidate in proposals:
        covered = {id(line) for line in lines if _inside(outline, line.bbox)}
        before = len(doc.unread)
        reading = read_cells(candidate)
        page_sure = sure_chars(line for line in lines if id(line) in covered)
        table_sure = sum(block._sure_chars for block in reading[0]) if reading is not None else -1
        taken = reading is not None and table_sure > 0 and table_sure >= page_sure
        weighed.append([table_sure, page_sure, taken])
        if not taken:
            del doc.unread[before:]
            continue
        blocks.extend(reading[0])
        chars += reading[1]
        lines = [line for line in lines if id(line) not in covered]
        # An unruled table made of lines that are gone is gone too; what it had besides is page text again.
        unruled = [table for table in unruled if not any(id(line) in covered for line in table.lines)]
    return blocks, chars, lines, unruled, weighed
