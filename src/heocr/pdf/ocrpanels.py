"""Keep independently headed tracks of short entries in column order."""

from dataclasses import dataclass
from statistics import median

from heocr.ocr.tesseract import OcrLine
from heocr.pdf.ocrrows import TableRows


@dataclass
class TextPanels:
    columns: list[list[OcrLine]]

    @property
    def lines(self) -> list[OcrLine]:
        return [line for column in self.columns for line in column]


def _heading(line: OcrLine) -> bool:
    return 1 <= len(line.words) <= 4 and all(any(ch.isalpha() for ch in word.text)
                                              and not any(ch.isdigit() for ch in word.text) for word in line.words)


def _entry(line: OcrLine) -> bool:
    # Each side must carry both text and its own reference. A numeric column
    # alongside descriptions is evidence of a table, even across a wide gutter.
    return (sum(sum(ch.isalpha() for ch in word.text) >= 2 for word in line.words) >= 2
            and any(word.text.strip(".,:;()").isdigit() for word in line.words))


def headed_panels(table: TableRows, lines: list[OcrLine], rtl: bool) -> TextPanels | None:
    """Recognize two separate runs of complete entries below isolated titles."""
    if table.horizontal_rules or any(len(row) != 2 or any(len(cell) != 1 for cell in row) for row in table.rows):
        return None
    if any(len(piece.words) != len(piece.line.words) for row in table.rows for cell in row for piece in cell):
        return None
    columns = [[cell[0].line for cell in cells] for cells in zip(*table.rows, strict=True)]
    named = all(_heading(column[0]) for column in columns)
    body = [column[1:] if named else column for column in columns]
    if min(map(len, body)) < 4 or any(sum(_entry(line) for line in column) < .75 * len(column) for column in body):
        return None
    height = median(line.bbox[3] - line.bbox[1] for column in body for line in column)
    if height <= 0:
        return None
    right, left = body if rtl else body[::-1]
    if min(line.bbox[0] for line in right) - max(line.bbox[2] for line in left) < 4 * height:
        return None

    panel_columns = []
    held = {id(line) for line in table.lines}
    edge = 2 if rtl else 0
    for source, column in zip(columns, body, strict=True):
        first = column[0].bbox
        pitch = median(b.bbox[1] - a.bbox[1] for a, b in zip(column, column[1:]))
        candidates = source[:1] if named else [line for line in lines if id(line) not in held]
        headings = [line for line in candidates if _heading(line)
                    and abs(line.bbox[edge] - first[edge]) <= height
                    and max(height, 1.15 * pitch) <= first[1] - line.bbox[1] <= 2.25 * pitch]
        if len(headings) != 1:
            return None
        panel_columns.append([headings[0], *column])
    first, second = (column[0] for column in panel_columns)
    if abs(first.bbox[1] - second.bbox[1]) > height:
        return None
    panel = TextPanels(panel_columns)
    claimed = {id(line) for line in panel.lines}
    if len(claimed) != len(panel.lines) or held - claimed:
        return None
    top, bottom = min(line.bbox[1] for line in panel.lines), max(line.bbox[3] for line in panel.lines)
    if any(id(line) not in claimed and line.bbox[1] < bottom and line.bbox[3] > top for line in lines):
        return None
    return panel
