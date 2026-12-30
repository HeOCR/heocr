"""Check a break in a printed run of calendar years against the cell image."""

from __future__ import annotations

import re

from heocr.contract import Unread, time_up
from heocr.ocr.tesseract import OcrUnavailable

FLAG = "table_year_unsure"
_YEAR = re.compile(r"(?:19|20)[0-9]{2}")


def _columns(rows):
    columns = {}
    for i, row in enumerate(rows):
        k = 0
        for cell in row:
            if cell.colspan == cell.rowspan == 1:
                columns.setdefault(k, {})[i] = cell
            k += cell.colspan
    return columns.values()


def breaks(rows):
    """Check only interior positions with another full step on at least one side."""
    for column in _columns(rows):
        years = {i: int(c.text.strip()) for i, c in column.items() if _YEAR.fullmatch(c.text.strip())}
        for i, cell in column.items():
            a, b = years.get(i - 1), years.get(i + 1)
            if not a or not b or abs(b - a) != 2 or not re.fullmatch("[0-9]{3,4}", cell.text.strip()):
                continue
            step = (b - a) // 2
            if years.get(i) != a + step and (years.get(i - 2) == a - step or years.get(i + 2) == b + step):
                yield i, next(j for j, c in enumerate(rows[i]) if c is cell), cell, a + step


def _read(doc, numbers, image, scale, cell):
    """Require independent readings of the isolated ink. No sequence information enters either reader."""
    if not numbers or not doc._crnn or not cell.bbox or doc._deadline is not None:
        return None
    x, y, r, b = (round(v * scale) for v in cell.bbox)
    if not (0 <= x < r <= image.width and 0 <= y < b <= image.height and (r - x) * (b - y) <= 250_000):
        return None
    crop = image.crop((x, y, r, b))
    reading = doc._crnn.read_many([crop])[0]
    if not reading or not _YEAR.fullmatch(reading.text.strip()):
        return None
    try:
        result = numbers.recognize(crop, dpi=round(scale * 72), psm=8)
    except OcrUnavailable:
        return None
    words = [word for line in result.lines for word in line.words]
    if len(words) == 1 and words[0].confidence >= 90 and words[0].text.strip() == reading.text.strip():
        return words[0].text.strip()
    return None


def check(doc, blocks, numbers, image, scale, flags, signals):
    """Reread flagged positions before the sheet's coordinates are turned back to the page."""
    changed = unsure = 0
    for block in blocks:
        if "ocr_numeric_grid" not in block.flags or not block.cells or time_up(doc):
            continue
        for i, j, cell, expected in list(breaks(block.cells)):
            if not cell.bbox or FLAG in cell.flags:
                continue
            found = _read(doc, numbers, image, scale, cell)
            if found is not None and int(found) == expected and doc.options.get("repairs", True):
                block.repairs.append({"rule": "table_year_reread", "count": 1, "row": i, "column": j,
                                      "from": cell.text, "to": found})
                cell.text = found
                cell.flags.append("table_year_reread")
                changed += 1
            else:
                cell.flags.append(FLAG)
                doc.unread.append(Unread(scope="block", reason=FLAG, page=block.page, bbox=cell.bbox.copy(),
                                         detail=f"row {i}, column {j}: check the year against the scan, "
                                                "it breaks a sequence of consecutive years"))
                unsure += 1
    if changed or unsure:
        flags.append("ocr_table_years")
        signals["ocr_table_years"] = {"reread": changed, "unsure": unsure}
