"""Mark isolated breaks in runs of printed calendar years."""

from __future__ import annotations

import re

from heocr.contract import Unread, time_up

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
                yield i, next(j for j, c in enumerate(rows[i]) if c is cell), cell


def check(doc, blocks, flags, signals):
    """Locate suspect years before the deskewed grid is turned back to page coordinates."""
    count = 0
    for block in blocks:
        if "ocr_numeric_grid" not in block.flags or not block.cells or time_up(doc):
            continue
        for i, j, cell in breaks(block.cells):
            if not cell.bbox or FLAG in cell.flags:
                continue
            cell.flags.append(FLAG)
            doc.unread.append(Unread(scope="block", reason=FLAG, page=block.page, bbox=cell.bbox.copy(),
                                     detail=f"row {i}, column {j}: check the year against the scan, "
                                            "it breaks a sequence of consecutive years"))
            count += 1
    if count:
        flags.append("ocr_table_years")
        signals["ocr_table_years"] = count
