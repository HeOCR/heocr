"""Read a Hebrew letterhead's recipient column before its paired dates."""

import re
from statistics import median

from heocr.ocr.tesseract import OcrLine


_HEBREW_DATE = re.compile(
    r"""[א-ת]["״׳']?[א-ת]? ב?(?:תשרי|(?:מר)?חשוו?ן|כסלו|טבת|שבט|אדר(?: [אב]['׳]?)?|ניסן|אייר|סיוון|סיון|תמוז|אב|אלול) """
    r'[א-ת]{2,4}["״][א-ת]'
)
_CIVIL_DATE = re.compile(
    r"(?:0?[1-9]|[12][0-9]|3[01]) "
    r"ב?(?:ינואר|פברואר|מרץ|מרס|אפריל|מאי|יוני|יולי|אוגוסט|ספטמבר|אוקטובר|נובמבר|דצמבר) [0-9]{4}"
)


def order_letterhead(lines: list[OcrLine], width: int, height: int) -> list[OcrLine] | None:
    """Swap two intact, isolated columns in a single RTL opening paragraph."""
    for i, greeting in enumerate(lines):
        if greeting.text != "לכבוד" or i < 2 or i + 1 >= len(lines):
            continue
        start, end = i - 2, i + 2
        group = lines[start:end]
        hebrew, civil, _, recipient = group
        if (not _HEBREW_DATE.fullmatch(hebrew.text) or not _CIVIL_DATE.fullmatch(civil.text)
                or not re.fullmatch(r"[א-ת]{2,}(?: [א-ת]{2,}){0,4}", recipient.text)):
            continue
        if (any(row.paragraph != greeting.paragraph for row in group)
                or (start and lines[start - 1].paragraph == greeting.paragraph)
                or (end < len(lines) and lines[end].paragraph == greeting.paragraph)
                or any(w.inserted or w.unconfirmed for row in group for w in row.words)):
            continue

        # A small vertical offset can make the whole left pair sort first.
        # Both pairs must be compact, flush to opposite sides of a wide gutter.
        a, b, c, d = (row.bbox for row in group)
        h = median(y1 - y0 for _, y0, _, y1 in (a, b, c, d))
        if not (h > 0 and all(0 <= x < r <= width and 0 <= y < bottom <= .3 * height
                              for x, y, r, bottom in (a, b, c, d))
                and max(a[2], b[2]) <= .4 * width and min(c[0], d[0]) >= .6 * width
                and abs(a[0] - b[0]) <= h and abs(c[2] - d[2]) <= h
                and 0 <= b[1] - a[3] <= 1.5 * h and 0 <= d[1] - c[3] <= 1.5 * h
                and abs(c[1] - b[3]) <= h):
            continue
        if any(row.bbox[1] < d[3] and row.bbox[3] > a[1]
               for j, row in enumerate(lines) if not start <= j < end):
            continue
        return [*lines[:start], greeting, recipient, hebrew, civil, *lines[end:]]
    return None
