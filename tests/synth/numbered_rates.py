"""Invented OCR lines from a rate sheet with wrapped descriptions."""

from tests.test_ocr_rows import SCALE, line
from heocr.pdf.tables import Rule


def rates(*, gap=False, extra=False, shift=0, parallel=False, wrap=True):
    lines = [
        line([("תשלום", 500, 635)], 60, "title"),
        line([("מחיר", 700, 835), ("מחיר", 300, 435)], 130, "names"),
        line([("שירות", 1340, 1500), ("שנתי", 700, 835), ("יומי", 300, 435)], 180, "names"),
    ]
    top = 250
    for index in range(1, 6):
        n = index + int(gap and index > 2)
        label = [(f"({n})", 1890, 1940), ("שירות", 1730, 1840), ("דואר", 1630, 1710),
                 ("מהיר", 1520, 1610), ("לכל", 1440, 1500), ("העיר", 1330, 1420)]
        if wrap and index in (1, 4):
            lines.append(line(label, top, "body"))
            top += 65
            label = [("וסביבתה", 1660, 1840)]
        x = 700 + (shift if index == 3 else 0)
        values = [(str(410 + index), x, x + 90), ("–" if index == 1 else str(20 + index), 350, 415)]
        if parallel:
            values[1] = ("כתובת", 305, 415)
        lines.append(line(label + values, top, "body"))
        top += 85
    if extra:
        lines.append(line([("(6)", 1890, 1940), ("אחר", 1700, 1820), ("450", 700, 790)], top, "body"))
    lines.append(line([("הערות", 1600, 1900)], top + 160, "footer"))
    return lines, Rule(234 / SCALE, 230 / SCALE, 2000 / SCALE)
