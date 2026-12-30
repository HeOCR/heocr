"""A ruled header and an unruled band with a short empty strip beside the numbers."""

from tests.synth.pdf import PdfPage, TextLine, make_pdf

HEAD = ("פריט", "ינואר", "פברואר", "מרץ")
ROWS = (("מנורות", "123", "108", "93"), ("כסאות", "1,426", "1,335", "1,519"),
        ("כלים", "", "", ""), ("ספלים", "26.4", "26.4", "18.2"), ("צלחות", "73.6", "73.6", "81.8"))


def figure_band(rows=ROWS, *, header=HEAD, extra=(), label_on_left=False):
    top, start, step = 710, 684, 24
    end = start - step * len(rows)
    bottom = end - 12
    label = 180 if label_on_left else 420
    rules = [(60, y, 540, y) for y in (top, start, bottom)]
    rules += [(x, top, x, bottom) for x in (60, label, 540)]
    rules += [(x, top, x, start) for x in (180, 300, 420) if x != label]
    rules.append((label, end, 60 if label_on_left else 540, end))
    lines = []
    for r, row in enumerate((header, *rows)):
        for c, text in enumerate(row):
            if text:
                col = c if label_on_left else 3 - c
                lines.append(TextLine(text, 60 + col * 120 + (110 if c == 0 else 35), top - 17 - r * step,
                                      size=10, rtl=c == 0 or not r))
    return make_pdf([PdfPage(lines=lines + list(extra), rules=rules)])
