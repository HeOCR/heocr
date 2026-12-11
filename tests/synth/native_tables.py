"""Invented native PDFs with an independent exact table oracle."""
from dataclasses import dataclass

from tests.synth.pdf import PdfPage, TextLine, make_pdf

W, H = 595, 842


@dataclass(frozen=True)
class Cell:
    text: str
    kind: str = "label"
    colspan: int = 1
    rowspan: int = 1
    covered: bool = False


@dataclass(frozen=True)
class Case:
    id: str
    style: str
    rows: tuple[tuple[Cell, ...], ...]
    widths: tuple[int, ...] = (164, 157, 161)
    pitch: int = 30
    x: int = 548


LABELS = ("מדידת אור", "כיול עדשה", "כיוון סרגל", "סיבוב מנוף", "סימון טבעת")
COMMENTS = ("סבב בוקר", "ערך מעודכן", "בדיקה חוזרת", "מדידה מקבילה", "תצפית ערב")


def records(values, kinds, extra=True):
    head = (Cell("פעולה"), Cell("תוצאה"), Cell("מקור המדידה")) if extra else (Cell("פעולה"), Cell("תוצאה"))
    return (head,) + tuple(
        (Cell(LABELS[i]), Cell(value, kind), Cell(COMMENTS[i])) if extra else
        (Cell(LABELS[i]), Cell(value, kind))
        for i, (value, kind) in enumerate(zip(values, kinds, strict=True))
    )


def group(values, kind, extra=True):
    return records(values, [kind] * len(values), extra)


def merged(rows):
    return ((Cell("תוצאות מדידת אור", colspan=3),), *rows)


def spanning():
    rows = list(merged(group(("17.6%", "8.3%", "61%", "0"), "percent")))
    first, second = rows[2:4]
    rows[2] = (*first[:2], Cell("סבב בוקר", rowspan=2))
    rows[3] = (*second[:2], Cell("", covered=True))
    return tuple(rows)


def cases():
    return [
        Case("r-signed", "ruled", group(("+17.63", "-8.42", "−6.25", "0"), "sign")),
        Case("r-currency", "ruled", group(("$ 347.35", "₪ 92.45", "76.50 €", "£ 4.09"), "currency")),
        Case("r-percent", "ruled", group(("+18.29%", "6.40 %", "9.21‰", "-0.35 %"), "percent")),
        Case("r-accounting", "ruled", group(("(482.63)", "[29.70]", "($ 310.49)", "(7.18%)"), "accounting")),
        Case("s-signed", "shaded", group(("+39.48", "78.26-", "−9.24", "+7"), "sign")),
        Case("s-currency", "shaded", group(("₪1,486.31", "€ 67,42", "$ 12,841.06", "83.76 ₪"), "currency")),
        Case("s-percent", "shaded", group(("6.51%", "-3.48 %", "+9.38‰", "0%"), "percent")),
        Case("s-accounting", "shaded", group(("(0.48%)", "($ 620.18)", "[37,14]", "(1,480.90)"), "accounting")),
        Case("b-signed", "borderless", group(("+59.64", "-21.45", "−8.91", "52.04-", "0"), "sign")),
        Case("b-currency", "borderless", group(("$ 62.83", "₪ 918", "€ 6,81", "18.4 ₪", "£21.53"), "currency")),
        Case("b-percent", "borderless", group(("+18.7%", "-4.38 %", "65.1‰", "0%", "19.5 %"), "percent")),
        Case("b-accounting", "borderless", group(("(384.63)", "[99.70]", "($ 380.49)", "(7.17%)", "(24.55 €)"), "accounting")),
        Case("b-two-columns", "borderless", group(("+3.04", "+41.27", "−5.21", "68.29-", "75.16"), "sign", False), (216, 218)),
        Case("m-labeled", "merged", merged(group(("קוד מדידה", "כיסוי", "שמורה", "צילום"), "label"))),
        Case("m-currency", "merged", merged(group(("€ 26,81", "$ 907.14", "₪ 358.71", "48.06 ₪"), "currency"))),
        Case("m-spans", "merged", spanning()),
    ]


def pdf(case):
    """Draw fences independently of the semantic text in the table oracle."""
    xs = [case.x]
    for width in case.widths:
        xs.append(xs[-1] - width)
    ys = [166 + r * case.pitch for r in range(len(case.rows) + 1)]
    lines = [TextLine("רישום מצפה הגבעה", case.x, H - 101, size=14)]
    verticals, horizontals = set(), set()
    for r, row in enumerate(case.rows):
        col = 0
        for cell in row:
            right, left = xs[col], xs[col + cell.colspan]
            col += cell.colspan
            if cell.covered:
                continue
            top, bottom = ys[r], ys[r + cell.rowspan]
            verticals.update((x, H - top, x, H - bottom) for x in (left, right))
            horizontals.update((left, H-y, right, H-y) for y in (top, bottom))
            for i, text in enumerate(cell.text.splitlines()):
                y = H - top - 19 - 13*i
                if cell.kind == "label":
                    lines.append(TextLine(text, right - 10, y, size=11))
                else:
                    ink_width = sum(2.75 if ch == " " else 5.5 for ch in text)
                    lines.append(TextLine(text, right - 10 - ink_width, y, size=11,
                                          rtl=False, single_object=True))
    lines.append(TextLine("סוף הרישום", case.x, H-ys[-1]-52, size=12))
    fills = []
    if case.style == "shaded":
        # Full-width bands and column strokes. The only horizontal strokes are the outside borders.
        rules = sorted(verticals | {(xs[-1], H-y, xs[0], H-y) for y in (ys[0], ys[-1])})
        fills = [(xs[-1], H-ys[r+1], xs[0]-xs[-1], case.pitch) for r in range(0, len(case.rows), 2)]
    elif case.style in {"ruled", "merged"}:
        rules = sorted(verticals | horizontals)
    else:
        rules = []
    return make_pdf([PdfPage(width=W, height=H, lines=lines, rules=rules, fills=fills)])


def expected(case):
    return [[(c.text, c.colspan, c.rowspan, c.covered) for c in row] for row in case.rows]
