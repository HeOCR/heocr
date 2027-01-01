"""Invented ruled headings over numbers with wrapped row labels."""

import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf


def sheet(*, bottom=False, short_rule=False, omit=False, stray=False, codes=True):
    xs = [40, 85, 215, 265, 315, 365, 420, 550]
    rules = [(40, y, 550, y) for y in (760, 730, 455)]
    rules += [(x, 760, x, 730 if x in (265, 315, 365) else 455) for x in xs]
    if short_rule:
        rules.append((85, 640, 215, 640))
    lines = [TextLine(title, x + 4, 740, size=9, rtl=False)
             for x, title in zip(xs, ["ID", "Item", "East", "West", "North", "South", "Name"])]
    lines.extend(TextLine("דוגמה לתרגיל בחוג למלאכות יד וליצירה בבית הספר", 525, 805 - 14 * i, size=9) for i in range(3))
    for i in range(6):
        y = 718 - i * 45
        if codes:
            lines.append(TextLine(str(20 + i), 50, y, size=9, rtl=False))
        for j, part in enumerate(["item", "wrapped", "end"]):
            lines.append(TextLine(part + str(i), 90, y - 13 * j, size=9, rtl=False))
        base = y - (26 if bottom else 13)
        lines.append(TextLine("סדנה", 525, base, size=9))
        for col in range(4):
            if (col == 3 and i == 2) or (omit and col == 1 and i == 1):
                continue
            lines.append(TextLine(str(100 + i * 10 + col), xs[2 + col] + 8, base, size=9, rtl=False))
    if stray:
        lines.append(TextLine("note", 91, 460, size=9, rtl=False))
    return make_pdf([PdfPage(lines=lines, rules=rules)])


class WrappedNames(unittest.TestCase):
    def test_one_row_per_amount_line(self):
        for options in ({}, {"bottom": True, "short_rule": True}):
            with self.subTest(options=options):
                doc = heocr.extract(sheet(**options), ocr=False)
                self.assertEqual(heocr.validate(doc.to_dict()), [])
                (grid,) = [b for b in doc.blocks if b.kind == "table"]
                self.assertEqual(len(grid.cells), 7)
                for i, row in enumerate(grid.cells[1:]):
                    self.assertEqual([c.text for c in row[1:5]],
                                     ["" if j == 3 and i == 2 else str(100 + i * 10 + j) for j in reversed(range(4))])
                    self.assertEqual(row[5].text.split(), [s + str(i) for s in ("item", "wrapped", "end")])
                    self.assertEqual(row[6].text, str(20 + i))

    def test_no_guess_without_agreement_or_a_label_boundary(self):
        for options in ({"omit": True}, {"stray": True}, {"codes": False, "bottom": True}):
            with self.subTest(options=options):
                doc = heocr.extract(sheet(**options), ocr=False)
                self.assertFalse(any(b.cells and len(b.cells) == 7 for b in doc.blocks))

    def test_low_copy_of_a_letter_does_not_start_a_row(self):
        from heocr.pdf.lines import Atom
        from heocr.pdf.tables import _figure_groups

        def glyph(text, y):
            return Atom(text, 12, y, 17, y + 10, 10, 0)

        lines = [[glyph("בִ", 10)], [glyph("בִ", 16)], [glyph("ד", 30)]]
        self.assertEqual(_figure_groups(lines, [0, 2], 10, [0, 10, 20, 30, 40, 50]), [0, 2, 3])
        lines[1] = [glyph("7", 16)]
        self.assertEqual(_figure_groups(lines, [0, 2], 10, [0, 10, 20, 30, 40, 50]), [])
