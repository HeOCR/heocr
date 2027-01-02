"""Plain-text columns beside a merged heading in a ruled PDF table. Invented text only."""

import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf


class TextMergedCellsTest(unittest.TestCase):
    def test_a_heading_after_a_merged_one_stays_over_its_column(self):
        xs, ys = (100, 200, 300, 400, 500), (700, 670, 640, 610)
        rules = [(xs[0], y, xs[-1], y) for y in ys]
        rules += [(x, a, x, b) for x in xs for a, b in zip(ys, ys[1:]) if (x, a) != (300, 700)]
        rows = [(680, [(490, "סעיף"), (390, "הוצאות"), (190, "הערות")]),
                (650, [(490, "שם"), (350, "2023"), (250, "2024")]),
                (620, [(490, "גינון"), (350, "120"), (250, "130"), (190, "שולם")])]
        lines = [TextLine(text, x, y, rtl=not text.isdigit()) for y, cells in rows for x, text in cells]
        doc = heocr.extract(make_pdf([PdfPage(lines=lines, rules=rules)]), ocr=False)
        (table,) = doc.blocks
        self.assertEqual([c.colspan for c in table.cells[0]], [1, 2, 1])
        self.assertEqual(doc.text, "סעיף | הוצאות |  | הערות\nשם | 2023 | 2024 | \nגינון | 120 | 130 | שולם\n")


if __name__ == "__main__":
    unittest.main()
