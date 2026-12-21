import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf

XS = [100, 150, 200, 250, 300, 350]  # ruled columns, left to right
TOP, HEAD, BOTTOM = 760, 730, 560


def _page(rows, rule_rows=False):
    rules = [(x, BOTTOM, x, TOP) for x in XS] + [(XS[0], TOP, XS[-1], TOP), (XS[0], HEAD, XS[-1], HEAD), (XS[0], BOTTOM, XS[-1], BOTTOM)]
    if rule_rows:
        rules += [(XS[0], BOTTOM + 20 * k, XS[-1], BOTTOM + 20 * k) for k in range(1, 8)]
    lines = [TextLine(h, XS[i] + 6, 740, size=10, rtl=False) for i, h in enumerate(["aa", "bb", "cc", "dd", "ee"])]
    for r, row in enumerate(rows):
        for i, v in enumerate(row):
            lines.append(TextLine(v, XS[i] + 6, 705 - 20 * r, size=10, rtl=False))
    return make_pdf([PdfPage(lines=lines, rules=rules)])


class UnruledBodyTest(unittest.TestCase):
    def test_header_ruled_body_unruled_gives_one_row_per_line(self):
        rows = [[str(100 * r + c) for c in range(5)] for r in range(1, 8)]
        doc = heocr.extract(_page(rows), ocr=False)
        tables = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(len(tables), 1)
        body = [[c.text for c in row] for row in tables[0].cells if row and row[0].text.strip().isdigit()]
        self.assertEqual(body, [[str(100 * r + c) for c in range(5)] for r in range(1, 8)])
        self.assertIn("table_body_unruled", tables[0].flags)

    def test_a_table_with_row_rulings_is_unchanged(self):
        rows = [[str(100 * r + c) for c in range(5)] for r in range(1, 4)]
        doc = heocr.extract(_page(rows, rule_rows=True), ocr=False)
        tables = [b for b in doc.blocks if b.kind == "table"]
        self.assertTrue(tables)
        self.assertNotIn("table_body_unruled", tables[0].flags)


class TallCellTest(unittest.TestCase):
    def test_a_wrapped_cell_in_a_ruled_row_stays_one_cell(self):
        rules = [(x, BOTTOM, x, TOP) for x in XS[:4]] + [(XS[0], y, XS[3], y) for y in (TOP, HEAD, BOTTOM)]
        lines = [TextLine(h, XS[i] + 6, 740, size=10, rtl=False) for i, h in enumerate(["aa", "bb", "cc"])]
        lines.append(TextLine("note", XS[0] + 6, 705, size=10, rtl=False))
        lines += [TextLine(f"pa{k} pb{k}", XS[1] + 6, 705 - 12 * k, size=10, rtl=False) for k in range(6)]
        doc = heocr.extract(make_pdf([PdfPage(lines=lines, rules=rules)]), ocr=False)
        tables = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(len(tables), 1)
        self.assertNotIn("table_body_unruled", tables[0].flags)
        self.assertEqual(sum(1 for b in doc.blocks if b.kind == "table" for row in b.cells for c in row if "pa5" in c.text), 1)

    def test_side_by_side_wrapped_text_in_a_ruled_row_stays_in_the_table(self):
        rules = [(x, BOTTOM, x, TOP) for x in XS[:4]] + [(XS[0], y, XS[3], y) for y in (TOP, HEAD, BOTTOM)]
        lines = [TextLine(h, XS[i] + 6, 740, size=10, rtl=False) for i, h in enumerate(["aa", "bb", "cc"])]
        lines += [TextLine("pa pb", XS[c] + 6, 705 - 12 * k, size=10, rtl=False) for c in (0, 1) for k in range(6)]
        doc = heocr.extract(make_pdf([PdfPage(lines=lines, rules=rules)]), ocr=False)
        tables = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(len(tables), 1)
        self.assertNotIn("table_body_unruled", tables[0].flags)
