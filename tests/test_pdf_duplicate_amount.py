"""A ruled native PDF with a second, invisible copy of an amount."""
import unittest

import heocr
from tests.synth.pdf import TextLine, make_pdf
from tests.test_pdf_tables import YS, table_page, tables_of


def sample(shown, copy, *, row=1, offset=7, hidden=True):
    page = table_page([["", "סעיף", "שם"], ["", "מוצר", "רשימה"], ["", "סיכום", "נתונים"]])
    for x, text in ((140, shown), (140 + offset, copy)):
        page.lines.append(TextLine(text, x, YS[row] - 20, rtl=False, single_object=True))
    data = make_pdf([page])
    # Change only the final text object's render mode, preserving the xref offsets.
    head, op, tail = data.rpartition(b"BT 0 Tr ")
    assert op
    return head + b"BT 3 Tr " + tail if hidden else data


def read(data, repairs=True):
    doc = heocr.extract(data, ocr=False, repairs=repairs)
    (table,) = tables_of(doc)
    return table, [row[-1] for row in table.cells]


class DuplicateAmountTest(unittest.TestCase):
    def test_keep_one_amount_and_record_the_mixed_reading(self):
        for value in ("8,631", "(7,465)", "(357)"):
            with self.subTest(value=value):
                data = sample(value, value)
                _, raw = read(data, repairs=False)
                self.assertNotEqual(raw[1].text, value)
                table, cells = read(data)
                self.assertEqual(cells[1].text, value)
                self.assertEqual(cells[1].readings[0]["text"], raw[1].text)
                self.assertIn("pdf_cell_duplicate_amount", [r["rule"] for r in table.repairs])

    def test_no_choice_between_different_readings_or_unrelated_objects(self):
        for other in ("8,632", "(8,631)", "8631", "8.631"):
            with self.subTest(other=other):
                data = sample("8,631", other)
                table, cells = read(data)
                self.assertNotIn("pdf_cell_duplicate_amount", [r["rule"] for r in table.repairs])
                self.assertNotIn(cells[1].text, ("8,631", other))
        for value, kw in (("8,631", {"row": 0}), ("8,631", {"row": 2}),
                          ("8,631", {"offset": 45}), ("8,631", {"hidden": False}),
                          ("1 2,345", {}), ("126", {}), ("03214", {}), ("2032", {}), ("18/5", {})):
            with self.subTest(value=value, kw=kw):
                data = sample(value, value, **kw)
                self.assertEqual([c.text for c in read(data)[1]], [c.text for c in read(data, False)[1]])
