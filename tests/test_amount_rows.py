"""Native RTL ledger rows with varying gaps between printed amounts."""
import unittest
from io import BytesIO
from xml.etree import ElementTree
from zipfile import ZipFile

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf


def ledger(*, count=6, shift=0, mark="", gap=70):
    lines = [TextLine("תקציב המחלקה", 530, 755)]
    for i in range(count):
        y = 690 - i * 18
        lines.append(TextLine(f"{i + 10} ציוד משרדי", 535, y))
        amounts = ("11,520", "11,205,000", "12,150") if i % 2 else ("11,205,000", "9,000", "12,150")
        for j, amount in enumerate(amounts):
            if j == 2:
                amount = mark + amount
            x = 350 - j * gap + (shift if j == 2 and i == 1 else 0)
            if mark == "-" and j == 2:
                lines.append(TextLine(amount, x - 6 * len(amount), y, rtl=False))
            else:
                lines.append(TextLine(amount, x, y))
    lines.append(TextLine("דברי הסבר", 530, 535))
    return heocr.extract(make_pdf([PdfPage(lines=lines)]), ocr=False)


class AmountRowsTest(unittest.TestCase):
    def test_wide_amounts_do_not_hide_account_rows(self):
        doc = ledger()
        tables = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(len(tables), 1)
        table = tables[0]
        self.assertIn("aligned_amount_rows", table.flags)
        self.assertEqual(len(table.cells), 6)
        for i, row in enumerate(table.cells):
            amounts = ["11,520", "11,205,000", "12,150"] if i % 2 else ["11,205,000", "9,000", "12,150"]
            self.assertEqual([c.text for c in row], [f"{i + 10} ציוד משרדי", *amounts])
        self.assertEqual(doc.text.count("תקציב המחלקה"), 1)
        self.assertEqual(doc.text.count("דברי הסבר"), 1)
        with ZipFile(BytesIO(doc.to_xlsx())) as z:
            sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
        self.assertEqual(sheet.find(".//{*}c[@r='B1']/{*}v").text, "11205000")

    def test_printed_negative_amount_reaches_excel_with_its_sign(self):
        doc = ledger(mark="-")
        table, = [b for b in doc.blocks if "aligned_amount_rows" in b.flags]
        self.assertTrue(all(row[-1].text == "-12,150" for row in table.cells))
        with ZipFile(BytesIO(doc.to_xlsx())) as z:
            sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
        self.assertEqual(sheet.find(".//{*}c[@r='D1']/{*}v").text, "-12150")

    def test_ambiguous_or_already_tabular_rows_are_left_alone(self):
        for options in (dict(count=2), dict(shift=-8), dict(mark="ח "), dict(mark="ז "), dict(gap=90)):
            with self.subTest(**options):
                doc = ledger(**options)
                self.assertFalse(any("aligned_amount_rows" in b.flags for b in doc.blocks))
                self.assertIn("12,150", doc.text)
                if "mark" in options:
                    self.assertEqual(doc.text.split().count(options["mark"].strip()), 6)

    def test_row_with_an_ambiguous_gap_is_not_reassigned(self):
        doc = ledger(shift=9)
        self.assertEqual(doc.text.count("11 ציוד משרדי"), 1)
        for table in (b for b in doc.blocks if "aligned_amount_rows" in b.flags):
            self.assertFalse(any(r[0].text == "11 ציוד משרדי" for r in table.cells))
