"""The XLSX copy views keep the position following a bounded native merge."""

import unittest
from unittest import mock

import heocr
from heocr import office_switches
from tests.synth.xlsx import Sheet, Workbook, c, row


def book(merges, **options):
    return Workbook(sheets=[Sheet("עננים", merges=merges, **options, rows=[
        row(2, [c("B2", inline="אביב"), c("E2", inline="סתיו")]),
        row(5, [c("B5", inline="פרח"), c("E5", inline="עלה")]),
    ])]).build()


class SheetCopyTests(unittest.TestCase):
    def test_restore_only_axes_inside_the_merge(self):
        data = book(["B2:D3"])
        with mock.patch.object(office_switches, "SHEET_COPY", False):
            old = heocr.extract(data)
            self.assertIn("אביב | סתיו", old.text)
        doc = heocr.extract(data)
        self.assertIn("אביב |  |  | סתיו", doc.text)
        self.assertIn("פרח |  |  | עלה", doc.text)
        self.assertIn("| אביב |  |  | סתיו |", doc.markdown)
        self.assertIn("|  |  |  |  |", doc.markdown)
        self.assertEqual(doc.markdown, heocr.extract(data, xlsx_merge_spans=True).markdown)
        self.assertEqual(doc.to_json(), old.to_json())
        self.assertEqual(doc.to_xlsx(), old.to_xlsx())
        self.assertEqual(doc.to_docx(), old.to_docx())
        block = next(b for b in doc.blocks if b.kind == "table")
        self.assertEqual(len(block.cells), 2)
        self.assertEqual(len(block.cells[0]), 2)
        block.cells[0][1].text = "חורף"
        self.assertIn("אביב |  |  | חורף", doc.text)
        self.assertIn("| אביב |  |  | חורף |", doc.markdown)

    def test_do_not_expand_across_hidden_positions(self):
        for options in ({"hidden_cols": [(3, 3)]}, {"state": "hidden"}):
            with self.subTest(options=options):
                data = book(["B2:D3"], **options)
                with mock.patch.object(office_switches, "SHEET_COPY", False):
                    old = heocr.extract(data)
                new = heocr.extract(data)
                self.assertEqual((new.text, new.markdown), (old.text, old.markdown))

    def test_do_not_expand_a_sparse_template_or_an_empty_anchor(self):
        for merges in ([], ["B2:B200"], ["B2:XFD2"], ["C2:D2"], ["B2:XFD1048576"]):
            with self.subTest(merges=merges):
                data = book(merges)
                with mock.patch.object(office_switches, "SHEET_COPY", False):
                    old = heocr.extract(data)
                new = heocr.extract(data)
                self.assertEqual((new.text, new.markdown), (old.text, old.markdown))
