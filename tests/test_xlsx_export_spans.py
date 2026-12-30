from io import BytesIO
import unittest
from xml.etree import ElementTree
from zipfile import ZipFile

import heocr
from tests.synth.merged_sheet import workbook


def exported(doc):
    with ZipFile(BytesIO(doc.to_xlsx())) as book:
        root = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
    refs = [e.get("ref") for e in root.findall(".//{*}mergeCell")]
    values = {e.get("r"): "".join(e.itertext()) for e in root.findall(".//{*}c")}
    return refs, values


class ExportSpans(unittest.TestCase):
    def test_merge_axes_only_in_workbook(self):
        for rtl in (True, False):
            with self.subTest(rtl=rtl):
                doc = heocr.extract(workbook(rtl=rtl))
                table = next(b for b in doc.blocks if b.cells)
                self.assertEqual(len(table.cells), 2)
                self.assertEqual(table.cells[0][0].colspan, 2)
                before = (doc.to_json(), doc.text, doc.markdown, doc.tables_csv(), doc.to_docx())
                refs, values = exported(doc)
                self.assertEqual(refs, ["A1:C2", "D1:F1"])
                self.assertEqual(values, {"A1": "מחסן", "D1": "עלות", "A3": "ארגזים", "C3": "14", "D3": "72", "G3": "27"})
                self.assertEqual(exported(doc), exported(heocr.extract(workbook(rtl=rtl), xlsx_merge_spans=True)))
                self.assertEqual(before, (doc.to_json(), doc.text, doc.markdown, doc.tables_csv(), doc.to_docx()))

    def test_uses_current_cell_text_and_keeps_gaps_between_merges_compact(self):
        doc = heocr.extract(workbook(("A1:B1", "D1:D2")))
        table = next(b for b in doc.blocks if b.cells)
        table.cells[-1][-1].text = "updated"
        refs, values = exported(doc)
        self.assertEqual(refs, ["A1:B1", "D1:D2"])
        self.assertEqual(values["E3"], "updated")
        self.assertNotIn("G3", values)

    def test_ordinary_sparse_table_stays_compact(self):
        refs, values = exported(heocr.extract(workbook(())))
        self.assertFalse(refs)
        self.assertEqual(list(values), ["A1", "C1", "A2", "B2", "C2", "D2"])

    def test_overlapping_and_oversized_ranges_do_not_expand(self):
        for refs in (("A1:E2", "D1:G1"), ("A1:XFD1",)):
            with self.subTest(refs=refs):
                _, values = exported(heocr.extract(workbook(refs)))
                self.assertIn("A2", values)
                self.assertNotIn("A3", values)
