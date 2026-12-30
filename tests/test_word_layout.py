"""Editable page layout in Word. All content is invented."""

import unittest

from defusedxml import ElementTree

import heocr
from heocr.contract import Block, Cell, Document
from heocr.docx.writer import parts

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def document(*blocks):
    return Document(sha256="0" * 64, size=1, format="pdf", format_evidence="test", blocks=list(blocks))


def xml(doc, name="document"):
    return ElementTree.fromstring(parts(doc)[f"word/{name}.xml"])


def read(doc):
    return heocr.extract(doc.to_docx(), ocr=False, convert=False)


class WordTables(unittest.TestCase):
    def test_rtl_widths_and_merged_rows(self):
        table = Block("table", direction="rtl", cells=[
            [Cell("שם", bbox=[150, 0, 200, 20]), Cell("כתובת", bbox=[0, 0, 150, 20])],
            [Cell("סיכום", colspan=2, bbox=[0, 20, 200, 40])],
        ])
        root = xml(document(table))
        widths = [int(c.get(W + "w")) for c in root.iter(W + "gridCol")]
        self.assertAlmostEqual(widths[1] / widths[0], 3, delta=.01)
        self.assertEqual([int(c.get(W + "w")) for c in root.iter(W + "tcW")], widths + [sum(widths)])
        self.assertIsNotNone(root.find(".//" + W + "bidiVisual"))
        self.assertEqual(next(root.iter(W + "gridSpan")).get(W + "val"), "2")

    def test_tiny_date_column_gets_room(self):
        doc = document(Block("table", cells=[[Cell("תיאור", bbox=[0, 0, 400, 30]),
                                              Cell("17.09.2031", bbox=[400, 0, 404, 30])]]))
        root = xml(doc)
        self.assertGreater(int(list(root.iter(W + "gridCol"))[1].get(W + "w")), 1300)
        self.assertEqual(len(list(root.iter(W + "noWrap"))), 1)
        self.assertEqual(read(doc).blocks[0].cells[0][1].text, "17.09.2031")

    def test_wide_table_has_its_own_section_and_type(self):
        doc = document(Block("text", "הקדמה", page=0),
                       Block("table", page=1, cells=[[Cell("12,345.67") for _ in range(18)]]),
                       Block("text", "המשך", page=2))
        root = xml(doc)
        self.assertEqual([s.get(W + "orient", "portrait") for s in root.iter(W + "pgSz")],
                         ["portrait", "landscape", "portrait"])
        self.assertFalse(list(root.iter(W + "pageBreakBefore")))
        for size in ("sz", "szCs"):
            self.assertEqual([s.get(W + "val") for s in root.iter(W + size)], ["14"] * 18)
        self.assertEqual([b.kind for b in read(doc).blocks], ["text", "table", "text"])

    def test_landscape_before_shrinking_and_no_empty_last_page(self):
        doc = document(Block("table", cells=[[Cell("231.50") for _ in range(12)]]))
        root = xml(doc)
        self.assertEqual([p.get(W + "orient") for p in root.iter(W + "pgSz")], ["landscape"])
        self.assertFalse(list(root.iter(W + "sz")))
