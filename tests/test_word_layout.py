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


class WordMargins(unittest.TestCase):
    def test_fields_keep_source_start_and_do_not_repeat_on_overflow(self):
        doc = document(*(b for i in range(3) for b in (
            Block("text", f"עמוד תוכן {i}", page=i),
            Block("text", f"כותרת {i}", role="header", page=i),
            Block("text", str(37 + i), role="footer", page=i))))
        root = xml(doc)
        self.assertEqual([n.get(W + "start") for n in root.iter(W + "pgNumType")], ["37", "38", "39"])
        self.assertEqual([n.get(W + "type") for n in root.iter(W + "footerReference")], ["first"] * 3)
        self.assertEqual(len(list(root.iter(W + "titlePg"))), 3)
        self.assertEqual(sum(s.count('w:instr=" PAGE "') for s in parts(doc).values()), 3)
        self.assertNotIn("כותרות", parts(doc)["word/document.xml"])
        back = read(doc)
        for role in ("header", "footer"):
            self.assertEqual([b.text for b in back.blocks if b.role == role],
                             [b.text for b in doc.blocks if b.role == role])

    def test_unverified_numbers_are_literal_and_missing_pages_do_not_inherit(self):
        for numbers in (["6"], ["07", "08"], ["5", "8"], ["2", "2"], ["1", None, "3"]):
            with self.subTest(numbers=numbers):
                doc = document(*(Block("text", "גוף", page=i) for i in range(len(numbers))))
                doc.blocks.extend(Block("text", n, role="footer", page=i) for i, n in enumerate(numbers) if n)
                self.assertNotIn("fldSimple", "".join(parts(doc).values()))
                self.assertEqual([b.text for b in read(doc).blocks if b.role == "footer"], [n for n in numbers if n])
                self.assertFalse(list(xml(doc).iter(W + "pageBreakBefore")))

    def test_unassigned_and_orphaned_headers_stay_at_end(self):
        doc = document(Block("text", "גוף", page=0), Block("text", "כללי", role="header"),
                       Block("text", "ללא עמוד", role="footer", page=9))
        self.assertFalse(list(xml(doc).iter(W + "headerReference")))
        self.assertIn("כללי", read(doc).text)
        self.assertIn("ללא עמוד", read(doc).text)

    def test_orphan_number_does_not_force_another_section(self):
        doc = document(Block("text", "גוף", page=0), Block("text", "שם", role="header", page=0),
                       Block("text", "72", role="footer"))
        self.assertEqual(len(list(xml(doc).iter(W + "sectPr"))), 1)
        self.assertFalse(list(xml(doc).iter(W + "pageBreakBefore")))
        self.assertIn("72", read(doc).text)

    def test_landscape_only_gets_its_own_footer(self):
        doc = document(Block("table", cells=[[Cell("דוגמה") for _ in range(14)]], page=0),
                       Block("text", "גוף", page=1), Block("text", "בודד", role="footer", page=0))
        first, second = xml(doc).iter(W + "sectPr")
        self.assertIsNotNone(first.find(W + "footerReference"))
        self.assertIsNone(second.find(W + "titlePg"))
        self.assertEqual(read(doc).text.count("בודד"), 1)
