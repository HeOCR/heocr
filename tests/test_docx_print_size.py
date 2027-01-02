"""Editable Word styles for invented OCR pages."""

import unittest

from defusedxml import ElementTree

from heocr.contract import Block, Cell, Line, Page
from heocr.docx.print_size import measure
from heocr.docx.writer import parts
from tests.test_docx_writer import W, _doc

SENTENCE = "בבוקר יצאנו לטייל בין העצים שבחצר הגדולה והמשכנו אל הנהר"


def scan(*sizes, count=12):
    doc = _doc(page_count=len(sizes))
    for i, (width, height, distance) in enumerate(sizes):
        doc.pages.append(Page(i, 600, 800, "T5", "ocr"))
        lines = []
        for j in range(count):
            y = 50 + j * distance
            lines.append(Line(SENTENCE, [560 - width * len(SENTENCE), y, 560, y + height]))
        doc.blocks.append(Block("text", text="\n".join(line.text for line in lines), source="ocr", page=i, lines=lines, ocr={"status": "unverified"}))
    return doc


def xml(doc, name="document"):
    return ElementTree.fromstring(parts(doc)["word/" + name + ".xml"])


class PrintSizeTest(unittest.TestCase):
    def test_measured_style_and_margins(self):
        doc = scan((5.25, 10, 13.5))
        before = doc.to_json(), doc.markdown, doc.text
        style = xml(doc, "styles").find(f"{W}style[@{W}styleId='ScanBody']")
        for name in ("sz", "szCs"):
            self.assertEqual(style.find(f"{W}rPr/{W}{name}").get(W + "val"), "21")
        spacing = style.find(f"{W}pPr/{W}spacing")
        self.assertEqual((spacing.get(W + "line"), spacing.get(W + "lineRule")), ("270", "atLeast"))
        body = xml(doc)
        margin = body.find(f".//{W}pgMar")
        self.assertEqual([margin.get(W + edge) for edge in ("top", "right", "left")], ["1000", "800", "1440"])
        self.assertEqual(len(list(body.iter(W + "br"))), 11)
        self.assertIsNone(body.find(f".//{W}txbxContent"))
        self.assertIsNotNone(body.find(f".//{W}bidi"))
        self.assertEqual(before, (doc.to_json(), doc.markdown, doc.text))
        self.assertEqual(doc.to_docx(), doc.to_docx())

    def test_typical_size_and_a_sustained_change(self):
        doc = scan((3, 6, 8), (3.2, 6, 8.5), (9, 17, 22))
        layout = measure(doc)
        self.assertEqual(layout.pages[0], layout.pages[1])
        self.assertNotEqual(layout.pages[1], layout.pages[2])
        self.assertEqual(sorted(s.size for s in layout.styles.values()), [16, 32])
        self.assertEqual(len(list(xml(doc).iter(W + "pageBreakBefore"))), 2)

    def test_fit_tall_source_to_output_sheet(self):
        doc = scan((7.75, 14, 19), (7.75, 14, 19))
        doc.pages[0].height = 842
        doc.pages[1].height = 962
        for sparse in (False, True):
            if sparse:
                doc.blocks[1].lines = doc.blocks[1].lines[:2]
            layout = measure(doc)
            first, tall = (layout.styles[layout.pages[i]] for i in range(2))
            self.assertEqual((first.size, first.leading), (31, 320))
            self.assertEqual((tall.size, tall.leading), (27, 280))
            self.assertEqual(xml(doc).find(f".//{W}pgSz").get(W + "h"), "16838")
        doc.pages[1].height = 2400
        layout = measure(doc)
        self.assertEqual(layout.styles[layout.pages[1]].size, 16)

    def test_small_scan_on_a4_has_room_for_readable_type(self):
        doc = scan((3, 6, 8), count=40)
        doc.pages[0].width, doc.pages[0].height = 260, 400
        for line in doc.blocks[0].lines:
            line.bbox[0] -= 320
            line.bbox[2] -= 320
        before = doc.to_json(), doc.markdown, doc.text
        layout = measure(doc)
        style = layout.styles[layout.pages[0]]
        self.assertEqual((style.size, style.leading), (24, 300))
        self.assertEqual(xml(doc).find(f".//{W}pgSz").get(W + "h"), "16838")
        self.assertEqual(before, (doc.to_json(), doc.markdown, doc.text))

        # A table can occupy the rest of the sheet.
        doc.blocks.append(Block("table", cells=[[Cell("42")]], page=0))
        layout = measure(doc)
        self.assertEqual(layout.styles[layout.pages[0]].size, 16)

    def test_dense_small_scan_keeps_its_measured_size(self):
        doc = scan((3, 6, 7), count=68)
        doc.pages[0].width, doc.pages[0].height = 330, 540
        for line in doc.blocks[0].lines:
            line.bbox[0] -= 260
            line.bbox[2] -= 260
        layout = measure(doc)
        self.assertEqual(layout.styles[layout.pages[0]].size, 16)

    def test_most_ink_outside_the_reading(self):
        doc = scan((4.75, 9, 11))
        doc.pages[0].flags.append("ocr_short_for_ink")
        doc.pages[0].coverage["ink_outside_ocr_share"] = .6
        self.assertIsNone(measure(doc))
        self.assertNotIn("ScanBody", parts(doc)["word/styles.xml"])
        doc.pages[0].coverage["ink_outside_ocr_share"] = .2
        self.assertIsNotNone(measure(doc))

    def test_outliers_and_vowels(self):
        doc = scan((5, 10, 14))
        before = measure(doc).styles
        lines = doc.blocks[0].lines
        for line in lines:
            line.text = line.text.replace("ב", "בּ")
        lines[0].bbox[3] += 14
        self.assertEqual(measure(doc).styles, before)

    def test_unreliable_measurements_use_the_existing_writer(self):
        for case in ("sparse", "native", "turned", "columns", "unsteady"):
            doc = scan((5, 10, 14), count=4 if case == "sparse" else 12)
            page = doc.pages[0]
            if case == "native":
                page.route = "text_layer"
            if case == "turned":
                page.flags.append("ocr_page_turned")
            for i, line in enumerate(doc.blocks[0].lines):
                if case == "columns" and i % 2:
                    line.bbox[0:3:2] = [10, 210]
                if case == "unsteady":
                    line.bbox[1] = 50 + i // 2 * 36 + (i % 2) * 9
                    line.bbox[3] = line.bbox[1] + 9
            with self.subTest(case=case):
                self.assertIsNone(measure(doc))
                self.assertNotIn("ScanBody", parts(doc)["word/styles.xml"])

    def test_measurement_never_repartitions_the_reading_view(self):
        from unittest.mock import patch
        doc = scan((5, 10, 13))
        lines = doc.blocks[0].lines
        lines[2].text = "סעיף 18 " + SENTENCE
        lines[3].text = SENTENCE + "."
        lines[5].bbox[0] -= 40
        lines[5].text = "שורה קצרה"
        doc.blocks[0].text = "\n".join(line.text for line in lines)
        for join in (True, False):
            doc._join_paragraphs = join
            def structure():
                return [[(el.tag, el.text) for el in p.iter() if el.tag in (W + "t", W + "br")]
                        for p in xml(doc).iter(W + "p")]
            with patch("heocr.docx.writer.measure", return_value=None):
                before = structure()
            self.assertEqual(structure(), before)

    def test_header_table_and_headings_are_not_body_text(self):
        doc = scan((5, 10, 14))
        doc.blocks.extend([Block("heading", "טיול ביער", source="ocr", level=2, page=0),
                           Block("table", cells=[[Cell("123")]], page=0),
                           Block("text", "סוף", source="ocr", role="footer", page=0)])
        root = xml(doc)
        styles = [s.get(W + "val") for s in root.iter(W + "pStyle")]
        self.assertEqual(styles.count("ScanBody"), 1)
        self.assertIn("Heading2", styles)
        self.assertNotIn("ScanBody", ElementTree.tostring(root.find(f".//{W}tbl"), encoding="unicode"))
