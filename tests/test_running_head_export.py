"""A reading copy may skip running heads. The record and default text always keep them."""

from copy import deepcopy
import unittest

import heocr
from heocr.contract import Block, Document, Line, Page
from heocr.pdf.document_roles import apply
from tests.synth.pdf import PdfPage, TextLine, make_pdf


def _scan():
    doc = Document("0" * 64, 0, "pdf", "pdf")
    for i in range(3):
        doc.pages.append(Page(i, 300, 500, "T5", "ocr"))
        lines = [Line("שער" if not i else "שירי העמק", [30, 10, 120, 21]),
                 Line("שירי העמק", [30, 80, 120, 91]),
                 Line("אור על המים", [30, 110, 120, 121]),
                 Line("1 הערה", [30, 445, 120, 456]),
                 Line("סוף", [30, 480, 120, 491])]
        doc.blocks.append(Block("text", "\n".join(line.text for line in lines), page=i, lines=lines,
                                bbox=[30, 10, 120, 491], source="ocr", ocr={"status": "unverified"}))
    apply(doc)
    return doc


class RunningHeadExportTest(unittest.TestCase):
    def test_only_the_marked_lines_leave_a_mixed_block(self):
        doc = _scan()
        body = "שירי העמק\nאור על המים\n1 הערה\nסוף"
        complete = "\f".join([f"שער\n{body}", *[f"שירי העמק\n{body}"] * 2]) + "\n"
        before = deepcopy(doc.to_dict()), doc.markdown
        self.assertEqual(doc.to_text(skip_running_heads=True), f"שער\n{body}\f{body}\f{body}\n")
        self.assertEqual(doc.text, complete)
        self.assertEqual(doc.to_text(), complete)
        self.assertEqual((doc.to_dict(), doc.markdown), before)

    def test_exact_copy_matches_but_a_duplicate_or_changed_line_stays(self):
        doc = _scan()
        doc._plain_blocks = deepcopy(doc._plain_blocks)
        self.assertEqual(doc.to_text(skip_running_heads=True).count("שירי העמק"), 3)
        head = next(b for b in doc.blocks if b.role == "header")
        doc.blocks.append(deepcopy(head))
        self.assertEqual(doc.to_text(skip_running_heads=True).count("שירי העמק"), 4)
        doc._plain_blocks[2].text += "!"
        self.assertEqual(doc.to_text(skip_running_heads=True), doc.text)

    def test_text_layer_head_and_its_folio_leave_the_reading_copy(self):
        pages = [PdfPage(lines=[TextLine(f"שירי העמק {n}", 520, 810), TextLine("הבית הראשון", 520, 720),
                                TextLine("הבית השני", 520, 695)]) for n in range(1, 4)]
        doc = heocr.extract(make_pdf(pages), ocr=False)
        self.assertIn("שירי העמק", doc.text)
        reading = doc.to_text(skip_running_heads=True)
        self.assertNotIn("שירי העמק", reading)
        self.assertEqual(reading.count("הבית הראשון"), 3)
        self.assertEqual(reading.count("הבית השני"), 3)
        self.assertEqual(reading.count("\f"), 2)

    def test_unmatched_or_labelled_header_stays_in_the_plain_view(self):
        doc = _scan()
        first, second = [b for b in doc.blocks if b.role == "header"]
        first.text += "!"
        second.label = "1."
        self.assertEqual(doc.to_text(skip_running_heads=True), doc.text)

    def test_untagged_headers_and_single_pages_stay_complete(self):
        doc = _scan()
        for header in doc.blocks:
            header.flags.clear()
        self.assertEqual(doc.to_text(skip_running_heads=True), doc.text)
        doc = _scan()
        doc.pages = doc.pages[1:2]
        doc.blocks = [b for b in doc.blocks if b.page == 1]
        doc._plain_blocks = doc._plain_blocks[1:2]
        self.assertEqual(doc.to_text(skip_running_heads=True), doc.text)
