import unittest
from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile

from heocr.ocr import scan_sections
from tests.synth.scan_sections import section


class ScannedSectionTest(unittest.TestCase):
    def read(self, image, doc):
        plain = doc.text
        before = [line.to_dict() for b in doc.blocks for line in b.lines]
        scan_sections.collect(image, doc.blocks, 1)
        scan_sections.mark(doc)
        self.assertEqual(plain, doc.text)
        self.assertEqual(before, [line.to_dict() for b in doc.blocks for line in b.lines])

    def test_centered_opening_keeps_body_and_confidence(self):
        image, doc = section(joined=True)
        self.read(image, doc)
        title, body = doc.blocks
        self.assertEqual((title.kind, title.level, body.kind), ("heading", None, "text"))
        self.assertEqual((title.ocr["layout_words"], title.ocr["layout_confidence"]), (2, 85))
        self.assertEqual((body.ocr["layout_words"], body.ocr["layout_confidence"]), (1, 55))
        self.assertEqual(doc.pages[0].signals["ocr_underlined_headings"], 1)
        self.assertIn("ocr_underlined_heading", doc.pages[0].flags)
        self.assertIn("# הקמת הגינה", doc.markdown)
        with ZipFile(BytesIO(doc.to_docx())) as z:
            self.assertIn(b'val="Heading1"', z.read("word/document.xml"))

    def test_numbered_at_the_edge(self):
        for prefix in ("א.", "12)"):
            image, doc = section(prefix + " הקמת הגינה", left=610)
            doc.blocks[1].lines[0].bbox[2] -= 40
            doc.blocks[0].checks = {"number_readings": []}
            self.read(image, doc)
            self.assertEqual(doc.blocks[0].kind, "heading")
            self.assertEqual(doc.blocks[0].checks, {"number_readings": []})

    def test_lookalikes(self):
        for options in (dict(underline=False), dict(y=30), dict(y=1090), dict(left=610),
                        dict(title="2. קטיף פירות", left=610), dict(title="17"), dict(title="תאריך הגשה:"), dict(title="פתיחת הגינה הסתיימה."),
                        dict(title="1. 25.12.2025"), dict(title="1. טבלה חדשה"), dict(title="שם המבקש")):
            with self.subTest(options=options):
                image, doc = section(**options)
                self.read(image, doc)
                self.assertTrue(all(b.kind == "text" for b in doc.blocks))
                self.assertFalse(doc.pages[0].signals)

    def test_not_a_heading_inside_a_paragraph(self):
        image, doc = section()
        first = doc.blocks[0]
        line = replace(first.lines[0], bbox=[100, 213, 900, 236])
        doc.blocks.insert(0, replace(first, lines=[line]))
        self.read(image, doc)
        self.assertFalse(doc.pages[0].signals)

    def test_keep_margins_and_unassignable_evidence_intact(self):
        for field, value in (("role", "header"), ("role", "footer"), ("role", "footnote"),
                             ("checks", {"number_readings": [1]}), ("flags", ["ocr_form_entry"]),
                             ("ocr", {"engine": "crnn", "layout_words": 99})):
            with self.subTest(field=field, value=value):
                image, doc = section(joined=True)
                setattr(doc.blocks[0], field, value)
                self.read(image, doc)
                self.assertEqual(len(doc.blocks), 1)
                self.assertEqual(doc.blocks[0].kind, "text")

    def test_running_title_on_two_pages(self):
        image, doc = section()
        _, second = section()
        second.pages[0].index = 1
        for block in second.blocks:
            block.page = 1
        doc.pages.extend(second.pages)
        doc.page_count = 2
        doc.blocks.extend(second.blocks)
        self.read(image, doc)
        self.assertFalse(any(b.kind == "heading" for b in doc.blocks))

    def test_stacked_labels_and_solid_bars(self):
        from PIL import ImageDraw

        for stacked in (True, False):
            image, doc = section()
            if stacked:
                ImageDraw.Draw(image).line((250, 311, 750, 311), fill=0, width=2)
                doc.blocks[-1].lines[0].bbox = [250, 287, 750, 309]
            else:
                ImageDraw.Draw(image).rectangle((360, 246, 640, 264), fill=0)
            self.read(image, doc)
            self.assertFalse(doc.pages[0].signals)
