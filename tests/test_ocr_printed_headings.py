"""Heading structure on scans, independent of installed recognizers."""

from dataclasses import replace
import io
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import heocr
from heocr.contract import validate
from tests.synth.printed_headings import BODY, TITLE, block as make_block, scan


def extract(page, blocks, **options):
    def reader(data, doc):
        doc.pages.append(page)
        if blocks[-1].page == 1:
            doc.pages.append(replace(page, index=1, signals={}, flags=[]))
        doc.blocks.extend(blocks)

    with patch("heocr.api._readers", return_value={"pdf": reader}):
        return heocr.extract(b"%PDF-1.7\n", **options)


class PrintedHeadings(unittest.TestCase):
    def test_split_before_marking_without_changing_the_reading(self):
        page, blocks = scan()
        original = blocks[0]
        doc = extract(page, blocks)
        self.assertEqual([b.kind for b in doc.blocks], ["heading", "text"])
        title, body = doc.blocks
        self.assertEqual((title.text, title.level, title.role), (TITLE, 1, "body"))
        self.assertEqual(body.text, "\n".join(BODY))
        self.assertEqual(title.lines + body.lines, original.lines)
        self.assertEqual(title.bbox, original.lines[0].bbox)
        self.assertEqual(body.bbox, [130, 105, 470, 147])
        self.assertEqual(title.ocr["layout_words"], len(TITLE.split()))
        self.assertEqual(title.ocr["layout_words"] + body.ocr["layout_words"], original.ocr["layout_words"])
        self.assertIn("ocr_heading_split", title.flags)
        self.assertIn("ocr_heading_split", body.flags)
        self.assertNotIn("ocr_printed_heading", body.flags)
        self.assertIn("ocr_printed_heading", title.flags)
        self.assertIn("ocr_printed_heading", page.flags)
        self.assertEqual(page.signals["ocr_printed_headings"], 1)
        self.assertEqual(validate(doc.to_dict()), [])
        self.assertIn("\n# " + TITLE + "\n\n", doc.markdown)
        with ZipFile(io.BytesIO(doc.to_docx())) as package:
            self.assertIn(b'w:val="Heading1"', package.read("word/document.xml"))
        self.assertEqual(extract(*scan(), join_paragraphs=False).text, original.text + "\n")

    def test_oversized_title_over_a_column(self):
        page, blocks = scan(separate=True)
        page.flags.append("text_may_be_vector_paths")
        blocks[0].bbox = blocks[0].lines[0].bbox = [70, 80, 300, 100]
        doc = extract(page, blocks)
        self.assertEqual([b.kind for b in doc.blocks], ["heading", "text"])
        self.assertIn("text_may_be_vector_paths", page.flags)
        self.assertIs(doc.blocks[1], blocks[1])

    def test_no_change_on_a_neighbouring_page(self):
        page, blocks = scan()
        _, other = scan(title="זו שורה שמסתיימת בנקודה.")
        other[0].page = 1
        old = other[0].to_dict(2)
        doc = extract(page, blocks + other)
        self.assertEqual(doc.to_dict()["blocks"][2:], [old])
        self.assertEqual(doc.text, blocks[0].text + "\f" + other[0].text + "\n")

    def test_ordinary_print_over_small_notes(self):
        page, blocks = scan(separate=True)
        above = [replace(blocks[1].lines[0], bbox=[35, y, 565, y + 20]) for y in (80, 110, 140, 170)]
        for block in blocks:
            for line in block.lines:
                line.bbox[1] += 140
                line.bbox[3] += 140
        doc = extract(page, [make_block(above), *(make_block(b.lines) for b in blocks)])
        self.assertEqual([b.kind for b in doc.blocks], ["text"] * 3)

    def test_body_and_other_roles_stay_unchanged(self):
        for case in ("sentence", "caption", "same size", "tall box", "margin", "side", "field", "checks",
                     "footer", "table", "text layer", "turned", "wrong order", "different page"):
            with self.subTest(case=case):
                page, blocks = scan(title={"sentence": "הצמחים לאורך הנחל.", "caption": "תרשים 1 זרימת המים"}.get(case, TITLE))
                block = blocks[0]
                line = block.lines[0]
                if case == "same size":
                    line.bbox[1] = 90
                elif case == "tall box":
                    line.bbox[0] = 280
                elif case == "margin":
                    line.bbox[1:4:2] = [5, 25]
                elif case == "side":
                    line.bbox = [0, 80, 135, 100]
                elif case == "field":
                    block.flags.append("ocr_form_entry")
                elif case == "checks":
                    block.checks = {"numbers": 1}
                elif case == "footer":
                    block.role = "footer"
                elif case == "table":
                    block.kind = "table"
                elif case == "text layer":
                    block.source = "text_layer"
                elif case == "turned":
                    page.signals["ocr_page_turn_degrees"] = 90
                elif case == "wrong order":
                    block.lines[2].bbox[1] = 50
                elif case == "different page":
                    page, blocks = scan(separate=True)
                    blocks[1].page = 1
                original = [b.to_dict(i) for i, b in enumerate(blocks)]
                doc = extract(page, blocks, document_roles=False)
                self.assertEqual(doc.to_dict()["blocks"], original)
                self.assertNotIn("ocr_printed_heading", page.flags)
                self.assertNotIn("ocr_printed_headings", page.signals)
