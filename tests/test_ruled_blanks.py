"""Invented scans. No PDF, font or OCR program is needed."""
from io import BytesIO
import unittest
from xml.etree import ElementTree
from zipfile import ZipFile

from PIL import Image, ImageDraw

from heocr.contract import Block, Document, Line
from heocr.pdf.ruled_blanks import locate


def scan(*labels):
    image = Image.new("L", (600, 360), 255)
    lines = [Line(t, [440, 60 + 70 * i, 560, 84 + 70 * i]) for i, t in enumerate(labels)]
    block = Block("text", "\n".join(labels), page=0, source="ocr", lines=lines)
    doc = Document("a" * 64, 1, "pdf", "magic", blocks=[block], _join_paragraphs=True)
    return image, ImageDraw.Draw(image), doc


def word(doc):
    with ZipFile(BytesIO(doc.to_docx())) as z:
        root = ElementTree.fromstring(z.read("word/document.xml"))
    return "".join(t.text or "" for t in root.iterfind(".//{*}t"))


class RuledBlanks(unittest.TestCase):
    def test_slots_survive_reflow_only_in_word(self):
        image, pen, doc = scan("טופס הרשמה", "שם:", "עיר:", "ללא קו:")
        pen.line((105, 153, 430, 157), fill=40, width=2)
        pen.line((155, 224, 430, 224), fill=90, width=3)
        before = doc.text, doc.markdown, doc.to_forms()
        self.assertNotIn("___", word(doc))
        locate(doc, doc.blocks, image, 1)
        for joined in (True, False):
            doc._join_paragraphs = joined
            text = word(doc)
            self.assertIn("שם: __________", text)
            self.assertIn("עיר: __________", text)
            self.assertEqual(text.count("__________"), 2)
            self.assertNotIn("ללא קו: _", text)
        doc._join_paragraphs = True
        self.assertEqual(before, (doc.text, doc.markdown, doc.to_forms()))
        self.assertEqual(doc.blocks[0].lines[1].flags, ["ocr_ruled_blank"])

    def test_mark_leaves_the_reading_alone(self):
        for stroke in ((210, 80, 222, 65), (100, 61, 108, 75), (414, 63, 425, 80)):
            with self.subTest(stroke=stroke):
                image, pen, doc = scan("תאריך:")
                pen.line((100, 84, 430, 84), fill=20, width=2)
                pen.line(stroke, fill=195, width=2)
                before = doc.to_docx()
                locate(doc, doc.blocks, image, 1)
                self.assertEqual(before, doc.to_docx())
                self.assertFalse(doc.blocks[0].lines[0].flags)

    def test_lists_grids_heading_squares_and_contents(self):
        for example in ("list_item", "table", "heading", "dots", "border", "title", "square", "far", "native"):
            with self.subTest(example=example):
                image, pen, doc = scan("מבוא:" if example == "title" else "שם:")
                block = doc.blocks[0]
                if example in ("list_item", "table", "heading"):
                    block.kind = example
                if example == "native":
                    block.source = "text_layer"
                if example == "dots":
                    for x in range(110, 430, 6):
                        pen.rectangle((x, 83, x + 2, 85), fill=0)
                elif example == "square":
                    pen.rectangle((410, 64, 430, 84), outline=0)
                else:
                    pen.line((100, 84, 365 if example == "far" else 430, 84), fill=0)
                    if example == "border":
                        pen.line((100, 84, 100, 130), fill=0)
                locate(doc, doc.blocks, image, 1)
                self.assertFalse(block.lines[0].flags)

    def test_stale_geometry_does_not_add_a_blank(self):
        image, pen, doc = scan("טלפון:")
        pen.line((100, 84, 430, 84), fill=0)
        locate(doc, doc.blocks, image, 1)
        self.assertIn("טלפון: ___", word(doc))
        doc.blocks[0].text += " 123"
        self.assertNotIn("___", word(doc))
