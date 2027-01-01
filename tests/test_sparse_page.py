"""A short, doubtful OCR result can still be a real page number."""

import io
import unittest
from unittest.mock import patch

from PIL import Image

import heocr
from heocr.contract import Block, Cell, Document, Page, Unread
from heocr.ocr import sparse


def piece(text="9", score=80, page=0):
    return Block("text", text, source="ocr", page=page, bbox=[10, 10, 15, 20],
                 ocr={"engine": "crnn", "layout_engine": "tesseract", "layout_confidence": score})


def scan(index=0):
    return Page(index, 200, 400, "T5", "ocr", coverage={"status": "ocr"})


class SparsePage(unittest.TestCase):
    def test_keep_the_folio_even_with_repairs_off(self):
        image = io.BytesIO()
        Image.new("L", (100, 100), 255).save(image, "PNG")
        folio = piece()
        before = folio.to_dict(0)

        def scripted(body, doc):
            doc.pages.append(scan())
            doc.blocks.append(folio)

        with patch("heocr.images.read_image", scripted):
            doc = heocr.extract(image.getvalue(), repairs=False)
        self.assertEqual(doc.text.strip(), "9")
        self.assertEqual(doc.blocks[0].to_dict(0), before)
        self.assertEqual(doc.pages[0].flags, ["ocr_possible_noise"])
        self.assertEqual(doc.pages[0].coverage["status"], "partial")
        self.assertEqual([(u.scope, u.page, u.reason) for u in doc.unread], [("page", 0, "ocr_possible_noise")])

    def test_pages_are_independent_and_other_warnings_stay(self):
        first, second = scan(), scan(1)
        second.flags.append("ocr_short_for_ink")
        second.coverage = {"status": "partial", "ink_outside_ocr_share": 0.8}
        speck = Block("text", ".", source="ocr", page=1, ocr={"engine": "tesseract", "mean_confidence": 0})
        doc = Document("x", 0, "pdf", "", pages=[first, second], blocks=[piece("אגדה"), speck, piece("ב", 30, 1)],
                       unread=[Unread(scope="page", page=1, reason="ocr_short_for_ink")])
        sparse.warn(doc)
        sparse.warn(doc)
        self.assertEqual(first.flags, [])
        self.assertEqual([(u.page, u.reason) for u in doc.unread], [(1, "ocr_short_for_ink"), (1, "ocr_possible_noise")])
        self.assertEqual(second.coverage["ink_outside_ocr_share"], 0.8)

    def test_the_whole_reading_must_be_short_and_uncertain(self):
        for blocks in ([], [piece(" ")], [piece("אבג")], [piece("אב 1"), piece("12")], [piece("." * 17)],
                       [piece(), piece(score=85)], [piece(score=None)], [piece(), Block("text", "א", page=0, source="pdf")],
                       [piece(), Block("table", page=0, source="ocr", cells=[[Cell("ב")]])],
                       [Block("text", "א", page=0, source="ocr", ocr={"engine": "crnn", "mean_confidence": 2})],
                       [Block("text", "א", page=0, source="ocr", ocr={"engine": "other", "mean_confidence": 2})]):
            with self.subTest(blocks=blocks):
                doc = Document("x", 0, "pdf", "", pages=[scan()], blocks=blocks)
                sparse.warn(doc)
                self.assertEqual(doc.unread, [])
                self.assertEqual(doc.pages[0].flags, [])

    def test_not_a_whole_page_of_print_ocr(self):
        for page in (Page(0, 1, 1, "T3", "ocr"), Page(0, 1, 1, "T5", "handwriting")):
            doc = Document("x", 0, "pdf", "", pages=[page], blocks=[piece()])
            sparse.warn(doc)
            self.assertFalse(doc.unread)
