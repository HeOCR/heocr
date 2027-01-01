"""A scan behind broken text can be tried twice. Only identical predictions carry over."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from heocr.contract import Document, Page
from heocr.ocr import crnn, pieces
from heocr.ocr.tesseract import OcrUnavailable, Tesseract
from heocr.pdf import reader


class LayerLinesTest(unittest.TestCase):
    def setUp(self):
        self.doc = Document("0" * 64, 0, "pdf", "magic")
        self.doc._default_model = True
        self.engine = Tesseract(["tesseract"], Path("."), "heb", 3, "local", "", {})
        self.engine.recognize_batch = Mock(side_effect=lambda images, dpi, psm: [["word"] for _ in images])
        self.a = Image.new("L", (30, 12), 255)
        self.b = self.a.copy()
        self.b.putpixel((3, 4), 0)

    def read(self, action, hidden=1.0):
        def page(doc, index, _, width, height, kind, *args):
            action(doc, kind)
            doc.pages.append(Page(index, width, height, kind, "ocr", flags=["ocr_short_for_ink"]))

        with patch.object(reader, "_ocr_page", side_effect=page):
            reader._ocr_over_layer(self.doc, 0, None, 200, 300, "T4", {"invisible_share": hidden, "image_coverage": 1.0},
                                   reader.PageText(), [])

    def test_both_layouts_run_and_each_page_starts_fresh(self):
        kinds = []

        def action(doc, kind):
            kinds.append(kind)
            batch = reader._PhotoBatches(self.engine, doc._layer_lines)
            result = batch.recognize_batch([self.a.copy()], 300, psm=7)
            self.assertEqual(result, [["word"]])
            result[0].clear()

        self.read(action)
        self.read(action)
        self.assertEqual(kinds, ["T5", "T4", "T5", "T4"])
        self.assertEqual(self.engine.recognize_batch.call_count, 2)
        self.assertIsNone(self.doc._layer_lines)

    def test_same_pixels_in_the_same_order_and_same_engine_settings(self):
        lines = reader._LayerLines()
        batch = reader._PhotoBatches(self.engine, lines)
        images = [self.a, self.b]
        batch.recognize_batch(images, 300, psm=7)
        lines.retry = True
        batch.recognize_batch(images, 300, psm=7)
        self.assertEqual(self.engine.recognize_batch.call_count, 1)
        batch.recognize_batch(images[::-1], 300, psm=7)
        batch.recognize_batch([self.a, self.a], 300, psm=7)
        batch.recognize_batch(images, 300, psm=13)
        batch.recognize_batch(images, 150, psm=7)
        self.engine.hebrew_page = True
        batch.recognize_batch(images, 300, psm=7)
        self.assertEqual(self.engine.recognize_batch.call_count, 6)

    def test_line_model_reuses_refusals_but_only_from_that_reader(self):
        model = object.__new__(crnn.CrnnReader)
        model.min_confidence = 0.9
        model.read_many = Mock(return_value=[None])
        self.doc._photo = True
        image = Image.new("L", (200, 100), 255)
        piece = pieces.Piece((80, 50), 100, 30, 0)

        def action(doc, kind):
            doc._crnn = model
            self.assertEqual(crnn.read_pieces(doc, image, [piece], [], 1), [])
            if kind == "T4":
                other = object.__new__(crnn.CrnnReader)
                other.min_confidence = model.min_confidence
                other.read_many = Mock(return_value=[None])
                doc._crnn = other
                crnn.read_pieces(doc, image, [piece], [], 1)
                other.read_many.assert_called_once()
            doc._crnn = None

        self.read(action)
        model.read_many.assert_called_once()

    def test_failure_is_retried_and_exceptions_release_the_page(self):
        self.engine.recognize_batch.side_effect = [OcrUnavailable("failed"), [["word"]]]

        def action(doc, kind):
            batch = reader._PhotoBatches(self.engine, doc._layer_lines)
            if kind == "T5":
                with self.assertRaises(OcrUnavailable):
                    batch.recognize_batch([self.a], 300, psm=7)
            else:
                self.assertEqual(batch.recognize_batch([self.a], 300, psm=7), [["word"]])
                raise RuntimeError("interrupted")

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.read(action)
        self.assertIsNone(self.doc._layer_lines)

    def test_visible_text_explicit_readers_deadlines_and_progress_opt_out(self):
        def no_store(doc, kind):
            self.assertIsNone(doc._layer_lines)

        self.read(no_store, hidden=0.0)
        for name, value in [("_default_model", False), ("_deadline", float("inf")), ("_progress", object()), ("_crnn", object())]:
            with self.subTest(name=name), patch.object(self.doc, name, value):
                self.read(no_store)
