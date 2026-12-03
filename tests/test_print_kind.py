"""Regression tests for pixel-only document policy. No weights or OCR downloads."""
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

import heocr
from heocr.ocr import print_kind
from tests.test_models import FAKE


def page():
    image = Image.new("L", (260, 460), 255)
    draw = ImageDraw.Draw(image)
    for y in range(20, 431, 22):
        for x in range(30, 223, 9):
            draw.rectangle((x, y, x + 4, y + 7), fill=30)
    return image


def predict(*choices):
    import numpy as np

    stream = iter(choices)
    def fake(cuts):
        result = np.zeros((len(cuts), 3))
        for n, index in enumerate(next(stream)):
            result[n, index] = 1.
        return result
    return fake


class PrintKindTest(unittest.TestCase):
    def test_body_crop_leaves_letters_when_it_removes_page_rules(self):
        import numpy as np

        image = page()
        draw = ImageDraw.Draw(image)
        draw.line((18, 37, 244, 37), fill=10, width=2)
        draw.line((243, 9, 243, 447), fill=10, width=2)
        layout_ink = np.asarray(image) < 120
        repaired = print_kind._without_rules(layout_ink)
        self.assertFalse(repaired[37].any())
        self.assertFalse(repaired[:, 243].any())
        self.assertTrue(repaired[23, 32])
        strips = print_kind.crops(image, body_only=True)
        self.assertGreaterEqual(len(strips), print_kind.MIN_CROPS)
        self.assertTrue(all(len(strip.info['line_slots']) in (3, 4) for strip in strips))

    def test_projection_produces_multiple_disjoint_strips(self):
        strips = print_kind.crops(page())
        self.assertGreaterEqual(len(strips), print_kind.MIN_CROPS)
        import numpy as np
        rows = np.flatnonzero((np.asarray(strips[0]) < 128).any(axis=1))
        bands = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
        self.assertTrue(all(45 <= len(band) <= 51 for band in bands))
        self.assertEqual(print_kind.tensor(strips).shape, (len(strips), 1, print_kind.HEIGHT, print_kind.WIDTH))

    def test_one_disagreeing_strip_or_page_keeps_modern(self):
        for votes in ([[1, 0, 1]], [[1, 1, 1], [2, 2, 2]]):
            with self.subTest(votes=votes), patch.object(print_kind, "crops", return_value=[page()] * 3):
                domain, reason, _, _ = print_kind.decide([page()] * len(votes), predict(*votes))
                self.assertEqual((domain, reason), ("modern-documents", "uncertain_or_mixed"))

    def test_sparse_or_unsure_second_page_vetoes_switch(self):
        token = [page()] * 3
        with patch.object(print_kind, "crops", side_effect=[token, []]):
            domain, reason, _, _ = print_kind.decide([page(), page()], predict([1, 1, 1]))
            self.assertEqual((domain, reason), ("modern-documents", "too_few_strips"))

    def test_long_document_can_abstain_on_one_page(self):
        clean, mixed = [1] * 5, [0] * 5
        with patch.object(print_kind, "crops", return_value=[page()] * 5):
            domain, reason, _, _ = print_kind.decide([page()] * 5, predict(clean, clean, mixed, clean, clean))
            self.assertEqual((domain, reason), ("pointed", "visual_agreement"))
            domain, reason, _, _ = print_kind.decide([page()] * 5, predict(clean, mixed, mixed, clean, clean))
            self.assertEqual((domain, reason), ("modern-documents", "uncertain_or_mixed"))

    def test_tiff_uses_one_decision_before_any_read(self):
        output = BytesIO()
        pages = [page(), page()]
        pages[0].save(output, format="TIFF", save_all=True, append_images=pages[1:])
        with (patch.object(print_kind, "crops", return_value=[page()] * 3),
              patch.object(print_kind, "predictor", return_value=predict([1, 1, 1], [1, 1, 1])),
              patch("heocr.models.resolve", return_value=Path("model")),
              patch("heocr.pdf.reader._ocr_page") as read):
            result = heocr.extract(output.getvalue(), tesseract=FAKE, ocr_print_classifier="example.onnx",
                                   ocr_print_classifier_sha256="a" * 64)
        self.assertEqual(read.call_count, 2)
        self.assertEqual(result.options["ocr"]["print_route"]["sampled_pages"], [0, 1])
        self.assertEqual(result.options["ocr"]["model_route"]["model"], "heocr_pointed")
        self.assertEqual(result.options["ocr"]["model_route"]["mode"], "visual")

    def test_missing_classifier_retains_modern_without_leaking_path(self):
        output = BytesIO()
        page().save(output, format="PNG")
        with patch("heocr.pdf.reader._ocr_page"):
            result = heocr.extract(output.getvalue(), tesseract=FAKE, ocr_print_classifier="secret-local.onnx",
                                   ocr_print_classifier_sha256="a" * 64)
        self.assertEqual(result.options["ocr"]["print_route"]["reason"], "classifier_unavailable")
        self.assertEqual(result.options["ocr"]["model_route"]["model"], "heocr_modern_measured")
        self.assertNotIn("secret-local", result.to_json())
