"""The default manuscript page route: bundled segmenter, guarded mode, no weights needed beyond the wheel's own file."""

from __future__ import annotations

import io
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

import heocr
from heocr import handwriting_page as hp
from heocr.contract import Page


def blank_png() -> bytes:
    buffer = io.BytesIO()
    image = Image.new("L", (640, 480), 255)
    draw = ImageDraw.Draw(image)
    for y in range(60, 420, 40):
        draw.line([(40, y), (200, y + 9), (360, y - 7), (600, y + 5)], fill=0, width=4)
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class ManuscriptDefaultTest(unittest.TestCase):
    def test_segmenter_is_a_pinned_download_outside_the_wheel(self):
        from heocr import models

        model = models.HANDWRITING_SEGMENTER
        self.assertFalse(model.bundled)
        self.assertEqual((model.licence, model.suffix), ("Apache-2.0", ".safetensors"))
        self.assertEqual(model.public_id, "heocr-seg-handwriting-v1")
        self.assertIs(models.other_files()[model.name], model)

    def test_config_is_guarded_and_needs_kraken(self):
        with patch("importlib.util.find_spec", return_value=object()):
            config = hp.manuscript_config()
            nc = hp.manuscript_config(True)
        from heocr.models import HANDWRITING_SEGMENTER

        self.assertEqual((config.segmenter, config.mode, config.segmenter_sha256),
                         ("kraken-own", "guarded", HANDWRITING_SEGMENTER.sha256))
        self.assertEqual(Path(config.segmenter_model).name, hp.SEGMENTER_FILE)
        self.assertIsNone(config.reader_nc)
        self.assertTrue(nc.reader_nc)
        with patch("importlib.util.find_spec", return_value=None):
            self.assertIsNone(hp.manuscript_config())

    def test_extract_routes_through_the_manuscript_reader_and_restores_the_page_reader(self):
        seen = {}

        def gate(doc, image, signals):
            seen["gate"] = doc._hw_page_auto
            signals["hw_page_auto"] = {"gate": 3.0, "threshold": 2.0, "handwritten": True, "routed": False}
            return True

        def capture(doc, index, page, w, h, kind, signals, text, flags, *args, **kwargs):
            doc.pages.append(Page(index, w, h, kind, "ocr", signals, {"status": "ocr"}, flags))

        def reconsider(doc, image, scale, first, before, chars):
            seen["reconsider"] = doc._hw_page_auto

        with patch("importlib.util.find_spec", return_value=object()), \
                patch("heocr.handwriting_page.gate", side_effect=gate), \
                patch("heocr.handwriting_page.reconsider", side_effect=reconsider), \
                patch("heocr.pdf.reader._ocr_page_print", side_effect=capture):
            doc = heocr.extract(blank_png())
        self.assertIsNotNone(doc._hw_manuscript)
        self.assertIs(seen["gate"], doc._hw_manuscript)
        self.assertIs(seen["reconsider"], doc._hw_manuscript)
        self.assertIsNot(doc._hw_page_auto, doc._hw_manuscript)
        from heocr.models import HANDWRITING_SEGMENTER

        self.assertEqual(doc.options["handwriting_manuscript"]["segmenter_sha256"], f"sha256:{HANDWRITING_SEGMENTER.sha256}")
        page = doc.pages[-1]
        self.assertEqual(page.signals["hw_page_manuscript"]["gate"], 3.0)

    def test_without_kraken_nothing_changes(self):
        with patch("importlib.util.find_spec", return_value=None):
            doc = heocr.extract(blank_png())
        self.assertIsNone(doc._hw_manuscript)
        self.assertNotIn("handwriting_manuscript", doc.options)

    def test_explicit_page_route_disables_the_default(self):
        config = hp.HandwritingPageConfig("ruled")
        with patch("importlib.util.find_spec", return_value=object()):
            doc = heocr.extract(blank_png(), handwriting=config)
        self.assertIsNone(doc._hw_manuscript)


    def test_offline_mode_and_a_time_limit_never_download(self):
        from heocr import models

        doc = type("Doc", (), {"_deadline": None})()
        error = models.ModelError("not downloaded")
        with patch("heocr.models.locate", side_effect=error), patch("heocr.models.download") as download:
            with patch.dict("os.environ", {"HF_HUB_OFFLINE": "1"}), self.assertRaises(models.ModelError):
                hp._fetch_segmenter(doc)
            doc._deadline = 5.0
            with patch.dict("os.environ", {"HF_HUB_OFFLINE": "0"}), self.assertRaises(models.ModelError):
                hp._fetch_segmenter(doc)
            download.assert_not_called()
            doc._deadline = None
            with patch.dict("os.environ", {"HF_HUB_OFFLINE": "0"}):
                hp._fetch_segmenter(doc)
            download.assert_called_once_with("heocr-seg-handwriting-v1", timeout=20)


if __name__ == "__main__":
    unittest.main()