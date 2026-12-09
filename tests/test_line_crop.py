"""Single-line routing on invented rasters with synthetic OCR results."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import heocr
from PIL import Image, ImageDraw

from heocr.cli import main
from heocr.ocr import routes
from heocr.ocr.line_crop import _keep_inline_codes, text_band
from heocr.ocr.regions import has_ink
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord


def picture(kind="line"):
    image = Image.new("L", (144, 32), "white")
    draw = ImageDraw.Draw(image)
    if kind == "rule":
        draw.line((3, 17, 141, 17), fill=0, width=2)
    elif kind in ("line", "two"):
        for x in (28, 38, 48, 68, 78, 90):
            draw.line((x, 8, x + 3, 14), fill=0, width=2)
            if kind == "two":
                draw.line((x, 23, x + 3, 29), fill=0, width=2)
    return image


def encoded(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", dpi=(150, 150))
    return buffer.getvalue()


def result(text, confidence):
    words = [OcrWord(token, [28, 15, 70, 28], confidence) for token in text.split()]
    return OcrResult([OcrLine(text, [28, 15, 70, 28], [confidence] * len(words), words=words)])


def engines(readings, missing=()):
    instances = {}

    def find(_command=None, *, model=None, lang="heb", psm=3):
        if model in missing:
            raise OcrUnavailable("model is not installed")
        key = model or lang
        if key not in instances:
            engine = instances[key] = Mock(lang=key, psm=psm, route=None, failures=0)
            engine.version = "fixture Tesseract"
            engine.models = {}
            engine.provenance.return_value = {"tesseract:psm": str(psm)}
            engine.recognize.side_effect = lambda image, dpi, psm=None: readings.get((key, psm), OcrResult([]))
        return instances[key]

    return instances, patch("heocr.ocr.tesseract.Tesseract.find", side_effect=find)


def aged(rows, noise=30):
    """Rows of ink strokes on speckled grey paper: short line images of one, two or three lines."""
    import random

    from PIL import ImageFilter

    rng = random.Random(3)
    image = Image.new("L", (720, 40 + 36 * rows), "white")
    draw = ImageDraw.Draw(image)
    for row in range(rows):
        x, y = 30, 20 + 36 * row
        while x < 660:
            width = rng.randint(30, 90)
            for stroke in range(x, x + width, 6):
                draw.rectangle((stroke, y + rng.randint(0, 6), stroke + 2, y + 22 - rng.randint(0, 6)), fill=0)
            x += width + 18
    image = image.filter(ImageFilter.GaussianBlur(.6))
    pixels = image.load()
    for y in range(image.height):
        for x in range(image.width):
            pixels[x, y] = max(0, min(255, int(pixels[x, y] * .75 + 45 + rng.randint(-noise, noise))))
    return image


class LineCropTest(unittest.TestCase):
    def test_confident_inline_code_keeps_its_punctuation_and_figures(self):
        raw = "הדוגמה היא QA(BOX-6110, LAB) היום"
        revised = "הדוגמה היא (QABOX-611O, LAB) היום"
        first = result(raw, 95).lines[0]
        self.assertEqual(_keep_inline_codes(first, revised), raw)
        self.assertEqual(_keep_inline_codes(first, revised.replace("611O", "6310")),
                         revised.replace("611O", "6310"))
        self.assertEqual(_keep_inline_codes(first, revised.replace("היום", "מחר")),
                         revised.replace("היום", "מחר"))
        changed_sign = revised.replace("BOX-", "BOX+")
        self.assertEqual(_keep_inline_codes(first, changed_sign), changed_sign)
        self.assertEqual(_keep_inline_codes(result(raw, 75).lines[0], revised), revised)

    def test_single_band_and_reject_multiline_blank_and_rule(self):
        self.assertIsNotNone(text_band(picture()))
        for kind in ("two", "blank", "rule"):
            with self.subTest(kind=kind):
                self.assertIsNone(text_band(picture(kind)))
        self.assertIsNone(text_band(Image.new("L", (32, 144), "white")))

    def test_speckled_paper_does_not_join_stacked_lines_into_one_band(self):
        self.assertIsNotNone(text_band(aged(1)))
        for rows in (2, 3):
            with self.subTest(rows=rows):
                self.assertIsNone(text_band(aged(rows)))

    def test_the_stacked_lines_test_stands_only_when_page_ocr_finds_two_lines(self):
        from types import SimpleNamespace

        from heocr.ocr import line_crop

        two = OcrResult([*result("שורה ראשונה", 90).lines, *result("שורה שנייה", 90).lines])
        image = aged(2)
        self.assertIsNone(text_band(image))                        # the stacked-lines test fires on this image
        band = text_band(image, veto=False)
        self.assertIsNotNone(band)
        for page, expected in ((result("שנינו", 90), band), (two, None), (OcrResult([]), band)):
            with self.subTest(lines=len(page.lines)):
                doc = SimpleNamespace(_ocr_settings={"model": "auto"}, components={"heocr": "x"}, flags=["kept"], options={},
                                      _ocr_engine=None, _ocr_error=None, _ocr_engines={}, _deadline=None)
                engine = Mock(failures=0)
                engine.recognize.return_value = page

                def find(d):                                           # as engine_for: caches the engine, records it once
                    d._ocr_engine = engine
                    d._ocr_engines["m"] = engine
                    d.components["tesseract:psm"] = "3"
                    d.flags.append("ocr_model_routed")
                    d._ocr_settings["model"] = "m"
                    engine.failures += 1
                    return engine

                with patch.object(line_crop, "engine_for", side_effect=find):
                    self.assertEqual(line_crop.line_band(doc, image, 2.0), expected)
                self.assertEqual(engine.recognize.call_args.kwargs["psm"], 3)
                # the test leaves no trace: the reading that follows finds, records and routes its engine as without it
                self.assertEqual((doc.components, doc.flags, doc._ocr_settings, doc._ocr_engine, doc._ocr_engines),
                                 ({"heocr": "x"}, ["kept"], {"model": "auto"}, None, {}))

        cached = Mock(failures=2)                                      # an engine found before the test keeps its count
        cached.recognize.return_value = two
        doc = SimpleNamespace(_ocr_settings={"model": "m"}, components={}, flags=[], options={}, _ocr_engine=cached,
                              _ocr_error=None, _ocr_engines={"m": cached}, _deadline=None)

        def again(d):
            d._ocr_engine.failures += 1
            return d._ocr_engine

        with patch.object(line_crop, "engine_for", side_effect=again):
            self.assertIsNone(line_crop.line_band(doc, image, 2.0))
        self.assertEqual((cached.failures, doc._ocr_engine, doc._ocr_engines), (2, cached, {"m": cached}))

    def test_a_band_without_stacked_lines_needs_no_page_ocr(self):
        from heocr.ocr import line_crop

        with patch.object(line_crop, "engine_for") as find:
            self.assertEqual(line_crop.line_band(Mock(), aged(1), 2.0), text_band(aged(1)))
            self.assertIsNone(line_crop.line_band(Mock(), picture("blank"), 2.0))
        find.assert_not_called()

    def test_ruled_band_with_blank_margins_is_not_a_line_crop(self):
        image = Image.new("L", (480, 140), "white")
        draw = ImageDraw.Draw(image)
        for x in range(104, 350, 24):
            draw.rectangle((x, 51, x + 24, 86), outline=0, width=2)
            draw.line((x + 9, 61, x + 12, 74), fill=0, width=2)
        self.assertIsNone(text_band(image))

    def test_default_and_explicit_auto_choose_old_print_on_a_short_line(self):
        old, modern = (routes.model_for(k) for k in ("old-print", routes.DEFAULT_DOMAIN))
        inputs = {(old, 7): result("שנינו", 97), (modern, 7): result("שנינו", 48)}
        for options in ({}, {"ocr_model": "auto"}):
            with self.subTest(options=options):
                instances, mocked = engines(inputs)
                with mocked:
                    doc = heocr.extract(encoded(picture()), ocr_line_reader=False, **options)
                self.assertEqual(doc.text.strip(), "שנינו")
                self.assertEqual(doc.unread, [])
                block, = doc.blocks
                page, = doc.pages
                route = doc.options["ocr"]["model_route"]
                self.assertEqual((route["scope"], route["model"]), ("line_crop", old))
                self.assertEqual(block.ocr["model_route"]["model"], old)
                self.assertEqual(block.ocr["psm"], 7)
                self.assertEqual(page.signals["ocr_line_crop_psm"], 7)
                # The winner's probe output is the reading. No second call
                # or page-segmentation pass on the same input.
                instances[old].recognize.assert_called_once()
                self.assertLessEqual(block.bbox[2], page.width)
                self.assertLessEqual(block.bbox[3], page.height)
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_sparse_text_clears_the_line_check_before_the_page_ink_threshold(self):
        image = Image.new("L", (115, 20), "white")
        draw = ImageDraw.Draw(image)
        for x in (24, 35, 47, 57):
            draw.line((x, 7, x + 3, 12), fill=0)
        self.assertFalse(has_ink(image))
        modern = routes.model_for(routes.DEFAULT_DOMAIN)
        _, mocked = engines({(modern, 7): result("פרק", 92)})
        with mocked:
            doc = heocr.extract(encoded(image), ocr_line_reader=False)
        self.assertEqual(doc.text.strip(), "פרק")
        self.assertEqual(doc.unread, [])
        self.assertIn("ocr_line_crop", doc.pages[0].flags)

    def test_padding_and_magnification_respect_the_render_budget(self):
        image = picture()
        max_pixels = image.width * image.height
        modern = routes.model_for(routes.DEFAULT_DOMAIN)
        instances, mocked = engines({(modern, 7): result("פרק", 92)})
        with mocked, patch("heocr.ocr.line_crop.MAX_RENDER_PIXELS", max_pixels):
            doc = heocr.extract(encoded(image), ocr_line_reader=False)
        recognized, = instances[modern].recognize.call_args.args
        self.assertLessEqual(recognized.width * recognized.height, max_pixels)
        self.assertEqual(doc.text.strip(), "פרק")

    def test_near_ties_keep_the_default_model(self):
        modern, literature, old = (routes.model_for(domain) for domain in routes.SCAN_DOMAINS)
        _, mocked = engines({(modern, 7): result("טקסט", 91), (literature, 7): result("טקסט", 94),
                            (old, 7): result("טקסט", 94.1)})
        with mocked:
            doc = heocr.extract(encoded(picture()), ocr_line_reader=False)
        route = doc.options["ocr"]["model_route"]
        self.assertEqual((route["domain"], route["reason"]), (routes.DEFAULT_DOMAIN, "line_crop_probe_close"))

    def test_missing_models_and_explicit_model(self):
        old, modern = (routes.model_for(k) for k in ("old-print", routes.DEFAULT_DOMAIN))
        inputs = {(modern, 7): result("דוגמה", 88), (old, 7): result("דוגמה אחרת", 99)}
        instances, mocked = engines(inputs, missing=(old,))
        with mocked:
            doc = heocr.extract(encoded(picture()), ocr_line_reader=False)
        route = doc.options["ocr"]["model_route"]
        self.assertEqual(route["model"], modern)
        self.assertIn("old-print", route["probe_unavailable"])
        self.assertEqual(doc.text.strip(), "דוגמה")
        instances, mocked = engines(inputs)
        with mocked, patch("heocr.ocr._released_model_missing", return_value=False):
            fixed = heocr.extract(encoded(picture()), ocr_model="modern-documents", ocr_line_reader=False)
        self.assertEqual(set(instances), {modern})
        self.assertEqual(fixed.options["ocr"]["model_route"]["mode"], "fixed")
        self.assertEqual(fixed.text.strip(), "דוגמה")

    def test_raw_line_retry_and_nonempty_ink_with_no_reading(self):
        modern = routes.model_for(routes.DEFAULT_DOMAIN)
        instances, mocked = engines({(modern, 13): result("דין", 80)})
        with mocked:
            doc = heocr.extract(encoded(picture()), ocr_line_reader=False)
        self.assertEqual(doc.text.strip(), "דין")
        self.assertEqual(doc.pages[0].signals["ocr_line_crop_psm"], 13)
        self.assertEqual([call.kwargs["psm"] for call in instances[modern].recognize.call_args_list], [7, 13])

        # An empty single-line reading falls back to the page reader, which reports the page unread.
        _, mocked = engines({})
        with mocked:
            unread = heocr.extract(encoded(picture()), ocr_line_reader=False)
        item, = unread.unread
        self.assertEqual((item.scope, item.reason), ("page", "ocr_found_no_text"))
        self.assertTrue(unread.pages[0].signals["ocr_line_crop_page_fallback"])
        self.assertNotIn("ocr_line_crop", unread.pages[0].signals)
        self.assertEqual(heocr.validate(unread.to_dict()), [])

    def test_cli_reports_empty_line_image_unread_and_keeps_blank_images_empty(self):
        _, mocked = engines({})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "line.png"
            path.write_bytes(encoded(picture()))
            stdout, stderr = io.StringIO(), io.StringIO()
            with mocked, redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(main([str(path), "--format", "json"]), 0)
            record = json.loads(stdout.getvalue())
            self.assertEqual(record["unread"][0]["scope"], "page")
            self.assertIn("ocr_found_no_text", stderr.getvalue())
        _, mocked = engines({})
        with mocked as factory:
            blank = heocr.extract(encoded(picture("blank")))
        factory.assert_not_called()
        self.assertEqual(blank.pages[0].page_class, "empty")
        self.assertFalse(blank.text.strip())
