"""Single-line routing on invented rasters with synthetic OCR results."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import heocr
from PIL import Image, ImageDraw, ImageFilter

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


def speckled(rows):
    """Rows of thick ink strokes on paper strewn with dark specks dense enough to fill the space between lines."""
    import random

    rng = random.Random(5)
    image = Image.new("L", (720, 40 + 40 * rows), 235)
    draw = ImageDraw.Draw(image)
    for row in range(rows):
        x, y = 30, 20 + 40 * row
        while x < 660:
            width = rng.randint(30, 90)
            for stroke in range(x, x + width, 16):
                draw.rectangle((stroke, y + rng.randint(0, 4), stroke + 6, y + 22 - rng.randint(0, 4)), fill=20)
            x += width + 18
    pixels = image.load()
    for _ in range(image.width * image.height // 3):
        pixels[rng.randrange(image.width), rng.randrange(image.height)] = 40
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

    def test_a_neighbour_lines_cut_edge_does_not_make_two_lines(self):
        # 0.4.9: a line cropped from a page keeps the cut-off points or descenders of the line above it
        def cropped(edge_rows, edge_strokes, bottom=False):
            image = Image.new("L", (300, 60), "white")
            draw = ImageDraw.Draw(image)
            top = 0 if bottom else edge_rows + 4
            for x in range(20, 280, 14):
                draw.rectangle((x, top, x + 7, top + 18), fill=0)  # the line itself: 19 rows
            strip = (top + 23, top + 22 + edge_rows) if bottom else (0, edge_rows - 1)
            for x in range(20, 20 + 14 * edge_strokes, 14):
                draw.rectangle((x, strip[0], x + 3, strip[1]), fill=0)  # a strip at the edge
            return image.crop((0, 0, 300, top + 23 + edge_rows) if bottom else (0, 0, 300, top + 19))
        band = text_band(cropped(8, 18))                          # under half the height, under a fifth of the ink
        self.assertIsNotNone(band)
        self.assertGreater(band[1], 8)                           # the band stops short of the neighbour's strip
        # 12-10: a strip up to nine tenths of the line's height, under 0.40 of the ink, is a cut edge too
        band = text_band(cropped(15, 18, bottom=True))
        self.assertIsNotNone(band)
        self.assertLess(band[3], 23)
        self.assertIsNone(text_band(cropped(19, 18)))            # a second line as tall as the first still counts
        self.assertIsNone(text_band(cropped(15, 19 * 2)))        # ... and so does a shorter one with as much ink
        self.assertIsNone(text_band(picture("two")))             # lines with a margin above them are both lines

    def test_aged_paper_does_not_join_two_lines_into_one_band(self):
        # 0.4.9: a stain between two faded lines fills the whitespace between them (the band of the line-crop route)
        def aged(lines):
            width, height = 420, 40 + 26 * lines
            paper = Image.linear_gradient("L").resize((width, height)).point(lambda v: 225 - v // 6)
            draw = ImageDraw.Draw(paper)
            for row in range(lines):
                top = 20 + 26 * row
                for x in range(20, 400, 15):
                    draw.rectangle((x, top, x + 8, top + 17), fill=90)  # faded strokes
            if lines == 2:
                draw.rectangle((0, 38, width, 45), fill=170)  # the stain between the lines
            return paper.filter(ImageFilter.GaussianBlur(2))
        self.assertIsNone(text_band(aged(2), veto=False))
        self.assertIsNotNone(text_band(aged(1), veto=False))     # one line on the same paper is still one band

    def test_speckled_paper_does_not_join_stacked_lines_into_one_band(self):
        self.assertIsNotNone(text_band(aged(1)))
        for rows in (2, 3):
            with self.subTest(rows=rows):
                self.assertIsNone(text_band(aged(rows)))

    def test_lines_on_heavily_speckled_paper_are_not_one_line(self):
        from heocr.ocr import line_crop

        for rows in (2, 3):
            with self.subTest(rows=rows):
                image = speckled(rows)
                with patch.object(line_crop, "_lines_under_speckle", return_value=False):
                    self.assertIsNotNone(text_band(image, veto=False))  # without the check, the speckle joins the lines
                self.assertTrue(line_crop._lines_under_speckle(image))
                self.assertIsNone(line_crop.line_band(Mock(), image, 2.0))
        for image in (speckled(1), aged(1), picture()):
            self.assertFalse(line_crop._lines_under_speckle(image))
            self.assertIsNotNone(line_crop.line_band(Mock(), image, 2.0))

    def test_the_line_band_is_the_band_of_048_and_needs_no_page_ocr(self):
        from heocr.ocr import line_crop

        image = aged(2)
        self.assertIsNone(text_band(image))                        # the stacked-lines test would fire on this image
        with patch.object(line_crop, "engine_for") as find:
            self.assertEqual(line_crop.line_band(Mock(), image, 2.0), text_band(image, veto=False))
            self.assertEqual(line_crop.line_band(Mock(), aged(1), 2.0), text_band(aged(1)))
            self.assertIsNone(line_crop.line_band(Mock(), picture("blank"), 2.0))
        find.assert_not_called()

    def test_a_ruling_is_a_thin_solid_run_not_a_dense_row_of_text(self):
        import numpy as np

        from heocr.ocr.line_crop import _ruling

        width = 100
        rule = np.zeros(60, dtype=int)
        rule[20:30] = 40                                           # a line of text
        rule[45] = 98                                              # a rule standing alone below it
        self.assertTrue(_ruling(rule, width))
        over_text = np.full(60, 40)
        over_text[29:31] = 95                                      # a rule drawn through text: it still stands out
        self.assertTrue(_ruling(over_text, width))
        dense = np.array([70, 74, 78, 82, 86, 82, 78, 74, 70] * 5)   # dense text on textured paper: rows rise gradually
        self.assertFalse(_ruling(dense, width))
        thick = np.zeros(60, dtype=int)
        thick[10:40] = 90                                          # a solid block, not a thin run
        self.assertFalse(_ruling(thick, width))

    def test_ruled_band_with_blank_margins_is_not_a_line_crop(self):
        image = Image.new("L", (480, 140), "white")
        draw = ImageDraw.Draw(image)
        for x in range(104, 350, 24):
            draw.rectangle((x, 51, x + 24, 86), outline=0, width=2)
            draw.line((x + 9, 61, x + 12, 74), fill=0, width=2)
        self.assertIsNone(text_band(image))

    def test_the_default_reads_a_short_line_with_the_modern_model_alone(self):
        # Since 0.4.14 rc2 (restricted-eval#3342): read with the other kinds, handwritten lines lost characters.
        old, modern = (routes.model_for(k) for k in ("old-print", routes.DEFAULT_DOMAIN))
        instances, mocked = engines({(old, 7): result("שנינו", 97), (modern, 7): result("שנינו", 48)})
        with mocked:
            doc = heocr.extract(encoded(picture()), ocr_line_reader=False, handwriting_lines=False)
        route = doc.options["ocr"]["model_route"]
        self.assertEqual((route["scope"], route["model"]), ("line_crop", modern))
        self.assertEqual(route["probe_skipped"], [d for d in routes.candidates() if d != routes.DEFAULT_DOMAIN])
        self.assertNotIn(old, instances)
        self.assertEqual(doc.text.strip(), "שנינו")
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_the_line_kind_gate_lets_a_line_the_handwriting_reader_doubts_be_read_with_every_kind(self):
        from heocr.ocr import handwriting_lines

        old, modern = (routes.model_for(k) for k in ("old-print", routes.DEFAULT_DOMAIN))
        inputs = {(old, 7): result("שנינו", 97), (modern, 7): result("שנינו", 48)}
        for gate, confidence, expected in ((float("inf"), 0.99, old), (float("-inf"), 0.1, modern),
                                           (0.6, 0.3, old), (0.6, 0.9, modern)):
            with self.subTest(gate=gate, confidence=confidence):
                _, mocked = engines(inputs)
                reader = SimpleNamespace(read=lambda image, c=confidence: ("טקסט", c))
                with mocked, patch.object(handwriting_lines, "LINE_KIND_GATE", gate), \
                        patch.object(handwriting_lines, "_reader", return_value=reader):
                    doc = heocr.extract(encoded(picture()), ocr_line_reader=False)
                self.assertEqual(doc.options["ocr"]["model_route"]["model"], expected)

    def test_explicit_auto_chooses_old_print_on_a_short_line(self):
        old, modern = (routes.model_for(k) for k in ("old-print", routes.DEFAULT_DOMAIN))
        inputs = {(old, 7): result("שנינו", 97), (modern, 7): result("שנינו", 48)}
        for options in ({"ocr_model": "auto"},):
            with self.subTest(options=options):
                instances, mocked = engines(inputs)
                with mocked:
                    doc = heocr.extract(encoded(picture()), ocr_line_reader=False, **options, handwriting_lines=False)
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
            doc = heocr.extract(encoded(image), ocr_line_reader=False, handwriting_lines=False)
        recognized, = instances[modern].recognize.call_args.args
        self.assertLessEqual(recognized.width * recognized.height, max_pixels)
        self.assertEqual(doc.text.strip(), "פרק")

    def test_near_ties_keep_the_default_model(self):
        modern, literature, old = (routes.model_for(domain) for domain in routes.SCAN_DOMAINS)
        _, mocked = engines({(modern, 7): result("טקסט", 91), (literature, 7): result("טקסט", 94),
                            (old, 7): result("טקסט", 94.1)})
        with mocked:
            doc = heocr.extract(encoded(picture()), ocr_model="auto", ocr_line_reader=False)
        route = doc.options["ocr"]["model_route"]
        self.assertEqual((route["domain"], route["reason"]), (routes.DEFAULT_DOMAIN, "line_crop_probe_close"))

    def test_missing_models_and_explicit_model(self):
        old, modern = (routes.model_for(k) for k in ("old-print", routes.DEFAULT_DOMAIN))
        inputs = {(modern, 7): result("דוגמה", 88), (old, 7): result("דוגמה אחרת", 99)}
        instances, mocked = engines(inputs, missing=(old,))
        with mocked:
            doc = heocr.extract(encoded(picture()), ocr_model="auto", ocr_line_reader=False, handwriting_lines=False)
        route = doc.options["ocr"]["model_route"]
        self.assertEqual(route["model"], modern)
        self.assertIn("old-print", route["probe_unavailable"])
        self.assertEqual(doc.text.strip(), "דוגמה")
        instances, mocked = engines(inputs)
        with mocked, patch("heocr.ocr._released_model_missing", return_value=False):
            fixed = heocr.extract(encoded(picture()), ocr_model="modern-documents", ocr_line_reader=False,
                                  handwriting_lines=False)
        self.assertEqual(set(instances), {modern})
        self.assertEqual(fixed.options["ocr"]["model_route"]["mode"], "fixed")
        self.assertEqual(fixed.text.strip(), "דוגמה")

    def test_raw_line_retry_and_nonempty_ink_with_no_reading(self):
        modern = routes.model_for(routes.DEFAULT_DOMAIN)
        instances, mocked = engines({(modern, 13): result("דין", 80)})
        with mocked:
            doc = heocr.extract(encoded(picture()), ocr_line_reader=False, handwriting_lines=False)
        self.assertEqual(doc.text.strip(), "דין")
        self.assertEqual(doc.pages[0].signals["ocr_line_crop_psm"], 13)
        self.assertEqual([call.kwargs["psm"] for call in instances[modern].recognize.call_args_list], [7, 13])

        # An empty single-line reading falls back to the page reader, which reports the page unread.
        _, mocked = engines({})
        with mocked:
            unread = heocr.extract(encoded(picture()), ocr_line_reader=False, handwriting_lines=False)
        item, = unread.unread
        self.assertEqual((item.scope, item.reason), ("page", "ocr_found_no_text"))
        self.assertTrue(unread.pages[0].signals["ocr_line_crop_page_fallback"])
        self.assertNotIn("ocr_line_crop", unread.pages[0].signals)
        self.assertEqual(heocr.validate(unread.to_dict()), [])

    def test_the_line_reader_reads_a_band_single_line_ocr_could_not(self):
        # 0.4.9: a line Tesseract finds no single line in (e.g. pointed print) is read by the line reader before the page
        from heocr.ocr.crnn import LineReading

        def reader(reading):
            stand_in = Mock(version="fixture line reader", sha256="0" * 64)
            stand_in.read_many.return_value = [reading]
            return patch("heocr.ocr.crnn.line_reader_for", return_value=stand_in)

        _, mocked = engines({})
        with mocked, reader(LineReading("שלום עולם", confidence=0.97)):
            doc = heocr.extract(encoded(picture()), handwriting_lines=False)
        self.assertEqual(doc.text.strip(), "שלום עולם")
        self.assertEqual(doc.blocks[0].tool, "fixture line reader")
        self.assertIn("ocr_line_reader_only", doc.pages[0].flags)
        self.assertTrue(doc.pages[0].signals["ocr_line_crop_reader_only"])
        self.assertNotIn("ocr_line_crop_page_fallback", doc.pages[0].signals)
        self.assertEqual(doc.unread, [])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

        # Below the reader's own minimum it gives no reading, and the page reading follows as before.
        _, mocked = engines({})
        with mocked, reader(None):
            unread = heocr.extract(encoded(picture()), handwriting_lines=False)
        self.assertTrue(unread.pages[0].signals["ocr_line_crop_page_fallback"])
        self.assertNotIn("ocr_line_reader_only", unread.pages[0].flags)

        # With the line reader turned off, nothing changes from 0.4.8.
        _, mocked = engines({})
        with mocked, reader(LineReading("שלום עולם", confidence=0.97)):
            off = heocr.extract(encoded(picture()), handwriting_lines=False, ocr_line_reader=False)
        self.assertTrue(off.pages[0].signals["ocr_line_crop_page_fallback"])

    def test_cli_reports_empty_line_image_unread_and_keeps_blank_images_empty(self):
        _, mocked = engines({})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "line.png"
            path.write_bytes(encoded(picture()))
            stdout, stderr = io.StringIO(), io.StringIO()
            with mocked, redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(main([str(path), "--format", "json", "--no-handwriting-lines"]), 0)
            record = json.loads(stdout.getvalue())
            self.assertEqual(record["unread"][0]["scope"], "page")
            self.assertIn("ocr_found_no_text", stderr.getvalue())
        _, mocked = engines({})
        with mocked as factory:
            blank = heocr.extract(encoded(picture("blank")))
        factory.assert_not_called()
        self.assertEqual(blank.pages[0].page_class, "empty")
        self.assertFalse(blank.text.strip())
