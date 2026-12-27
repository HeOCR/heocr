"""Invented scans with missing body text, form shading and non-text ink."""

from io import BytesIO
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops, ImageDraw, ImageFilter

import heocr
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord, Tesseract
from heocr.pdf.ocrpixel import _foreground, ink_rows, is_flat, recover_pixel_lines, uncovered_lines, without_pale
from tests.synth.pdf import PdfPage, make_pdf
from tests.test_ocr import FAKE


def line(text, box, confidence=90):
    words = text.split()
    x0, y0, x1, y1 = box
    step = (x1 - x0) / len(words)
    return OcrLine(text, list(box), [confidence] * len(words), ("1", "1"), [
        OcrWord(word, [x0 + i * step, y0, x0 + (i + .85) * step, y1], confidence)
        for i, word in enumerate(words)
    ])


def paint(draw, top, slant=0, ink=10):
    for i in range(18):
        x = 238 + 17 * i
        y = top + i * slant
        draw.rectangle((x, y + 4, x + 4, y + 15), fill=ink)
        draw.rectangle((x, y + 11, x + 8, y + 15), fill=ink)


class PixelLineTest(unittest.TestCase):
    def test_ink_is_told_from_paper_as_pillows_own_filters_tell_it(self):
        noise = random.Random(1)
        for width, height, window in ((1, 1, 5), (3, 40, 5), (40, 3, 25), (61, 47, 11), (64, 50, 13), (30, 30, 1)):
            page = Image.frombytes("L", (width, height), noise.randbytes(width * height))
            paper = page
            for smallest in (ImageFilter.MaxFilter(3), ImageFilter.MinFilter(3)):
                for _ in range(window // 2):
                    paper = paper.filter(smallest)
            with self.subTest(size=page.size, window=window):
                self.assertEqual(_foreground(page, window).tobytes(), ImageChops.subtract(paper, page).tobytes())

    def setUp(self):
        self.native = [line("החצר מוארת בבוקר", (230, 230, 550, 248)),
                       line("השער פתוח בערב", (230, 300, 550, 318))]
        self.original = OcrResult(self.native)
        self.gray = Image.new("L", (600, 800), 255)
        draw = ImageDraw.Draw(self.gray)
        paint(draw, 230)
        paint(draw, 300)
        self.text = "המעבר מסומן היטב"

    def shaded_band(self):
        draw = ImageDraw.Draw(self.gray)
        draw.rectangle((224, 263, 557, 284), fill=108)
        paint(draw, 262)

    def reading(self, image, dpi, psm):
        self.assertEqual((dpi, psm), (300, 7))
        y = image.height // 2
        return OcrResult([line(self.text, (22, y - 4, image.width - 22, y + 4))])

    def test_shaded_line_is_inserted_and_native_lines_are_identical(self):
        self.shaded_band()
        engine = type("Reader", (), {"psm": 3, "recognize": staticmethod(self.reading)})()
        for short, share in ((True, .95), (True, .58), (False, .35)):
            with self.subTest(short=short, share=share):
                result = recover_pixel_lines(engine, self.gray, self.original, 300 / 72, share, short=short)
                self.assertEqual(len(result.lines), 3)
                self.assertIs(result.lines[0], self.native[0])
                self.assertIs(result.lines[2], self.native[1])
                self.assertEqual(result.lines[1].text, self.text)
                self.assertTrue(248 < result.lines[1].bbox[1] < result.lines[1].bbox[3] < 300)

    def reader(self, text, confidence=20, fails=False):
        def recognize_batch(images, dpi, psm):
            self.assertEqual((dpi, psm), (300, 13))
            if fails:
                raise OcrUnavailable("no engine")
            return [OcrResult([line(text, (22, 10, image.width - 22, 20), confidence)] if text else []) for image in images]
        return type("Reader", (), {"psm": 3, "recognize_batch": staticmethod(recognize_batch)})()

    def test_a_row_of_letters_that_nothing_covers_is_reported(self):
        # One lost line of a full page is a few percent of its ink. It is reported however unsure its reading is.
        paint(ImageDraw.Draw(self.gray), 262)
        lost = (230, 260, 552, 280)
        for name, engine, lines, boxes, count in (
                ("lost", self.reader(self.text), self.native, [], 1),
                ("read", self.reader(self.text), self.native + [line(self.text, lost)], [], 0),
                ("in a table or reported already", self.reader(self.text), self.native, [lost], 0),
                ("no words in it", self.reader(""), self.native, [], 0),
                ("a few letters for many marks", self.reader("אב גד"), self.native, [], 0),
                ("no Hebrew in it", self.reader("12 34 56"), self.native, [], 0),
                ("the reading failed", self.reader(self.text, fails=True), self.native, [], 0)):
            with self.subTest(name):
                found = uncovered_lines(engine, self.gray, lines, boxes, 300)
                self.assertEqual(len(found), count)
                if found:
                    self.assertTrue(found[0][0] <= 239 and found[0][2] >= 531 and 248 < found[0][1] < 268 and 275 < found[0][3] < 300)
        self.assertEqual(uncovered_lines(self.reader(self.text), self.gray, self.native, [], 300, stop=lambda: True), [])
        short = self.reader(self.text)
        short.recognize_batch = lambda images, dpi, psm: []  # another number of readings than of rows
        self.assertEqual(uncovered_lines(short, self.gray, self.native, [], 300), [])

    def dots(self, left=238, right=540, slant=0.0, size=4, gap=3, high=4):
        draw = ImageDraw.Draw(self.gray)
        for x in range(left, right, size + gap):
            y = 272 + round((x - left) * slant)
            draw.rectangle((x, y, x + size - 1, y + high - 1), fill=10)

    def test_a_row_of_dots_to_write_on_is_not_reported(self):
        # Tesseract reads letters in dots. They are no lost text, on a leaning scan, melted into a line or beside a bracket either.
        clean, row = self.gray, (230, 262, 552, 284)
        for name, options in (("dots", {}), ("leaning", {"slant": .02}), ("melted into one line", {"gap": 0}), ("dashes", {"size": 9, "gap": 5})):
            with self.subTest(name):
                self.gray = clean.copy()
                self.dots(**options)
                self.assertTrue(is_flat(self.gray, row, 18))
                self.assertEqual(ink_rows(self.gray, self.native, []), [])
                self.assertEqual(uncovered_lines(self.reader(self.text), self.gray, self.native, [], 300), [])
        ImageDraw.Draw(self.gray).rectangle((544, 262, 546, 278), fill=10)  # a bracket at the end of the row
        self.assertTrue(is_flat(self.gray, row, 18))

    def test_print_beside_dots_and_pale_or_broken_print_is_no_row_of_dots(self):
        row = (230, 258, 552, 284)
        self.assertFalse(is_flat(self.gray, row, 18))  # bare paper
        self.assertFalse(is_flat(self.gray, (700, 900, 800, 950), 18))  # outside the page
        clean = self.gray
        self.dots(right=460)  # a word, then dots
        for x in (480, 497, 514, 531):
            ImageDraw.Draw(self.gray).rectangle((x, 262, x + 8, 275), fill=10)
        self.assertFalse(is_flat(self.gray, row, 18))
        self.assertEqual(len(uncovered_lines(self.reader(self.text), self.gray, self.native, [], 300)), 1)
        self.gray = clean.copy()
        paint(ImageDraw.Draw(self.gray), 262, ink=200)
        self.assertFalse(is_flat(self.gray, row, 18))  # pale
        self.gray = clean.copy()
        paint(ImageDraw.Draw(self.gray), 262)
        for y in range(262, 284, 4):  # every fourth row of the ink is gone
            ImageDraw.Draw(self.gray).line((230, y, 552, y), fill=255)
        self.assertFalse(is_flat(self.gray, row, 18))

    def test_print_that_shows_through_the_paper_is_not_reported(self):
        # Pale letters from the other side of the paper are not lost text, whatever they read as. Print that has faded evenly is.
        lost = [230, 260, 552, 280]
        for name, print_ink, ink, count in (
                ("as dark as the print", 10, 10, 1), ("a little paler", 10, 60, 1), ("shows through", 10, 160, 0), ("shows through, hardly seen", 10, 210, 0),
                ("the whole page is pale", 160, 160, 1)):
            with self.subTest(name):
                gray = Image.new("L", self.gray.size, 255)
                draw = ImageDraw.Draw(gray)
                paint(draw, 230, ink=print_ink)
                paint(draw, 300, ink=print_ink)
                paint(draw, 262, ink=ink)
                self.assertEqual(len(uncovered_lines(self.reader(self.text), gray, self.native, [], 300)), count)
                self.assertEqual(without_pale(gray, self.native, [lost]), [lost] * count)
        self.assertEqual(without_pale(self.gray, self.native, [[700, 900, 800, 950]]), [])  # outside the page
        self.assertEqual(without_pale(self.gray, [], [lost]), [lost])  # nothing to compare with

    def test_the_rest_of_a_line_and_titles_are_reported(self):
        draw = ImageDraw.Draw(self.gray)
        paint(draw, 262)
        part = line("המעבר", (400, 260, 552, 280))  # its right half was read: the box reaches a little into the next word
        (box,) = uncovered_lines(self.reader("מסומן היטב"), self.gray, self.native + [part], [], 300)
        self.assertTrue(230 <= box[0] <= 240 and 380 <= box[2] <= 405, box)
        for name, top, size in (("a title in the letters of the page, at its head", 12, 1), ("a masthead", 60, 3), ("at the foot", 770, 1)):
            with self.subTest(name):
                gray = self.gray.copy()
                draw = ImageDraw.Draw(gray)
                for i in range(6):  # six letters
                    x, y = 300 + 17 * size * i, top
                    draw.rectangle((x, y, x + 10 * size, y + 3 * size), fill=10)
                    draw.rectangle((x + 7 * size, y, x + 10 * size, y + 12 * size), fill=10)
                (box,) = uncovered_lines(self.reader("כותרת"), gray, self.native + [line(self.text, (230, 260, 552, 280))], [], 300)
                self.assertTrue(box[1] <= top + 1 and box[3] >= top + 12 * size - 1 and box[0] <= 301 and box[2] >= x + 10 * size - 1, box)

    def test_the_paper_is_the_same_as_by_one_wide_filter(self):
        from PIL import ImageChops, ImageFilter

        from heocr.pdf.ocrpixel import _foreground

        image = Image.effect_noise((160, 90), 60).filter(ImageFilter.GaussianBlur(1))
        for window in (5, 9, 25):
            paper = image.filter(ImageFilter.MaxFilter(window)).filter(ImageFilter.MinFilter(window))
            self.assertEqual(_foreground(image, window).tobytes(), ImageChops.subtract(paper, image).tobytes())

    def test_an_unsure_tesseract_line_is_taken_when_the_line_reader_reads_it_surely(self):
        # 0.4.9: a skipped line of pointed print, on plain paper, that Tesseract reads with low confidence
        paint(ImageDraw.Draw(self.gray), 262)

        def unsure(image, dpi, psm):
            y = image.height // 2
            return OcrResult([line(self.text, (22, y - 4, image.width - 22, y + 4), confidence=55)])

        engine = type("Reader", (), {"psm": 3, "recognize": staticmethod(unsure)})()
        reading = lambda confidence: type("Reader", (), {"read_many": staticmethod(
            lambda crops: [type("Reading", (), {"text": self.text, "confidence": confidence})() for _ in crops])})()
        self.assertIs(recover_pixel_lines(engine, self.gray, self.original, 300 / 72, .35, short=False),
                      self.original)                                      # Tesseract alone: not sure enough
        self.assertIs(recover_pixel_lines(engine, self.gray, self.original, 300 / 72, .35, short=False,
                                          line_reader=reading(.5)), self.original)  # an unsure line reader adds nothing
        result = recover_pixel_lines(engine, self.gray, self.original, 300 / 72, .35, short=False,
                                     line_reader=reading(.93))
        self.assertEqual([l.text for l in result.lines], ["החצר מוארת בבוקר", self.text, "השער פתוח בערב"])
        self.assertIs(result.lines[0], self.native[0])

    def test_moderate_unread_ink_requires_shading_in_the_crop_read_box(self):
        draw = ImageDraw.Draw(self.gray)
        draw.rectangle((224, 273, 557, 287), fill=108)
        paint(draw, 262)
        engine = type("Reader", (), {"psm": 3})()
        with patch.object(engine, "recognize", create=True, side_effect=self.reading) as recognize:
            self.assertIs(recover_pixel_lines(engine, self.gray, self.original, 300 / 72, .35, short=False),
                          self.original)
        self.assertEqual(recognize.call_count, 2)

    def test_shaded_pass_obeys_uncovered_ink_floor_and_deadline(self):
        self.shaded_band()
        engine = type("Reader", (), {"psm": 3})()
        with patch.object(engine, "recognize", create=True) as recognize:
            self.assertIs(recover_pixel_lines(engine, self.gray, self.original, 300 / 72, .19, short=False),
                          self.original)
            self.assertIs(recover_pixel_lines(engine, self.gray, self.original, 300 / 72, .35,
                                              short=False, stop=lambda: True), self.original)
        recognize.assert_not_called()

    def test_shaded_band_with_standalone_numbers_does_not_add_a_line(self):
        self.shaded_band()
        self.text = "814 927 560"
        engine = type("Reader", (), {"psm": 3, "recognize": staticmethod(self.reading)})()
        self.assertIs(recover_pixel_lines(engine, self.gray, self.original, 300 / 72, .35, short=False),
                      self.original)

    def test_edges_rules_and_rotated_stamp_do_not_propose_lines(self):
        draw = ImageDraw.Draw(self.gray)
        paint(draw, 22)
        paint(draw, 753)
        draw.rectangle((220, 252, 557, 308), fill=108)
        paint(draw, 255, slant=2)
        draw.line((225, 289, 550, 289), fill=0, width=3)
        draw.line((565, 100, 565, 730), fill=0, width=4)
        engine = type("Reader", (), {"psm": 3})()
        with patch.object(engine, "recognize", create=True) as recognize:
            for short, share in ((True, .95), (False, .35)):
                self.assertIs(recover_pixel_lines(engine, self.gray, self.original, 300 / 72, share, short=short),
                              self.original)
        recognize.assert_not_called()

    def test_nonempty_confident_agreement_is_required(self):
        self.shaded_band()
        y = 12
        first = OcrResult([line(self.text, (23, y, 180, y+8))])
        disagree = OcrResult([line("השביל מסומן היטב", (23, 24, 180, 32))])
        uncertain = OcrResult([line(self.text, (23, 24, 180, 32), confidence=40)])
        engine = type("Reader", (), {"psm": 3})()
        for control in (disagree, uncertain, OcrResult([])):
            with self.subTest(control=control):
                with patch.object(engine, "recognize", create=True, side_effect=[first, control]):
                    self.assertIs(recover_pixel_lines(engine, self.gray, self.original, 300 / 72, .95), self.original)

    def test_ocr_page_exposes_pixel_recovery_for_scanned_pdf_and_image_file(self):
        self.shaded_band()
        with TemporaryDirectory() as temp:
            (Path(temp) / "heb.traineddata").write_bytes(b"invented model")
            png = BytesIO()
            self.gray.save(png, format="PNG", dpi=(300, 300))
            pdf = make_pdf([PdfPage(width=144, height=192, rasters=[(0, 0, 144, 192, self.gray)])])

            def recognize(engine, image, dpi=300, psm=None):
                if psm == 7:
                    return self.reading(image, dpi, psm)
                return OcrResult(self.native) if psm is None else OcrResult([])

            with (patch.dict(os.environ, {"FAKE_TESSDATA": temp}),
                  patch.object(Tesseract, "recognize", recognize),
                  patch("heocr.pdf.reader.short_for_ink", return_value=(False, .35))):
                os.environ.pop("TESSDATA_PREFIX", None)
                options = {"tesseract": FAKE, "ocr_model": "heb", "check_numbers": False}
                scan = heocr.extract(pdf, **options)
                direct = heocr.extract(png.getvalue(), **options)
            self.assertIn("ocr_pixel_lines_recovered", scan.pages[0].flags)
            self.assertEqual(scan.pages[0].coverage["ocr_pixel_lines_recovered"], 1)
            self.assertIn("ocr_pixel_lines_recovered", direct.pages[0].flags)  # 0.4.9: image files too
            self.assertEqual(heocr.validate(scan.to_dict()), [])
