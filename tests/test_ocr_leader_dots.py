"""``ocr_drop_leaders``: the dotted leaders of fill-in forms are painted over before OCR; nothing else is
(drawn pages and a scripted engine, no Tesseract)."""

import random
import unittest
from io import BytesIO
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from heocr.ocr.leaders import MIN_DOTS, drop_leaders
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from tests.synth.photofixes import switch_off

WIDTH, HEIGHT = 1200, 500


def dot(pen, x, y, size=4, fill=0):
    pen.ellipse((x, y, x + size - 1, y + size - 1), fill=fill)


def row(pen, x, y, count, step=16, size=4, fill=0, slope=0.0):
    for k in range(count):
        dot(pen, x + k * step, y + round(k * step * slope), size, fill)


def sheet(draw, paper=255):
    image = Image.new("L", (WIDTH, HEIGHT), paper)
    draw(ImageDraw.Draw(image))
    return image


def darkest(image, box):
    return image.crop(box).getextrema()[0]


LEADER = (100, 200, 100 + 39 * 16 + 4, 204)
WORD = (800, 170, 1000, 204)  # blocks that stand for letters, sitting on the leader's line


def form(pen, fill=0):
    row(pen, 100, 200, 40, fill=fill)
    for x in range(WORD[0], WORD[2], 28):
        pen.rectangle((x, WORD[1], x + 14, WORD[3]), fill=fill)


class DropLeadersTest(unittest.TestCase):
    def assert_kept(self, draw, paper=255):
        image = sheet(draw, paper)
        out, rows = drop_leaders(image, 300)
        self.assertEqual(rows, 0)
        self.assertIs(out, image)

    def test_a_leader_is_painted_over_and_the_words_beside_it_stay(self):
        image = sheet(form)
        out, rows = drop_leaders(image, 300)
        self.assertEqual(rows, 1)
        self.assertEqual(darkest(out, (LEADER[0] - 4, LEADER[1] - 4, LEADER[2] + 4, LEADER[3] + 4)), 255)
        self.assertEqual(out.crop(WORD).tobytes(), image.crop(WORD).tobytes())
        self.assertEqual(darkest(image, LEADER), 0)  # the caller's image is left as it was

    def test_on_a_dim_sheet_the_dots_are_painted_with_the_papers_level(self):
        out, rows = drop_leaders(sheet(lambda pen: form(pen, fill=35), paper=95), 300)
        self.assertEqual(rows, 1)
        self.assertGreaterEqual(darkest(out, (LEADER[0], LEADER[1] - 4, 600, LEADER[3] + 4)), 90)

    def test_a_slightly_tilted_leader_and_two_leaders_on_one_line(self):
        _, rows = drop_leaders(sheet(lambda pen: row(pen, 100, 200, 40, slope=0.03)), 300)
        self.assertEqual(rows, 1)
        _, rows = drop_leaders(sheet(lambda pen: (row(pen, 50, 200, 20), row(pen, 700, 200, 20))), 300)
        self.assertEqual(rows, 2)

    def test_points_in_numbers_ellipses_and_short_rows_stay(self):
        def points(pen):
            for y in range(40, 460, 60):
                for x in (100, 160, 205, 420, 760):  # decimal points and stops, unevenly apart
                    dot(pen, x, y, 6)
                row(pen, 900, y, 3, step=14)  # an ellipsis
            row(pen, 100, 480, MIN_DOTS - 1)
        self.assert_kept(points)

    def test_unevenly_spaced_marks_stay(self):
        rng = random.Random(3)

        def scatter(pen):
            x = 40
            while x < WIDTH - 60:
                dot(pen, x, 200)
                x += rng.choice([9, 9, 14, 22, 24])
        self.assert_kept(scatter)

    def test_vertical_bars_squares_too_large_and_rules_stay(self):
        def other(pen):
            for k in range(40):
                pen.rectangle((100 + k * 16, 100, 101 + k * 16, 112), fill=0)  # thin tall strokes
                pen.rectangle((60 + k * 28, 200, 60 + k * 28 + 17, 217), fill=0)  # marks too large to be dots
            pen.line((50, 300, 1100, 300), fill=0, width=3)  # a solid rule
        self.assert_kept(other)

    def test_noise_and_a_blank_page_are_left_alone(self):
        rng = random.Random(1)
        for image in (Image.frombytes("L", (600, 600), rng.randbytes(360_000)), Image.new("L", (600, 600), 200)):
            self.assertIs(drop_leaders(image, 300)[0], image)

    def test_a_colour_image_stays_in_colour(self):
        out, rows = drop_leaders(sheet(form).convert("RGB"), 300)
        self.assertEqual((rows, out.mode), (1, "RGB"))


class ReaderTest(unittest.TestCase):
    def setUp(self):
        switch_off(self)

    def extract(self, **options):
        box = list(WORD)
        reading = OcrResult([OcrLine("שולחן", box, [91.0], ("1", "1"), [OcrWord("שולחן", box, 91.0)])])
        engine = mock.Mock(lang="heb", psm=3, version="tesseract invented", route=None, failures=0)
        engine.recognize.return_value = reading
        body = BytesIO()
        sheet(form).save(body, "PNG", dpi=(300, 300))
        with mock.patch("heocr.pdf.reader.engine_for", return_value=engine), \
             mock.patch("heocr.pdf.reader.number_engine_for", return_value=None):
            doc = heocr.extract(body.getvalue(), check_numbers=False, **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc, engine.recognize.call_args_list[0].args[0]

    def test_off_by_default_the_reader_sees_the_dots(self):
        doc, seen = self.extract()
        self.assertEqual(darkest(seen.convert("L"), LEADER), 0)
        self.assertNotIn("ocr_leader_dots_removed", doc.pages[0].flags)
        self.assertNotIn("drop_leaders", doc.options["ocr"])

    def test_when_asked_it_reads_the_page_without_them_and_says_so(self):
        doc, seen = self.extract(ocr_drop_leaders=True)
        self.assertEqual(darkest(seen.convert("L"), LEADER), 255)
        self.assertIn("ocr_leader_dots_removed", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].signals["ocr_leader_rows"], 1)
        self.assertTrue(doc.options["ocr"]["drop_leaders"])

    def test_the_option_needs_ocr_and_a_fixed_profile_refuses_it(self):
        with self.assertRaisesRegex(ValueError, "needs OCR"):
            self.extract(ocr=False, ocr_drop_leaders=True)
        with self.assertRaisesRegex(ValueError, "fixes"):
            self.extract(profile="fast-mix-v3", ocr_capture_type="phone", ocr_drop_leaders=True)


if __name__ == "__main__":
    unittest.main()
