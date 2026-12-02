"""A page that comes out with no text, and photos turned further than heocr straightens (drawn pages and a
scripted engine, no Tesseract).

The drawn photo is a sheet of made-up "lines" on a plain desk; blocks stand in for letters."""

import random
import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from heocr.contract import Block
from heocr.ocr.regions import border_level, photo_skew_angle
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord, Tesseract
from heocr.pdf import reader
from tests.test_plain_reread import without_plain_reread


def sheet(paper, ink):
    rng = random.Random(7)
    page = Image.new("L", (825, 1170), paper)
    pen = ImageDraw.Draw(page)
    for n in range(44):
        x, top = 765, 55 + 24 * n
        for _ in range(rng.randint(4, 11)):
            width = rng.randint(2, 6) * 9
            for letter in range(x - width, x, 9):
                pen.rectangle((letter, top + rng.randint(0, 3), letter + 5, top + 11), fill=ink)
            x -= width + 10
            if x < 120:
                break
    return page


def photo(turn=0.0, paper=200, ink=60, desk=60):
    page = sheet(paper, ink)
    turned = page.rotate(turn, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=0)
    mask = Image.new("L", page.size, 255).rotate(turn, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=0)
    out = Image.new("L", (1320, 1750), desk)
    out.paste(turned, ((1320 - turned.width) // 2, (1750 - turned.height) // 2), mask)
    return out


def png(image):
    body = BytesIO()
    image.save(body, "PNG")
    return body.getvalue()


def words(box=(300, 400, 900, 440), text="שולחן כחול", confidence=91.0):
    each = [OcrWord(part, list(box), confidence) for part in text.split()]
    return OcrResult([OcrLine(text, list(box), [confidence] * len(each), ("1", "1"), each)])


class PhotoAngleTests(unittest.TestCase):
    def assert_straightens(self, turn, **options):
        found = photo_skew_angle(photo(turn, **options))
        self.assertAlmostEqual(found, -turn, delta=1.0, msg=f"turned {turn}, {options}")

    def test_large_turns_are_found_either_way(self):
        for turn in (10, 22, 39, -12, -30):
            self.assert_straightens(turn)

    def test_a_dim_sheet_on_a_lighter_table_and_a_page_with_no_table(self):
        self.assert_straightens(22, paper=75, ink=25, desk=115)
        self.assert_straightens(-17, paper=200, ink=60, desk=240)
        self.assert_straightens(39, paper=255, ink=60, desk=255)

    def test_upright_and_slightly_turned_pages_are_left_to_the_usual_deskew(self):
        for turn in (0, 1.5, -3):
            self.assertEqual(photo_skew_angle(photo(turn)), 0.0, turn)

    def test_images_without_text_rows_are_not_turned(self):
        rng = random.Random(1)
        noise = Image.frombytes("L", (600, 800), rng.randbytes(600 * 800))
        for image in (Image.new("L", (600, 800), 128), Image.linear_gradient("L").resize((600, 800)), noise,
                      Image.new("L", (20, 20), 0)):
            self.assertEqual(photo_skew_angle(image), 0.0)

    def test_border_level_is_what_surrounds_the_page(self):
        self.assertEqual(border_level(photo(22, desk=73)), 73)


class TurnedRecordTests(unittest.TestCase):
    def test_a_turned_photo_keeps_every_corner_and_boxes_come_back(self):
        image = Image.new("L", (600, 800), 90)
        ImageDraw.Draw(image).rectangle((380, 120, 520, 170), fill=0)
        turned, scale, colour = reader._turned_photo(image, 2.0, None, 25.0)
        self.assertIsNone(colour)
        self.assertEqual(scale, 2.0)
        self.assertGreater(turned.width, image.width)
        self.assertEqual(turned.getpixel((0, 0)), 90)  # the new corners take the surroundings' level
        found = turned.point(lambda v: 255 if v < 45 else 0).getbbox()
        block = Block(kind="text", text="x", page=0, bbox=[v / scale for v in found], source="ocr", tool="t",
                      direction="rtl", lines=[], ocr={}, flags=[])
        doc = mock.Mock(blocks=[block], unread=[])
        reader._unturn_photo_records(doc, 0, 0, 0, 25.0, (turned.width / scale, turned.height / scale), (300.0, 400.0))
        left, top, right, bottom = block.bbox
        self.assertLessEqual(left, 190 + 1)
        self.assertLessEqual(top, 60 + 1)
        self.assertGreaterEqual(right, 260 - 1)
        self.assertGreaterEqual(bottom, 85 - 1)
        self.assertAlmostEqual((left + right) / 2, 225, delta=2)  # the same centre as before the turn
        self.assertAlmostEqual((top + bottom) / 2, 72.5, delta=2)

    def test_a_turned_photo_over_the_pixel_limit_is_scaled_with_its_scale(self):
        image = Image.new("L", (600, 800), 90)
        with mock.patch.object(reader, "MAX_RENDER_PIXELS", 400_000):
            turned, scale, colour = reader._turned_photo(image, 2.0, image.convert("RGB"), 30.0)
        self.assertLessEqual(turned.width * turned.height, 400_000)
        self.assertEqual(colour.size, turned.size)
        full = image.rotate(30.0, expand=True)
        self.assertAlmostEqual(turned.width / scale, full.width / 2.0, delta=1)


@without_plain_reread
class EmptyPageTests(unittest.TestCase):
    def engine(self, *readings):
        engine = mock.Mock(lang="heb", psm=3, version="tesseract invented", route=None)
        engine.recognize.side_effect = list(readings)
        return engine

    def extract(self, engine, image=None, **options):
        with mock.patch("heocr.pdf.reader.engine_for", return_value=engine), \
             mock.patch("heocr.pdf.reader.number_engine_for", return_value=None):
            doc = heocr.extract(png(image or photo()), check_numbers=False, **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    def test_an_empty_page_is_flagged_and_by_default_read_once(self):
        engine = self.engine(OcrResult([]))
        doc = self.extract(engine)
        self.assertIn("ocr_found_no_text", doc.pages[0].flags)
        self.assertIn("ocr_found_no_text", [u.reason for u in doc.unread])
        self.assertEqual(engine.recognize.call_count, 1)
        self.assertNotIn("retry_empty", doc.options["ocr"])
        self.assertNotIn("straighten_photos", doc.options["ocr"])

    def test_a_page_with_text_is_not_flagged_or_read_again(self):
        engine = self.engine(words())
        doc = self.extract(engine, ocr_retry_empty=True)
        self.assertNotIn("ocr_found_no_text", doc.pages[0].flags)
        self.assertNotIn("ocr_empty_page_retried", doc.pages[0].flags)
        self.assertEqual(engine.recognize.call_count, 1)

    def test_the_retry_uses_the_local_threshold_and_keeps_a_reading_with_words(self):
        engine = self.engine(OcrResult([]), words())
        doc = self.extract(engine, ocr_retry_empty=True)
        self.assertEqual([b.text for b in doc.blocks], ["שולחן כחול"])
        self.assertIn("ocr_empty_page_retried", doc.pages[0].flags)
        self.assertNotIn("ocr_found_no_text", doc.pages[0].flags)
        self.assertEqual(engine.recognize.call_args.kwargs["thresholding"], 2)
        self.assertTrue(doc.options["ocr"]["retry_empty"])

    def test_a_retry_that_reads_nothing_leaves_the_page_empty_and_flagged(self):
        engine = self.engine(OcrResult([]), OcrResult([]))
        doc = self.extract(engine, ocr_retry_empty=True)
        self.assertEqual(doc.blocks, [])
        self.assertIn("ocr_found_no_text", doc.pages[0].flags)
        self.assertNotIn("ocr_empty_page_retried", doc.pages[0].flags)
        self.assertEqual(engine.recognize.call_count, 2)

    def test_a_turned_photo_is_straightened_only_when_asked(self):
        turned = photo(22)
        plain = self.engine(words())
        doc = self.extract(plain, turned)
        self.assertEqual(plain.recognize.call_args.args[0].size, turned.size)
        self.assertNotIn("ocr_photo_straightened", doc.pages[0].flags)

        engine = self.engine(words())
        doc = self.extract(engine, turned, ocr_straighten_photos=True)
        read = engine.recognize.call_args.args[0]
        self.assertGreater(read.width, turned.width)  # turned onto a larger canvas
        self.assertIn("ocr_photo_straightened", doc.pages[0].flags)
        self.assertAlmostEqual(doc.pages[0].signals["ocr_photo_turn_degrees"], -22, delta=1.0)
        (block,) = doc.blocks
        page = doc.pages[0]
        for box in (block.bbox, block.lines[0].bbox):
            self.assertTrue(0 <= box[0] < box[2] <= page.width + 0.01, box)
            self.assertTrue(0 <= box[1] < box[3] <= page.height + 0.01, box)
        self.assertGreater(block.bbox[3] - block.bbox[1], 40 / (turned.width / page.width) * 1.5)  # turned back, so taller

    def test_a_retry_with_unsure_words_is_not_kept(self):
        engine = self.engine(OcrResult([]), words(confidence=reader.PHOTO_MIN_CONFIDENCE - 1))
        doc = self.extract(engine, ocr_retry_empty=True)
        self.assertEqual(doc.blocks, [])
        self.assertIn("ocr_found_no_text", doc.pages[0].flags)
        self.assertNotIn("ocr_empty_page_retried", doc.pages[0].flags)

    def test_a_retry_at_the_floor_is_kept(self):
        doc = self.extract(self.engine(OcrResult([]), words(confidence=reader.PHOTO_MIN_CONFIDENCE)), ocr_retry_empty=True)
        self.assertIn("ocr_empty_page_retried", doc.pages[0].flags)

    def test_a_turn_that_reads_unsurely_is_dropped_and_the_page_read_as_it_is(self):
        turned = photo(22)
        engine = self.engine(words(confidence=20.0), words(text="חלון ירוק"))
        doc = self.extract(engine, turned, ocr_straighten_photos=True)
        self.assertEqual([call.args[0].size for call in engine.recognize.call_args_list][1], turned.size)
        self.assertEqual([b.text for b in doc.blocks], ["חלון ירוק"])
        self.assertNotIn("ocr_photo_straightened", doc.pages[0].flags)
        self.assertNotIn("ocr_photo_turn_degrees", doc.pages[0].signals)

    def test_a_kept_turn_is_read_once(self):
        engine = self.engine(words())
        doc = self.extract(engine, photo(22), ocr_straighten_photos=True)
        self.assertEqual(engine.recognize.call_count, 1)
        self.assertIn("ocr_photo_straightened", doc.pages[0].flags)

    def test_a_turned_dim_photo_is_retried_on_the_straightened_image(self):
        turned = photo(22)
        engine = self.engine(OcrResult([]), words())
        doc = self.extract(engine, turned, ocr_straighten_photos=True, ocr_retry_empty=True)
        first, second = engine.recognize.call_args_list
        self.assertGreater(first.args[0].width, turned.width)
        self.assertIs(second.args[0], first.args[0])
        self.assertEqual(second.kwargs["thresholding"], 2)
        self.assertEqual({"ocr_photo_straightened", "ocr_empty_page_retried"} & set(doc.pages[0].flags),
                         {"ocr_photo_straightened", "ocr_empty_page_retried"})

    def test_an_upright_photo_is_not_turned_when_asked(self):
        engine = self.engine(words())
        doc = self.extract(engine, ocr_straighten_photos=True)
        self.assertEqual(engine.recognize.call_args.args[0].size, (1320, 1750))
        self.assertNotIn("ocr_photo_straightened", doc.pages[0].flags)

    def test_the_options_need_ocr_and_a_fixed_profile_refuses_them(self):
        body = png(photo())
        for name in ("ocr_retry_empty", "ocr_straighten_photos"):
            with self.assertRaisesRegex(ValueError, "need OCR"):
                heocr.extract(body, ocr=False, **{name: True})
            with self.assertRaisesRegex(ValueError, "fixes"):
                heocr.extract(body, profile="fast-mix-v3", ocr_capture_type="phone", **{name: True})


class EmptyPageRereadTests(unittest.TestCase):
    """An empty page is mostly unread: by default it is read once more, plainly (tests/test_plain_reread.py)."""

    def test_an_empty_page_is_read_once_more_and_stays_flagged(self):
        engine = mock.Mock(lang="heb", psm=3, version="tesseract invented", route=None)
        engine.recognize.side_effect = [OcrResult([]), OcrResult([])]
        with mock.patch("heocr.pdf.reader.engine_for", return_value=engine), \
             mock.patch("heocr.pdf.reader.number_engine_for", return_value=None):
            doc = heocr.extract(png(photo()), check_numbers=False, ocr_try_turns=False)
        self.assertEqual([call.kwargs["dpi"] for call in engine.recognize.call_args_list][1:], [reader.PLAIN_REREAD_DPI])
        self.assertEqual(doc.pages[0].signals["ocr_plain_reread"], "rejected")
        self.assertIn("ocr_found_no_text", [u.reason for u in doc.unread])
        self.assertEqual(heocr.validate(doc.to_dict()), [])


class TesseractCallTests(unittest.TestCase):
    def command(self, *, otsu=False, **options):
        engine = Tesseract.__new__(Tesseract)
        engine.cmd, engine.tessdata, engine.lang, engine.psm = ["tesseract"], Path("tessdata"), "heb", 3
        engine.photo_gray_otsu, engine.timeout = otsu, 5
        with mock.patch("heocr.ocr.tesseract._run") as run:
            engine._recognize_call(Path("in.png"), Path("out"), 300, None, **options)
        command = run.call_args.args[0]
        return [command[i + 1] for i, part in enumerate(command) if part == "-c"]

    def test_the_threshold_is_only_set_when_asked(self):
        self.assertEqual(self.command(), [])
        self.assertEqual(self.command(thresholding=2), ["thresholding_method=2"])
        self.assertEqual(self.command(otsu=True), ["thresholding_method=0"])
        self.assertEqual(self.command(otsu=True, thresholding=2), ["thresholding_method=2"])


if __name__ == "__main__":
    unittest.main()
