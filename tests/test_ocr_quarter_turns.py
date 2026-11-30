"""``ocr_try_turns``: a page on its side or its head is turned when, and only when, a turned reading is far better
(drawn pages and a scripted engine, no Tesseract). Invented text only."""

import unittest
from io import BytesIO
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from heocr.contract import Block, Cell, Line, Unread
from heocr.ocr import orientation
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import reader

WIDTH, HEIGHT = 600, 900
MARK = (60, 90, 200, 120)  # a block near the top left of the page as it is meant to stand


def upright_page():
    image = Image.new("L", (WIDTH, HEIGHT), 255)
    ImageDraw.Draw(image).rectangle((MARK[0], MARK[1], MARK[2] - 1, MARK[3] - 1), fill=0)
    return image


def reading(box=(60, 90, 200, 120), count=12, confidence=92.0):
    words = [OcrWord("מילה", list(box), confidence) for _ in range(count)]
    return OcrResult([OcrLine(" ".join(w.text for w in words), list(box), [confidence] * count, ("1", "1"), words)])


JUNK = reading(count=30, confidence=25.0)


class BoxTest(unittest.TestCase):
    def test_a_box_read_after_each_turn_maps_back(self):
        page = upright_page()
        page.putpixel((0, 0), 255)
        for degrees in orientation.TURNS:
            with self.subTest(degrees=degrees):
                turned = orientation.turned(page, degrees)
                found = turned.point(lambda v: 255 if v < 128 else 0).getbbox()
                self.assertEqual(orientation.box_before_turn(list(found), degrees, page.size), list(MARK))


class ChoiceTest(unittest.TestCase):
    def engine(self, answer):
        fake = mock.Mock(lang="heb", psm=3, version="tesseract invented", route=None, failures=0)
        fake.recognize.side_effect = lambda image, *a, **k: answer(image)
        return fake

    def test_a_page_that_reads_well_is_read_once_and_left_as_it_is(self):
        engine = self.engine(lambda image: reading())
        degrees, image, result = orientation.best_turn(engine, upright_page(), 300)
        self.assertEqual((degrees, engine.recognize.call_count), (0, 1))

    def test_only_a_far_better_turned_reading_is_taken(self):
        page = orientation.turned(upright_page(), 180)  # the page arrives on its head

        def answer(image):
            on_its_feet = image.size == page.size and image.getpixel((MARK[0] + 5, MARK[1] + 5)) < 128
            return reading() if on_its_feet else JUNK

        degrees, image, result = orientation.best_turn(self.engine(answer), page, 300)
        self.assertEqual(degrees, 180)
        self.assertEqual(result.mean_confidence, 92.0)

    def test_junk_at_every_turn_and_weak_or_short_readings_change_nothing(self):
        for turned_reading in (JUNK, reading(count=orientation.MIN_TAKEN - 1), reading(confidence=orientation.TAKEN - 1),
                               OcrResult([])):
            with self.subTest(words=turned_reading.words, confidence=turned_reading.mean_confidence):
                page = upright_page()
                engine = self.engine(lambda image: JUNK if image is page else turned_reading)
                degrees, image, result = orientation.best_turn(engine, page, 300)
                self.assertEqual((degrees, engine.recognize.call_count), (0, 4))
                self.assertIs(image, page)
                self.assertIs(result, JUNK)

    def test_lines_standing_on_end_are_not_a_page_that_reads(self):
        # Sideways, Tesseract can read each line standing on end, with high confidence: tall, narrow line boxes.
        on_end = reading(box=(60, 90, 90, 400), count=30)
        self.assertFalse(orientation.lies_flat(on_end))
        self.assertFalse(orientation.stands(on_end))
        self.assertEqual(orientation.sure_words(on_end), 0)
        page = upright_page()
        flat = reading()

        def answer(image):
            return on_end if image is page else (flat if image.size == (HEIGHT, WIDTH) else on_end)

        degrees, _, result = orientation.best_turn(self.engine(answer), page, 300)
        self.assertIn(degrees, (90, 270))
        self.assertIs(result, flat)

    def test_a_turn_whose_lines_stand_on_end_is_never_taken(self):
        page = upright_page()
        engine = self.engine(lambda image: JUNK if image is page else reading(box=(60, 90, 90, 400), count=40))
        self.assertEqual(orientation.best_turn(engine, page, 300)[0], 0)

    def test_a_single_tall_word_does_not_make_a_page_stand_on_end(self):
        result = reading(count=12)
        tall = OcrLine("ו", [10, 10, 14, 40], [92.0], ("2", "1"), [OcrWord("ו", [10, 10, 14, 40], 92.0)])
        self.assertTrue(orientation.stands(OcrResult([*result.lines, tall])))

    def test_a_turn_must_beat_the_page_as_it_stands_by_a_wide_margin(self):
        page = upright_page()
        poor = reading(count=8, confidence=75.0)
        poor.lines[0].confidences[:] = [75.0] * 4 + [20.0] * 4  # averages under STANDS, with four sure words
        engine = self.engine(lambda image: poor if image is page else reading(count=orientation.TIMES * 4 - 1))
        self.assertEqual(orientation.best_turn(engine, page, 300)[0], 0)


class EveryBoxTest(unittest.TestCase):
    def test_cells_number_boxes_and_part_line_flags_are_turned_back(self):
        size = (400.0, 300.0)

        def number():
            return [{"start": 0, "end": 2, "text": "14", "bbox": [10.0, 20.0, 30.0, 40.0]}]

        line = Line("14", [10.0, 20.0, 30.0, 40.0], number_boxes=number())
        cell = Cell("14", bbox=[8.0, 18.0, 35.0, 45.0], number_boxes=number())
        text = Block(kind="text", text="14", page=0, bbox=[10.0, 20.0, 30.0, 40.0], lines=[line], source="ocr", tool="t")
        table = Block(kind="table", cells=[[cell]], page=0, bbox=[10.0, 20.0, 30.0, 40.0], source="ocr", tool="t")
        flag = Unread("part_line", "number_possibly_missed", page=0, bbox=[5.0, 15.0, 15.0, 35.0])
        reader._unquarter_records(mock.Mock(blocks=[text, table], unread=[flag]), 0, 0, 0, 90, size)
        expected = orientation.box_before_turn([10.0, 20.0, 30.0, 40.0], 90, size)
        for box in (text.bbox, line.bbox, line.number_boxes[0]["bbox"], table.bbox, cell.number_boxes[0]["bbox"]):
            self.assertEqual(box, expected)
        self.assertEqual(cell.bbox, [355.0, 8.0, 382.0, 35.0])
        self.assertEqual(flag.to_dict(),
                         {"scope": "part_line", "reason": "number_possibly_missed", "page": 0, "bbox": [365, 5, 385, 15]})


class ReaderTest(unittest.TestCase):
    def extract(self, answer, image, **options):
        options = {"ocr_retry_empty": False, "ocr_straighten_photos": False, **options}
        engine = mock.Mock(lang="heb", psm=3, version="tesseract invented", route=None, failures=0)
        engine.recognize.side_effect = lambda picture, *a, **k: answer(picture)
        body = BytesIO()
        image.save(body, "PNG", dpi=(300, 300))
        with mock.patch("heocr.pdf.reader.engine_for", return_value=engine), \
             mock.patch("heocr.pdf.reader.number_engine_for", return_value=None):
            doc = heocr.extract(body.getvalue(), check_numbers=False, **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc, engine

    def test_boxes_come_back_in_the_pages_own_coordinates(self):
        sideways = orientation.turned(upright_page(), 90)  # 900 x 600, standing on its side

        def answer(image):
            return reading(box=MARK) if image.size == (WIDTH, HEIGHT) and image.getpixel((MARK[0] + 5, MARK[1] + 5)) < 128 else JUNK

        doc, engine = self.extract(answer, sideways, ocr_try_turns=True)
        self.assertIn("ocr_page_turned", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].signals["ocr_page_turn_degrees"], 270)
        page = doc.pages[0]
        self.assertAlmostEqual(page.width, 900 * 72 / 300, delta=0.1)
        found = sideways.point(lambda v: 255 if v < 128 else 0).getbbox()
        (block,) = doc.blocks
        for got, want in zip(block.lines[0].bbox, found):
            self.assertAlmostEqual(got, want * 72 / 300, delta=0.1)
        self.assertEqual(engine.recognize.call_count, 4)  # as it stands and three turns; the chosen one is reused

    def test_with_straightening_neither_compared_reading_is_made_again(self):
        def answer(image):  # the page as it stands reads worse than straightened
            return reading() if image.size != (WIDTH, HEIGHT) else reading(count=8)

        with mock.patch("heocr.pdf.reader.photo_skew_angle", return_value=12.0), \
             mock.patch("heocr.pdf.reader.skew_angle", return_value=0.0):  # no further deskew of the drawn page
            doc, engine = self.extract(answer, upright_page(), ocr_try_turns=True, ocr_straighten_photos=True)
        self.assertEqual(engine.recognize.call_count, 2)
        self.assertIn("ocr_photo_straightened", doc.pages[0].flags)
        self.assertNotIn("ocr_page_turned", doc.pages[0].flags)

    def test_photo_and_quarter_turns_use_the_original_straightened_canvas(self):
        image = upright_page()
        visited_sizes = []

        def answer(picture):
            visited_sizes.append(picture.size)
            if picture.size == image.size:  # as it stands: nothing is read
                return OcrResult([])
            # Five confident words justify a shallow photo turn. The quarter turn
            # gives a stronger reading on the landscape canvas.
            if picture.width > picture.height:
                return reading(count=5 * orientation.TIMES)
            portrait = reading(count=10)
            portrait.lines[0].confidences[5:] = [30.0] * 5  # enough to straighten by, too weak to stand
            for word in portrait.lines[0].words[5:]:
                word.confidence = 30.0
            return portrait

        with mock.patch.object(reader, "photo_skew_angle", return_value=12.0), \
             mock.patch.object(reader, "skew_angle", return_value=0.0), \
             mock.patch.object(reader, "_unturn_photo_records", wraps=reader._unturn_photo_records) as map_photo:
            doc, _ = self.extract(answer, image, ocr_try_turns=True, ocr_straighten_photos=True)
        self.assertIn("ocr_photo_straightened", doc.pages[0].flags)
        self.assertIn("ocr_page_turned", doc.pages[0].flags)
        self.assertNotEqual(visited_sizes[0], visited_sizes[1])
        for actual, expected in zip(map_photo.call_args.args[5], visited_sizes[0], strict=True):
            self.assertAlmostEqual(actual, expected * doc.pages[0].width / image.width, delta=0.1)

    def test_switched_off_or_not_it_costs_nothing_on_a_page_that_reads(self):
        doc, engine = self.extract(lambda image: reading(), upright_page(), ocr_try_turns=False)
        self.assertNotIn("try_turns", doc.options["ocr"])
        plain_calls = engine.recognize.call_count
        doc, engine = self.extract(lambda image: reading(), upright_page(), ocr_try_turns=True)
        self.assertEqual(engine.recognize.call_count, plain_calls)
        self.assertNotIn("ocr_page_turned", doc.pages[0].flags)

    def test_the_option_needs_ocr_and_a_fixed_profile_refuses_it(self):
        with self.assertRaisesRegex(ValueError, "needs OCR"):
            self.extract(lambda image: reading(), upright_page(), ocr=False, ocr_try_turns=True)
        with self.assertRaisesRegex(ValueError, "fixes"):
            self.extract(lambda image: reading(), upright_page(), profile="fast-mix-v3", ocr_capture_type="phone", ocr_try_turns=True)


if __name__ == "__main__":
    unittest.main()
