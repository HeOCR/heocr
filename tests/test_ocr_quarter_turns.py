"""``ocr_try_turns``: a page on its side or its head is turned when, and only when, a turned reading is far better
(drawn pages and a scripted engine, no Tesseract). Invented text only."""

import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw, ImageFont

import heocr
from heocr.contract import Block, Cell, Line, Unread
from heocr.ocr import orientation, wayup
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


FONTS = ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf", "C:/Windows/Fonts/arial.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
PLAIN = ("החתול ישן על הספסל", "בגינה פרח עץ לימון", "הילדה קראה סיפור קצר", "הרוח נשבה מן הים", "סבא תיקן את השעון")
POINTED = ("הֶחָתוּל יָשֵׁן עַל הַסַּפְסָל", "בַּגִּנָּה פָּרַח עֵץ לִימוֹן", "הַיַּלְדָּה קָרְאָה סִפּוּר קָצָר", "הָרוּחַ נָשְׁבָה מִן הַיָּם", "סַבָּא תִּקֵּן אֶת הַשָּׁעוֹן")


def lines_page(size=(1200, 1600)):
    """Rows of short dark bars, as words in lines."""
    image = Image.new("L", size, 255)
    draw = ImageDraw.Draw(image)
    for row, top in enumerate(range(120, size[1] - 120, 48)):
        left = 100
        for word in range(40):
            width = 40 + 17 * ((row * 7 + word * 5) % 5)
            if left + width > size[0] - 100:
                break
            for x in range(left, left + width, 12):  # letters
                draw.rectangle((x, top, x + 7, top + 20), fill=0)
            left += width + 16
    return image


class SkipSidesTest(unittest.TestCase):
    def tried(self, page, **options):
        engine = mock.Mock(lang="heb", psm=3)
        engine.recognize.side_effect = lambda *_, **__: JUNK
        self.assertEqual(orientation.best_turn(engine, page, 300, **options)[0], 0)
        return engine.recognize.call_count

    def test_only_upside_down_is_tried_when_the_lines_run_across(self):
        page = lines_page()
        self.assertEqual((self.tried(page), self.tried(page, skip_sides=True)), (4, 2))

    def test_a_page_on_its_side_is_tried_at_every_turn(self):
        for degrees in (90, 270):
            for tilt in (0, 8):
                side = orientation.turned(lines_page(), degrees).rotate(tilt, fillcolor=255)
                with self.subTest(degrees=degrees, tilt=tilt):
                    self.assertEqual(self.tried(side, skip_sides=True), 4)

    def test_a_narrow_strip_and_an_empty_page_are_tried_at_every_turn(self):
        with mock.patch.object(orientation, "lines_run_across", return_value=True):
            self.assertEqual(self.tried(Image.new("L", (1280, 98), 255), skip_sides=True), 4)
            self.assertEqual(self.tried(Image.new("L", (98, 1280), 255), skip_sides=True), 4)
            line = lines_page((1280, 300)).crop((0, 110, 1280, 150))  # one line, tilted on a wider background
            for degrees in (0, 90, 270):
                tilted = (orientation.turned(line, degrees) if degrees else line).rotate(10, expand=True, fillcolor=255)
                self.assertGreater(min(tilted.size), orientation.STRIP * max(tilted.size))
                self.assertEqual(self.tried(tilted, skip_sides=True), 4)
        self.assertEqual(self.tried(Image.new("L", (1200, 1600), 255), skip_sides=True), 4)


class LessSureTurnTest(unittest.TestCase):
    """A turn that reads far better than the page as it stands and still not surely, as pointed print does."""

    def turn(self, scores, *, good=40, confidence=61.0, first=2):
        """``best_turn`` of a page on its head whose turned reading has ``good`` sure words, averaging ``confidence``, in five
        lines, for which the classifier's scores are ``scores``."""
        page = orientation.turned(upright_page(), 180)

        def sheet(sure, unsure, mean):
            each = [90.0] * sure + [(mean * (sure + unsure) - 90.0 * sure) / unsure] * unsure
            lines = [reading(box=(60, 90 + 60 * k, 500, 120 + 60 * k), count=(sure + unsure) // 5).lines[0] for k in range(5)]
            for k, line in enumerate(lines):
                line.confidences[:] = each[k::5]
            return OcrResult(lines)

        def answer(image):
            on_its_feet = image.size == page.size and image.getpixel((MARK[0] + 5, MARK[1] + 5)) < 128
            return sheet(good, 60, confidence) if on_its_feet else sheet(first, 98, 24.0)

        engine = mock.Mock(lang="heb", psm=3)
        engine.recognize.side_effect = lambda image, *a, **k: answer(image)
        self.asked, components = [], {}
        with mock.patch.object(wayup, "scores", side_effect=lambda cuts: self.asked.extend(cuts) or scores):
            degrees, _, result = orientation.best_turn(engine, page, 300, components=components)
        self.components = components
        return degrees

    def test_it_is_taken_when_its_lines_are_seen_to_stand(self):
        self.assertEqual(self.turn([-4.0] * 5), 180)
        self.assertEqual([cut.size for cut in self.asked], [(440, 30)] * 5)
        self.assertEqual(list(self.components), ["orientation:orient-v1.onnx"])

    def test_it_is_left_when_they_are_not(self):
        for scores in ([4.0] * 5, [-4.0, 4.0, -4.0, 4.0, -4.0], [-0.2] * 5):
            with self.subTest(scores=scores):
                self.assertEqual(self.turn(scores), 0)

    def test_the_lines_shapes_do_not_replace_the_reading(self):
        self.assertEqual(self.turn([-4.0] * 5, first=20), 0)  # not three times as many sure words
        self.assertEqual(self.asked, [])

    def test_a_sure_turn_does_not_ask(self):
        self.assertEqual(self.turn([4.0] * 5, confidence=75.0), 180)
        self.assertEqual((self.asked, self.components), ([], {}))

    def test_drawn_lines_plain_and_pointed_are_seen_to_stand_and_on_their_heads(self):
        path = next((path for path in FONTS if Path(path).exists()), None)
        if path is None:
            self.skipTest("no font with Hebrew letters here")
        font = ImageFont.truetype(path, 44, layout_engine=ImageFont.Layout.BASIC)
        for name, texts in (("plain", PLAIN), ("pointed", POINTED)):
            page = Image.new("L", (900, 700), 255)
            boxes = []
            for k, text in enumerate(texts):
                x, y = 840.0, 60 + 120 * k
                for ch in text:  # right to left, each mark at its letter
                    if "\u0591" <= ch <= "\u05c7" and ch != "\u05be":
                        ImageDraw.Draw(page).text((x + width / 2, y), ch, font=font, fill=0, anchor="ma")
                        continue
                    width = font.getlength(ch)
                    x -= width
                    ImageDraw.Draw(page).text((x, y), ch, font=font, fill=0)
                boxes.append((int(x) - 4, y - 4, 844, y + 64))
            on_head = [orientation.box_before_turn(box, 180, page.size) for box in boxes]
            for image, found, stands in ((page, boxes, True), (orientation.turned(page, 180), on_head, False)):
                with self.subTest(name, stands=stands):
                    result = OcrResult([reading(box=box, count=4).lines[0] for box in found])
                    self.assertIs(orientation._seen_to_stand(image, result, None), stands)


class PageStandsTest(unittest.TestCase):
    def block(self, words=12, confidence=92.0, box=(60, 90, 200, 120), kind="text"):
        ocr = {"words": words, "mean_confidence": confidence}
        if kind == "table":
            return Block(kind="table", cells=[[Cell("מילה")]], page=0, bbox=list(box), source="ocr", tool="t", ocr=ocr)
        line = Line(" ".join(["מילה"] * words), list(box))
        return Block(kind="text", text=line.text, page=0, bbox=list(box), lines=[line], source="ocr", tool="t", ocr=ocr)

    def test_a_page_stands_by_its_words_and_by_its_table_cells(self):
        self.assertTrue(orientation.page_stands([self.block()], False))
        self.assertTrue(orientation.page_stands([self.block(words=3, confidence=30.0), self.block(words=40, kind="table")], True))
        self.assertFalse(orientation.page_stands([self.block(confidence=40.0)], False))
        self.assertFalse(orientation.page_stands([self.block(box=(60, 90, 90, 400))], False))

    def test_a_page_with_little_on_it_is_looked_at_only_when_its_ink_is_unread(self):
        for blocks in ([], [self.block(words=2, confidence=20.0)]):
            self.assertTrue(orientation.page_stands(blocks, False))
            self.assertFalse(orientation.page_stands(blocks, True))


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
        self.assertEqual(engine.recognize.call_count, 5)  # read, tried at four turns (as it stands again), the chosen one reused

    def test_with_straightening_the_straightened_reading_is_not_read_again(self):
        engine_calls = []

        def answer(image):
            engine_calls.append(image.size)
            return reading()

        with mock.patch("heocr.pdf.reader.photo_skew_angle", return_value=12.0), \
             mock.patch("heocr.pdf.reader.skew_angle", return_value=0.0):  # no further deskew of the drawn page
            doc, engine = self.extract(answer, upright_page(), ocr_try_turns=True, ocr_straighten_photos=True)
        self.assertEqual(engine.recognize.call_count, 1)
        self.assertIn("ocr_photo_straightened", doc.pages[0].flags)
        self.assertNotIn("ocr_page_turned", doc.pages[0].flags)

    def test_photo_and_quarter_turns_use_the_original_straightened_canvas(self):
        image = upright_page()
        visited_sizes = []

        def answer(picture):
            visited_sizes.append(picture.size)
            # One confident word justifies a shallow photo turn. The quarter turn
            # gives a stronger reading on the landscape canvas.
            return reading(count=1) if picture.width < picture.height else reading()

        with mock.patch.object(reader, "photo_skew_angle", return_value=12.0), \
             mock.patch.object(reader, "skew_angle", return_value=0.0), \
             mock.patch.object(reader, "_unturn_photo_records", wraps=reader._unturn_photo_records) as map_photo:
            doc, _ = self.extract(answer, image, ocr_try_turns=True, ocr_straighten_photos=True)
        self.assertIn("ocr_photo_straightened", doc.pages[0].flags)
        self.assertIn("ocr_page_turned", doc.pages[0].flags)
        self.assertNotEqual(visited_sizes[0], visited_sizes[1])
        for actual, expected in zip(map_photo.call_args.args[5], visited_sizes[0], strict=True):
            self.assertAlmostEqual(actual, expected * doc.pages[0].width / image.width, delta=0.1)

    def upside_down(self):
        page = orientation.turned(upright_page(), 180)
        return page, lambda image: reading(box=MARK) if image.getpixel((MARK[0] + 5, MARK[1] + 5)) < 128 else JUNK

    def test_on_by_default_and_off_on_request(self):
        page, answer = self.upside_down()
        doc, _ = self.extract(answer, page)
        self.assertEqual(doc.pages[0].signals["ocr_page_turn_degrees"], 180)
        self.assertEqual([block.text for block in doc.blocks], [reading().lines[0].text])
        self.assertEqual(len(doc.pages), 1)
        self.assertNotIn("try_turns", doc.options["ocr"])
        doc, engine = self.extract(answer, page, ocr_try_turns=False)
        self.assertNotIn("ocr_page_turned", doc.pages[0].flags)
        self.assertIs(doc.options["ocr"]["try_turns"], False)

    def test_free_on_a_page_that_reads(self):
        _, off = self.extract(lambda image: reading(), upright_page(), ocr_try_turns=False)
        doc, on = self.extract(lambda image: reading(), upright_page())
        self.assertEqual(on.recognize.call_count, off.recognize.call_count)
        self.assertNotIn("ocr_page_turned", doc.pages[0].flags)

    def test_a_page_that_reads_badly_at_every_turn_stays_as_it_was(self):
        off, _ = self.extract(lambda image: JUNK, upright_page(), ocr_try_turns=False)
        on, engine = self.extract(lambda image: JUNK, upright_page())
        self.assertEqual([b.to_dict(0) for b in on.blocks], [b.to_dict(0) for b in off.blocks])
        self.assertEqual([p.to_dict() for p in on.pages], [p.to_dict() for p in off.pages])
        self.assertEqual([u.to_dict() for u in on.unread], [u.to_dict() for u in off.unread])

    def test_the_sides_are_skipped_only_on_request(self):
        doc, every = self.extract(lambda image: JUNK, lines_page())
        self.assertNotIn("skip_side_turns", doc.options["ocr"])
        doc, fewer = self.extract(lambda image: JUNK, lines_page(), ocr_skip_side_turns=True)
        self.assertIs(doc.options["ocr"]["skip_side_turns"], True)
        self.assertEqual(every.recognize.call_count - fewer.recognize.call_count, 2)
        with self.assertRaises(ValueError):
            self.extract(lambda image: JUNK, lines_page(), ocr_skip_side_turns=True, ocr_try_turns=False)

    def test_by_default_an_opt_in_reader_keeps_its_page(self):
        page, answer = self.upside_down()
        doc, _ = self.extract(answer, page, ocr_drop_leaders=True)
        self.assertNotIn("ocr_page_turned", doc.pages[0].flags)
        doc, _ = self.extract(answer, page, ocr_drop_leaders=True, ocr_try_turns=True)
        self.assertIn("ocr_page_turned", doc.pages[0].flags)

    def test_a_plain_second_reading_of_a_turned_page_gives_boxes_in_the_pages_own_coordinates(self):
        page, answer = self.upside_down()
        with mock.patch.object(reader, "PLAIN_REREAD_TIMES", 1.0), \
             mock.patch.object(reader, "_mostly_unread", side_effect=lambda record, unread: "ocr_page_turned" in record.flags):
            doc, _ = self.extract(answer, page)
        self.assertEqual(doc.pages[0].signals["ocr_plain_reread"], "kept")
        self.assertLessEqual({"ocr_page_turned", "ocr_plain_reread"}, set(doc.pages[0].flags))
        self.assertEqual(doc.pages[0].signals["ocr_page_turn_degrees"], 180)
        found = page.point(lambda v: 255 if v < 128 else 0).getbbox()
        for got, want in zip(doc.blocks[0].lines[0].bbox, found):
            self.assertAlmostEqual(got, want * 72 / 300, delta=0.1)

    def test_an_automatic_model_choice_is_made_from_the_turned_page(self):
        page, answer = self.upside_down()
        seen = []

        def observe(doc, image, result, dpi, last_page):
            seen.append((doc._route["pages"], result.mean_confidence))
            doc._route["pages"] += 1
            return False

        with mock.patch.object(reader.routes, "observe", side_effect=observe):
            doc, _ = self.extract(answer, page, ocr_model="auto")
        self.assertIn("ocr_page_turned", doc.pages[0].flags)
        self.assertEqual(seen, [(0, 25.0), (0, 92.0)])

    def test_the_option_needs_ocr_and_a_fixed_profile_refuses_it(self):
        with self.assertRaisesRegex(ValueError, "needs OCR"):
            self.extract(lambda image: reading(), upright_page(), ocr=False, ocr_try_turns=True)
        with self.assertRaisesRegex(ValueError, "fixes"):
            self.extract(lambda image: reading(), upright_page(), profile="fast-mix-v3", ocr_capture_type="phone", ocr_try_turns=True)


if __name__ == "__main__":
    unittest.main()
