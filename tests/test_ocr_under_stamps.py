"""``ocr_under_stamps``: ink of a stamp, a coloured pen or shading over the print is taken out before reading."""
from __future__ import annotations

import unittest
from io import BytesIO
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

import heocr
from heocr.contract import Block, Line
from heocr.ocr.overprint import coalesce, covered, stamp_lines, take_out
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord

WIDTH, HEIGHT = 1200, 900
WORD = (700, 300, 980, 336)


def print_lines(pen, fill=20, thin=False):
    """Invented print: rows of upright strokes with a roof."""
    for y in range(100, 820, 100):
        for x in range(1100, 150, -36):
            wide = 1 if thin else 5
            pen.rectangle((x - 24, y, x - 24 + wide, y + 36), fill=fill)
            pen.rectangle((x - 24, y, x, y + wide), fill=fill)


def stamp(pen, ink=150, box=(660, 260, 1020, 420)):
    pen.rectangle(box, outline=ink, width=8)
    for k in range(6):
        pen.rectangle((box[0] + 40 + 50 * k, box[1] + 90, box[0] + 70 + 50 * k, box[1] + 100), fill=ink)
        pen.rectangle((box[0] + 40 + 50 * k, box[1] + 90, box[0] + 46 + 50 * k, box[1] + 120), fill=ink)


def page(over=stamp, mode="L", **options):
    """The print, with the other ink multiplied over it, as a stamp's is."""
    base = Image.new("L", (WIDTH, HEIGHT), 248)
    print_lines(ImageDraw.Draw(base), **options)
    if over is None:
        return base.convert(mode)
    top = Image.new(mode, (WIDTH, HEIGHT), 255 if mode == "L" else (255, 255, 255))
    over(ImageDraw.Draw(top))
    under = np.asarray(base.convert(mode)).astype(np.float32)
    return Image.fromarray((under * np.asarray(top).astype(np.float32) / 255).astype(np.uint8))


class TakeOutTest(unittest.TestCase):
    def test_a_pale_stamp_goes_and_the_print_stays(self):
        image = page()
        clean, places = take_out(image, 300)
        self.assertEqual(len(places), 1)
        bare = np.asarray(page(None)).astype(int)
        there = np.asarray(clean).astype(int)
        self.assertLess(np.abs(there - bare)[250:430, 650:1030].mean(), 4)
        self.assertTrue((there[bare < 60] < 80).all())
        self.assertLess(np.asarray(image)[262, 800], 160)  # the caller's image is left as it was

    def test_a_blue_stamp_on_a_colour_scan(self):
        clean, places = take_out(page(lambda pen: stamp(pen, ink=(70, 90, 200)), "RGB"), 300)
        self.assertEqual(len(places), 1)
        self.assertGreater(np.asarray(clean)[262:266, 800].min(), 235)

    def test_with_colour_only_grey_ink_stays(self):
        for image in (page(), page(lambda pen: pen.rectangle((660, 285, 1020, 350), fill=190))):
            self.assertIs(take_out(image, 300, grey=False)[0], image)
        blue = page(lambda pen: stamp(pen, ink=(70, 90, 200)), "RGB")
        clean, places = take_out(blue, 300, grey=False)
        self.assertEqual(len(places), 1)
        self.assertGreater(np.asarray(clean)[262:266, 800].min(), 235)
        self.assertTrue((np.asarray(clean).astype(int)[np.asarray(page(None)) < 60] < 80).all())

    def test_a_large_coloured_stamp_that_catches_one_letter(self):
        def corner(pen):
            pen.ellipse((20, 330, 420, 730), outline=(70, 90, 200), width=14)
        base = Image.new("L", (WIDTH, HEIGHT), 248)
        pen = ImageDraw.Draw(base)
        for x in range(1100, 380, -36):
            pen.rectangle((x - 24, 500, x - 19, 536), fill=20)
            pen.rectangle((x - 24, 500, x, 505), fill=20)
        top = Image.new("RGB", (WIDTH, HEIGHT), (255, 255, 255))
        corner(ImageDraw.Draw(top))
        both = Image.fromarray((np.asarray(base.convert("RGB")).astype(np.float32) * np.asarray(top) / 255).astype(np.uint8))
        clean, places = take_out(both, 300, grey=False)
        self.assertEqual(len(places), 1)
        self.assertGreater(np.asarray(clean)[330:345, 215:225].min(), 225)

    def test_shading_goes(self):
        clean, places = take_out(page(lambda pen: pen.rectangle((660, 285, 1020, 350), fill=190)), 300)
        self.assertEqual(len(places), 1)
        self.assertGreater(int(np.median(np.asarray(clean)[285:350, 660:1020])), 235)

    def test_what_crosses_no_print_stays(self):
        image = page(lambda pen: stamp(pen, box=(660, 845, 1020, 895)))
        self.assertIs(take_out(image, 300)[0], image)

    def test_thin_print_pale_print_black_ink_and_blank_pages_stay(self):
        for image in (page(None), page(None, thin=True, fill=110), page(None, fill=120), page(lambda pen: stamp(pen, ink=10)),
                      Image.new("L", (WIDTH, HEIGHT), 240), Image.new("RGB", (WIDTH, HEIGHT), (150, 180, 230))):
            self.assertIs(take_out(image, 300)[0], image)

    def test_a_page_with_worn_print_is_left_alone(self):
        base = page()
        worn = np.asarray(base).astype(np.float32)
        for top, left in ((90, 150), (290, 500), (500, 200), (690, 700)):  # letters pale to the core, here and there
            part = np.s_[top:top + 60, left:left + 330]
            worn[part] = 248 - (248 - worn[part]) * 0.5
        image = Image.fromarray(worn.astype(np.uint8))
        self.assertIs(take_out(image, 300)[0], image)

    def test_what_the_stamp_says_is_read_on_its_own(self):
        image = page()
        clean, places = take_out(image, 300)
        engine = mock.Mock()
        engine.recognize.return_value = OcrResult([OcrLine("התקבל בדואר", [5, 5, 90, 30], [93.0, 91.0]), OcrLine("קנ", [5, 40, 20, 60], [95.0]),
                                                   OcrLine("מרכזים", [5, 70, 90, 90], [60.0])])
        lines = stamp_lines(engine, image, clean, places, 300)
        self.assertEqual([l.text for l in lines], ["התקבל בדואר"])
        self.assertEqual(lines[0].bbox[0], 5 + places[0].bbox[0])

    def test_unsure_words_under_it_are_reported(self):
        _, places = take_out(page(), 300)
        words = [OcrWord("ברור", [700, 300, 800, 336], 92.0), OcrWord("מעורפל", [820, 300, 980, 336], 41.0), OcrWord("רחוק", [200, 300, 300, 336], 30.0)]
        self.assertEqual(covered([OcrLine("", [200, 300, 980, 336], [], words=words)], places), [[820, 300, 980, 336]])


class ReconcileTest(unittest.TestCase):
    @staticmethod
    def block(texts, *, stamp=False, y=0):
        lines = [Line(text, [10, top, 110, top + 15]) for text, top in zip(texts, (y, y + 20))]
        flags = ["ocr_stamp_text"] if stamp else ["covered_by_stamp"]
        return Block("text", "\n".join(texts), source="ocr", lines=lines, flags=flags,
                     ocr={"mean_confidence": 95 if stamp else 60})

    def test_complete_confident_read_replaces_the_weak_read_in_place(self):
        weak = self.block(["דוח אדמ", "בדיקה חורשית 34"])
        strong = self.block(["דוח אדם", "בדיקה חודשית 34"], stamp=True, y=1)
        other = Block("text", "טקסט נפרד")
        raw = [OcrLine(line.text, line.bbox, [62]) for line in weak.lines]
        found, removed = coalesce([weak, other], [strong], raw, 1)
        self.assertEqual(found, [strong, other])
        self.assertEqual(removed, len("".join(weak.text.split())))
        self.assertIn("ocr_stamp_text_reconciled", strong.flags)

    def test_distinct_or_ambiguous_ink_keeps_both_readings(self):
        weak = self.block(["דוח אדמ", "בדיקה חורשית 34"])
        raw = [OcrLine(line.text, line.bbox, [62]) for line in weak.lines]
        similar = self.block(["דוח אדם", "בדיקה חודשית 34"], stamp=True)
        controls = (
            (self.block(["דוח אדם", "בדיקה חודשית 43"], stamp=True), raw),
            (self.block(["חתימת עובד", "התקבל בעירייה 34"], stamp=True), raw),
            (self.block(["דוח אדם", "בדיקה חודשית 34"], stamp=True, y=6), raw),
            (similar, [OcrLine(line.text, line.bbox, [90]) for line in weak.lines]),
        )
        for stamp, source in controls:
            with self.subTest(stamp=stamp.text):
                self.assertEqual(coalesce([weak], [stamp], source, 1), ([weak, stamp], 0))
        self.assertEqual(coalesce([weak, weak], [similar], raw, 1), ([weak, weak, similar], 0))


class ReaderTest(unittest.TestCase):
    def extract(self, image=None, kind="PNG", **options):
        seen = []

        def recognize(image, dpi=None, psm=None, **_):
            seen.append(image.copy())
            if psm == 6:
                return OcrResult([OcrLine("התקבל בדואר", [5, 5, 90, 30], [93.0, 91.0], words=[OcrWord("התקבל", [50, 5, 90, 30], 93.0), OcrWord("בדואר", [5, 5, 45, 30], 91.0)])])
            return OcrResult([OcrLine("שולחן", list(WORD), [50.0], words=[OcrWord("שולחן", list(WORD), 50.0)])])
        engine = mock.Mock(lang="heb", psm=3, version="tesseract invented", route=None, failures=0)
        engine.recognize.side_effect = recognize
        body = BytesIO()
        (image or page()).save(body, kind, dpi=(300, 300))
        with mock.patch("heocr.pdf.reader.engine_for", return_value=engine), \
             mock.patch("heocr.pdf.reader.number_engine_for", return_value=None):
            doc = heocr.extract(body.getvalue(), check_numbers=False, ocr_recover_lines=False, **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc, seen[0]

    def test_turned_off_the_reader_sees_the_stamp(self):
        doc, seen = self.extract(ocr_under_stamps=False)
        self.assertLess(np.asarray(seen.convert("L"))[262, 800], 160)
        self.assertNotIn("ocr_under_stamps_read", doc.pages[0].flags)

    def test_when_asked_it_reads_without_it_and_says_so(self):
        doc, seen = self.extract(ocr_under_stamps=True)
        self.assertGreater(np.asarray(seen.convert("L"))[262, 800], 235)
        self.assertIn("ocr_under_stamps_read", doc.pages[0].flags)
        self.assertTrue(any("ocr_stamp_text" in b.flags and "התקבל" in b.text for b in doc.blocks))
        self.assertTrue(any("covered_by_stamp" in b.flags for b in doc.blocks))
        self.assertEqual(len(doc.pages[0].signals["ocr_under_stamps"]["unsure"]), 1)
        self.assertNotIn("covered_by_stamp", [u.reason for u in doc.unread])  # it was read: nothing is missing

    def test_colour_is_a_choice_of_its_own(self):
        doc, seen = self.extract(ocr_under_stamps="colour")
        self.assertLess(np.asarray(seen.convert("L"))[262, 800], 160)  # a grey stamp stays
        self.assertEqual(doc.options["ocr"]["under_stamps"], "colour")
        with self.assertRaisesRegex(ValueError, "colour"):
            self.extract(ocr_under_stamps="grey")

    def test_a_coloured_stamp_on_an_image_file(self):
        """An image file is read in grey levels: the colour comes from the file itself, whatever its format."""
        blue = page(lambda pen: stamp(pen, ink=(70, 90, 200)), "RGB")
        for image, kind in ((blue, "PNG"), (blue, "JPEG"), (blue.convert("RGBA"), "PNG"), (blue.convert("P", palette=Image.Palette.ADAPTIVE), "PNG")):
            doc, seen = self.extract(image=image, kind=kind, ocr_under_stamps="colour")
            self.assertGreater(np.asarray(seen.convert("L"))[262, 800], 225, (kind, image.mode))
            self.assertIn("ocr_under_stamps_read", doc.pages[0].flags)

    def test_the_option_needs_ocr_and_a_fixed_profile_refuses_it(self):
        with self.assertRaisesRegex(ValueError, "needs OCR"):
            self.extract(ocr=False, ocr_under_stamps=True)
        with self.assertRaisesRegex(ValueError, "fixes"):
            self.extract(profile="fast-mix-v3", ocr_capture_type="phone", ocr_under_stamps=True)


if __name__ == "__main__":
    unittest.main()


class StampPhoneTest(unittest.TestCase):
    def sample(self, *, original="+99-5-1234567", second="+99-5-1234568", confidence=.995,
               confirm=None, label="Tel.", stop=lambda: False):
        from heocr.ocr.crnn import LineReading
        from heocr.ocr.overprint import check_stamp_phone

        image = Image.new("RGB", (500, 120), "white")
        ImageDraw.Draw(image).text((100, 40), second, fill="blue")
        words = [OcrWord(label, [20, 40, 80, 72], 96), OcrWord(original, [100, 40, 380, 72], 91)]
        line = OcrLine(label + " " + original, [20, 40, 380, 72], [96, 91], words=words)
        reader = mock.Mock()
        reader.read_many.return_value = [LineReading(second, ((second.split("-")[-1], confidence),), confidence=.999)]
        engine = mock.Mock()
        word = OcrWord(confirm or second, [8, 8, 288, 40], 92)
        engine.recognize.return_value = OcrResult([OcrLine(word.text, word.bbox, words=[word])])
        check_stamp_phone([line, line], image, engine, reader, 2, stop)
        self.assertLessEqual(reader.read_many.call_count, 1)
        self.assertLessEqual(engine.recognize.call_count, 1)
        return line

    def test_confirm_one_digit_and_record_both_readings_in_page_coordinates(self):
        line = self.sample()
        self.assertEqual(line.text, "Tel. +99-5-1234568")
        self.assertEqual(line.words[-1].text, "+99-5-1234568")
        self.assertEqual(line.numbers_replaced, 1)
        self.assertEqual(line.number_readings, [{
            "first": "+99-5-1234567", "second": "+99-5-1234568",
            "first_confidence": 91, "second_confidence": 99.5,
            "second_model": "crnn", "bbox": [50, 20, 190, 36], "used": True,
        }])

    def test_no_change_without_two_votes_or_for_different_prefix_and_format(self):
        for options in (dict(confidence=.7), dict(confirm="+99-5-1234560"), dict(label="Ref."),
                        dict(second="+99-5-1234500"), dict(second="+99-5-123456"),
                        dict(second="+99-4-1234567"), dict(second="99-5-1234567"),
                        dict(second="+99-5-123456?"), dict(stop=lambda: True)):
            with self.subTest(options=options):
                line = self.sample(**options)
                self.assertEqual(line.words[-1].text, "+99-5-1234567")
                self.assertFalse(line.number_readings)
