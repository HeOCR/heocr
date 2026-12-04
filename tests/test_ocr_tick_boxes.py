"""``ocr_tick_boxes``: printed tick boxes come out as ☐, ☑ and ☒ at their place; letters that look like frames stay."""
from __future__ import annotations

import unittest
from io import BytesIO
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from heocr.ocr import tickboxes
from heocr.ocr.shallow_skew import Layout
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.ocr.tickboxes import TickBox, find_boxes, put_back, without_boxes
from heocr.paragraphs import _MARKER

WIDTH, HEIGHT = 1200, 500
SIDE = 44


def letters(pen, right, y, n, height=26):
    """``n`` invented letters, right to left: upright strokes with a roof, a word's usual spacing."""
    for k in range(n):
        x = right - k * 26
        pen.rectangle((x - 20, y, x - 16, y + height), fill=20)
        pen.rectangle((x - 20, y, x, y + 4), fill=20)
        pen.rectangle((x - 4, y, x, y + height), fill=20)


def box(pen, x, y, mark=None, side=SIDE, line=3):
    pen.rectangle((x, y, x + side, y + side), outline=20, width=line)
    if mark == "x":
        pen.line((x + 9, y + 9, x + side - 9, y + side - 9), fill=20, width=5)
        pen.line((x + 9, y + side - 9, x + side - 9, y + 9), fill=20, width=5)
    if mark == "v":
        pen.line((x + 10, y + 24, x + 19, y + side - 10, x + side - 8, y + 10), fill=20, width=5)


def sheet(draw, paper=245, size=(WIDTH, HEIGHT)):
    image = Image.new("L", size, paper)
    draw(ImageDraw.Draw(image))
    return image


def row(pen):
    box(pen, 1000, 100)
    letters(pen, 980, 110, 4)
    box(pen, 760, 100, "x")
    letters(pen, 740, 110, 4)
    box(pen, 520, 100, "v")
    letters(pen, 500, 110, 4)


class FindTest(unittest.TestCase):
    def test_empty_crossed_and_ticked(self):
        found = find_boxes(sheet(row), 300)
        self.assertEqual([(b.state, b.bbox[0]) for b in found], [("☑", 520), ("☒", 760), ("☐", 1000)])

    def test_circles(self):
        def circles(pen):
            pen.ellipse((1000, 100, 1048, 148), outline=20, width=3)
            letters(pen, 980, 110, 4)
            pen.ellipse((760, 100, 808, 148), outline=20, width=3)
            pen.line((772, 112, 796, 136), fill=20, width=5)
            pen.line((772, 136, 796, 112), fill=20, width=5)
            letters(pen, 740, 110, 4)
        self.assertEqual([(b.state, b.shape) for b in find_boxes(sheet(circles), 300)], [("☒", "round"), ("☐", "round")])

    def test_at_200_dpi_the_boxes_are_the_same(self):
        small = sheet(row).resize((WIDTH * 2 // 3, HEIGHT * 2 // 3), Image.Resampling.LANCZOS)
        found = find_boxes(small, 200)
        self.assertEqual([b.state for b in found], ["☑", "☒", "☐"])
        self.assertAlmostEqual(found[2].bbox[0], 667, delta=3)

    def test_a_closed_letter_in_a_word_stays(self):
        def word(pen):
            letters(pen, 1000, 110, 3)
            pen.rectangle((898, 110, 924, 136), outline=20, width=4)  # the last letter: closed, as tall and as heavy
        self.assertEqual(find_boxes(sheet(word), 300), [])

    def test_a_closed_letter_in_spaced_out_type_stays(self):
        def title(pen):
            for k in range(6):
                letters(pen, 1000 - 70 * k, 110, 1)
            pen.rectangle((554, 110, 580, 136), outline=20, width=4)
        self.assertEqual(find_boxes(sheet(title), 300), [])

    def test_small_thin_frames_count_only_in_company(self):
        def small(pen, second=True):
            box(pen, 1000, 108, side=29, line=2)
            letters(pen, 975, 110, 4)
            if second:
                box(pen, 780, 108, side=29, line=2)
                letters(pen, 755, 110, 4)
        self.assertEqual(len(find_boxes(sheet(small), 300)), 2)
        self.assertEqual(find_boxes(sheet(lambda pen: small(pen, False)), 300), [])

    def test_table_cells_rows_of_digit_boxes_blocks_and_lone_frames_stay(self):
        def other(pen):
            for k in range(6):
                pen.rectangle((600 + 60 * k, 60, 660 + 60 * k, 120), outline=20, width=3)  # boxes that share their sides
            letters(pen, 1150, 80, 3)
            pen.rectangle((1000, 200, 1044, 244), fill=20)  # a printed block
            letters(pen, 980, 210, 4)
            box(pen, 100, 400)  # no print beside it
            pen.rectangle((300, 180, 760, 300), outline=20, width=3)
        self.assertEqual(find_boxes(sheet(other), 300), [])

    def test_a_dense_mark_counts_only_in_company(self):
        def dense(pen, x):
            box(pen, x, 100)
            pen.rectangle((x + 10, 110, x + 34, 122), fill=20)
            pen.rectangle((x + 20, 121, x + 26, 133), fill=20)
            letters(pen, x - 20, 110, 4)
        self.assertEqual(find_boxes(sheet(lambda pen: dense(pen, 1000)), 300), [])  # the corner mark of a print sheet

        def with_another(pen):
            dense(pen, 1000)
            box(pen, 760, 100)
            letters(pen, 740, 110, 4)
        self.assertEqual(len(find_boxes(sheet(with_another), 300)), 2)

    def test_a_tick_that_leaves_the_box_at_a_corner(self):
        """It makes the top edge look longer than the bottom one."""
        def ticked(pen):
            row(pen)
            box(pen, 280, 100)
            pen.line((288, 124, 299, 140, 338, 92), fill=20, width=6)
            letters(pen, 260, 110, 4)
        self.assertEqual([(b.state, b.bbox[0]) for b in find_boxes(sheet(ticked), 300)], [("☑", 280), ("☑", 520), ("☒", 760), ("☐", 1000)])

    def test_a_box_scribbled_full_counts_beside_an_empty_one(self):
        def full(pen, empty=True):
            box(pen, 1000, 100)
            for y in range(108, 138, 7):
                pen.line((1009, y, 1039, y + 3), fill=20, width=5)
            letters(pen, 980, 110, 4)
            if empty:
                box(pen, 760, 100)
                letters(pen, 740, 110, 4)
        found = find_boxes(sheet(full), 300)
        self.assertEqual([b.bbox[0] for b in found], [760, 1000])
        self.assertEqual(found[0].state, "☐")
        self.assertIn(found[1].state, ("☑", "☒"))
        self.assertEqual(find_boxes(sheet(lambda pen: full(pen, False)), 300), [])  # a printed block

    def test_a_box_a_little_low_for_its_letters_counts_when_a_sure_one_is_like_it(self):
        def low(pen, sure=True):
            box(pen, 1000, 100)
            letters(pen, 980, 108, 4, height=41)  # tall letters
            if sure:
                box(pen, 1000, 300)
                letters(pen, 980, 310, 4)
        self.assertEqual(len(find_boxes(sheet(low), 300)), 2)
        self.assertEqual(find_boxes(sheet(lambda pen: low(pen, False)), 300), [])

    def test_digits_in_separate_boxes_are_not_marks(self):
        def number(pen, boxes):
            for k in range(boxes):
                box(pen, 700 + 62 * k, 100)
                pen.line((715 + 62 * k, 112, 733 + 62 * k, 112, 720 + 62 * k, 136), fill=20, width=4)
            letters(pen, 1150, 110, 4)
            letters(pen, 660, 110, 4)
        for boxes in (2, 3, 5):
            with self.subTest(boxes=boxes):
                self.assertEqual(find_boxes(sheet(lambda pen: number(pen, boxes)), 300), [])

    def test_a_texture_and_a_blank_page(self):
        import random

        noise = Image.frombytes("L", (600, 600), random.Random(1).randbytes(360_000))
        self.assertEqual(find_boxes(noise, 300), [])
        self.assertEqual(find_boxes(Image.new("L", (600, 600), 200), 300), [])

    def test_the_frames_are_painted_out_and_the_image_given_is_left(self):
        image = sheet(row)
        cleaned = without_boxes(image, find_boxes(image, 300), 300)
        self.assertGreater(cleaned.crop((990, 90, 1056, 156)).getextrema()[0], 235)
        self.assertLess(image.crop((990, 90, 1056, 156)).getextrema()[0], 30)
        self.assertLess(cleaned.crop((880, 100, 985, 140)).getextrema()[0], 30)


def line(*words):
    made = [OcrWord(text, [float(x0), 105.0, float(x1), 140.0], 90.0) for text, x0, x1 in words]
    return OcrLine(" ".join(w.text for w in made), [min(w.bbox[0] for w in made), 105.0, max(w.bbox[2] for w in made), 140.0],
                   [90.0] * len(made), words=made)


class PutBackTest(unittest.TestCase):
    BOXES = [TickBox((1000, 100, 1044, 144), "☐", 0.0, "square"), TickBox((760, 100, 804, 144), "☒", 0.2, "square")]

    def test_before_their_options_in_a_hebrew_line(self):
        out = put_back(OcrResult([line(("סוג:", 1060, 1130), ("חדש", 900, 985), ("ישן", 660, 745))]), self.BOXES, 300)
        self.assertEqual(out.lines[0].text, "סוג: ☐ חדש ☒ ישן")
        self.assertEqual(len(out.lines[0].confidences), 5)
        self.assertEqual([w.text for w in out.lines[0].words if w.inserted], ["☐", "☒"])  # a line model leaves such a line alone

    def test_two_pieces_either_side_of_a_box_are_one_line(self):
        out = put_back(OcrResult([line(("סוג:", 1060, 1130), ("חדש", 820, 985)), line(("ישן", 660, 745))]), self.BOXES, 300)
        self.assertEqual([l.text for l in out.lines], ["סוג: ☐ חדש ☒ ישן"])

    def test_tilted_box_joins_the_same_row_with_source_coordinates(self):
        option = line(("חדש", 995, 1070))
        option.bbox = [995, 119.0, 1070, 151.0]
        option.words[0].bbox = option.bbox[:]
        tick = TickBox((745, 90, 780, 125), "☑", 0.2, "square")
        reading = OcrResult([option])
        self.assertEqual([row.text for row in put_back(reading, [tick], 300).lines], ["חדש", "☑"])
        after = put_back(reading, [tick], 300, place=Layout(0.85, 900).box)
        self.assertEqual([row.text for row in after.lines], ["חדש ☑"])
        self.assertEqual(after.lines[0].words[-1].bbox, [745.0, 90.0, 780.0, 125.0])
        self.assertEqual(after.lines[0].bbox, [745, 90, 1070, 151.0])

    def test_an_english_line_reads_left_to_right(self):
        out = put_back(OcrResult([line(("new", 820, 900), ("old", 1060, 1130))]), self.BOXES, 300)
        self.assertEqual(out.lines[0].text, "☒ new ☐ old")

    def test_an_unsure_box_gets_no_sign_and_a_box_far_from_text_its_own_line(self):
        unsure = [TickBox((1000, 100, 1044, 144), None, 0.04, "square")]
        reading = OcrResult([line(("חדש", 900, 985))])
        self.assertEqual(put_back(reading, unsure, 300).lines[0].text, "חדש")
        far = [TickBox((1000, 400, 1044, 444), "☑", 0.2, "square")]
        self.assertEqual([l.text for l in put_back(reading, far, 300).lines], ["חדש", "☑"])


class ReaderTest(unittest.TestCase):
    def extract(self, **options):
        reading = OcrResult([line(("חדש", 900, 985), ("ישן", 660, 745), ("אחר", 420, 505))])
        engine = mock.Mock(lang="heb", psm=3, version="tesseract invented", route=None, failures=0)
        engine.recognize.return_value = reading
        body = BytesIO()
        sheet(row).save(body, "PNG", dpi=(300, 300))
        with mock.patch("heocr.pdf.reader.engine_for", return_value=engine), \
             mock.patch("heocr.pdf.reader.number_engine_for", return_value=None):
            doc = heocr.extract(body.getvalue(), check_numbers=False, ocr_recover_lines=False, **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    def test_on_by_default(self):
        doc = self.extract()
        self.assertIn("☐ חדש ☒ ישן ☑ אחר", " ".join(b.text for b in doc.blocks))
        self.assertNotIn("tick_boxes", doc.options["ocr"])

    def test_turned_off(self):
        doc = self.extract(ocr_tick_boxes=False)
        self.assertNotIn("☐", doc.blocks[0].text)
        self.assertNotIn("ocr_checkboxes", doc.pages[0].signals)
        self.assertIs(doc.options["ocr"]["tick_boxes"], False)

    def test_the_signs_the_flag_and_the_counts(self):
        doc = self.extract(ocr_tick_boxes=True)
        self.assertIn("☐ חדש ☒ ישן ☑ אחר", " ".join(b.text for b in doc.blocks))
        self.assertTrue(any("ocr_checkbox" in b.flags for b in doc.blocks))
        found = doc.pages[0].signals["ocr_checkboxes"]
        self.assertEqual((found["empty"], found["marked"], found["unsure"]), (1, 2, 0))

    def test_an_unsure_box_is_reported(self):
        with mock.patch.object(tickboxes, "_state", return_value=(None, 0.04)):
            doc = self.extract(ocr_tick_boxes=True)
        self.assertEqual([u.reason for u in doc.unread if u.reason == "checkbox_state_unsure"], ["checkbox_state_unsure"] * 3)

    def test_the_option_needs_ocr_and_a_fixed_profile_refuses_it(self):
        with self.assertRaisesRegex(ValueError, "needs OCR"):
            self.extract(ocr=False, ocr_tick_boxes=True)
        with self.assertRaisesRegex(ValueError, "fixes"):
            self.extract(profile="fast-mix-v3", ocr_capture_type="phone", ocr_tick_boxes=True)


class ParagraphTest(unittest.TestCase):
    def test_a_line_that_starts_with_a_box_is_a_list_item(self):
        for sign in "☐☑☒":
            self.assertTrue(_MARKER.match(f"{sign} אפשרות"))


if __name__ == "__main__":
    unittest.main()
