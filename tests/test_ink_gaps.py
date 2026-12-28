from inspect import signature
import unittest

from PIL import Image, ImageDraw

from heocr import extract
from heocr.cli import _parser
from heocr.ocr.inkgaps import split_boxes
from heocr.ocr.tesseract import OcrLine, OcrWord


def columns(positions=(145, 210, 355, 445)):
    image = Image.new("L", (600, 250), 255)
    draw = ImageDraw.Draw(image)
    x0, x1, x2, x3 = positions
    lines = []
    for y in (55, 82, 109, 136):
        words = [OcrWord("פריט", [x2, y, x3, y + 10], 90),
                 OcrWord("-24.5", [x0, y, x1, y + 10], 90)]
        for word in words:
            left, top, right, bottom = word.bbox
            draw.rectangle((left, top, right - 1, bottom - 1), fill=0)
        lines.append(OcrLine("פריט -24.5", [x0, y, x3, y + 10], words=words))
    return image, lines


class InkGapTest(unittest.TestCase):
    def test_opt_in_in_api_and_cli(self):
        self.assertIsNone(signature(extract).parameters["ocr_ink_gap_split"].default)
        self.assertIsNone(_parser().parse_args(["invented.png"]).ocr_ink_gap_split)
        self.assertTrue(_parser().parse_args(["invented.png", "--ocr-ink-gap-split"]).ocr_ink_gap_split)
        self.assertIs(_parser().parse_args(["invented.png", "--no-ocr-ink-gap-split"]).ocr_ink_gap_split, False)

    def test_repeated_blank_gutter_splits_boxes_and_keeps_sign(self):
        image, lines = columns()
        parts, count = split_boxes(image, lines, 2)
        self.assertEqual(count, 4)
        self.assertEqual([line.text for line in parts], ["פריט", "-24.5"] * 4)
        self.assertEqual([part.words for part in parts], [[word] for line in lines for word in line.words])
        self.assertEqual([part.bbox for part in parts], [word.bbox for line in lines for word in line.words])

    def test_an_item_number_stays_with_its_text_in_a_column(self):
        for numbers in (("1.", "2.", "3.", "4."), ("א.", "ב.", "ג.", "ד.")):
            image, lines = columns()
            items = []
            for line, number in zip(lines, numbers):
                first, second = line.words
                words = [OcrWord(number, first.bbox, 90), OcrWord("פריט", second.bbox, 90)]
                items.append(OcrLine(f"{number} פריט", line.bbox, words=words))
            self.assertEqual(split_boxes(image, items, 2, whole_items=True), (items, 0))
            self.assertEqual(split_boxes(image, items, 2)[1], 4)
            sections = items + [OcrLine("פריט", [355, y, 445, y + 10], words=[OcrWord("פריט", [355, y, 445, y + 10], 90)])
                                for y in range(150, 240, 15)]  # few numbers among many lines are no list
            self.assertEqual(split_boxes(image, sections, 2, whole_items=True)[1], 4)
        image, lines = columns()  # words at the right end are no item numbers
        self.assertEqual(split_boxes(image, lines, 2, whole_items=True)[1], 4)

    def test_dark_print_bridging_the_gap_blocks_the_cut(self):
        image, lines = columns()
        ImageDraw.Draw(image).line((208, 60, 356, 60), fill=0, width=2)
        self.assertEqual(split_boxes(image, lines, 2), (lines, 0))

    def test_matching_rulings_support_a_narrower_cell_gap(self):
        image, lines = columns((145, 210, 225, 320))
        self.assertEqual(split_boxes(image, lines, 2), (lines, 0))
        draw = ImageDraw.Draw(image)
        for y in (40, 155):
            draw.line((90, y, 520, y), fill=0, width=2)
        parts, count = split_boxes(image, lines, 2)
        self.assertEqual(count, 4)
        self.assertEqual(len(parts), 8)

    def test_sustained_ruled_bands_keep_the_existing_table_path(self):
        image, lines = columns()
        draw = ImageDraw.Draw(image)
        for y in (40, 71, 99, 127, 155):
            draw.line((90, y, 520, y), fill=0, width=2)
        self.assertEqual(split_boxes(image, lines, 2), (lines, 0))

    def test_repeated_multiple_gutters_offer_a_table_to_the_existing_path(self):
        image = Image.new("L", (600, 250), 255)
        draw = ImageDraw.Draw(image)
        lines = []
        for y in (55, 82, 109, 136):
            words = [OcrWord(text, [x, y, x + 50, y + 10], 90)
                     for text, x in (("פריט", 400), ("-24.5", 225), ("נבחר", 75))]
            for word in words:
                draw.rectangle(word.bbox, fill=0)
            lines.append(OcrLine("פריט -24.5 נבחר", [75, y, 450, y + 10], words=words))
        self.assertEqual(split_boxes(image, lines, 2), (lines, 0))

    def test_preserves_a_line_with_number_checks(self):
        image, lines = columns()
        lines[0].number_readings.append({"first": "24.5", "second": "-24.5"})
        self.assertEqual(split_boxes(image, lines, 2), (lines, 0))
