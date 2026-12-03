"""Geometry of RTL editorial OCR, with no OCR engine or fonts in the tests."""
import unittest

from PIL import Image, ImageDraw

from heocr.ocr.magazine import editorial_order
from heocr.paragraphs import _eligible
from heocr.contract import Block, Line
from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf.ocrrows import TableRows


def line(right, y, value="טקסט רציף בין שורות", size=20):
    words = [OcrWord(word, [right - 37 * i - 29, y, right - 37 * i, y + size], 95)
             for i, word in enumerate(value.split())]
    return OcrLine(value, [words[-1].bbox[0], y, right, y + size], [95] * len(words), words=words)


def combined(lines):
    words = [word for ln in reversed(lines) for word in ln.words]
    return OcrLine(" ".join(word.text for word in words),
                   [lines[0].bbox[0], lines[0].bbox[1], lines[-1].bbox[2], lines[0].bbox[3]],
                   [95] * len(words), words=words)


class EditorialOrderTest(unittest.TestCase):
    def test_splits_lines_at_repeated_gutters_and_reads_right_first(self):
        image = Image.new("L", (800, 1100), 255)
        ImageDraw.Draw(image).rectangle((515, 720, 760, 845), fill=60)
        header = line(730, 45, "כותרת המתפרשת מעל כמה טורים", 35)
        lanes = [[line(x, 145 + i * 30, text) for i in range(6)] for x, text in (
            (225, "טקסט רציף בטור שמאל"), (465, "טקסט רציף בטור אמצע"), (730, "טקסט רציף בטור ימין"))]
        box = line(740, 760, "טקסט לבן במסגרת")
        footnote = line(710, 1000, "הערה בתחתית העמוד")
        page_number = line(100, 1050, "12")
        rows = [combined(group) for group in zip(*lanes)]
        order = editorial_order(image, [*rows, box, page_number, header, footnote])
        self.assertIsNotNone(order)
        expected = [header, *lanes[2], *lanes[1], *lanes[0], box, footnote, page_number]
        self.assertEqual([actual.text for actual in order.lines], [actual.text for actual in expected])
        self.assertCountEqual([id(word) for actual in order.lines for word in actual.words],
                              [id(word) for actual in expected for word in actual.words])

    def test_requires_both_decorative_ink_and_multiple_regions(self):
        plain = Image.new("L", (800, 1100), 255)
        decorated = plain.copy()
        ImageDraw.Draw(decorated).rectangle((535, 730, 760, 865), fill=50)
        left = [line(260, 150 + i * 30) for i in range(12)]
        right = [line(715, 150 + i * 30) for i in range(12)]
        self.assertIsNone(editorial_order(plain, left + right))
        self.assertIsNone(editorial_order(decorated, right))

    def test_a_caption_follows_the_wrapped_columns_and_numeric_tables_stay(self):
        image = Image.new("L", (800, 1100), 255)
        ImageDraw.Draw(image).rectangle((240, 190, 545, 436), fill=125)
        right = [line(755, 130 + i * 31) for i in range(12)]
        left = [line(220, 130 + i * 31) for i in range(12)]
        caption = line(515, 447, "תמונה מתוך העיר", 16)
        foot = line(750, 1010, "הערה בתחתית העמוד")
        order = editorial_order(image, [*left, caption, *right, foot])
        self.assertIsNotNone(order)
        self.assertEqual(order.lines, [*right, *left, caption, foot])
        self.assertEqual([line.text for line in order.paragraphs() if line.picture_caption], [caption.text])
        block = Block("text", source="ocr", text=caption.text, lines=[Line(caption.text, caption.bbox)])
        self.assertTrue(_eligible(block))
        block.flags.append("ocr_picture_caption")
        self.assertFalse(_eligible(block))
        self.assertTrue(order.accepts_tables([TableRows([], [left[4], right[4]])]))
        amount = line(739, 261, "123")
        self.assertFalse(order.accepts_tables([TableRows([], [left[4], amount])]))

    def test_caption_follows_the_single_column_its_picture_interrupts(self):
        image = Image.new("L", (800, 1100), 255)
        ImageDraw.Draw(image).rectangle((590, 300, 727, 470), fill=125)
        left = [line(300, 145 + i * 30) for i in range(14)]
        right = [line(735, y) for y in (140, 171, 202, 233, 530, 560, 590, 620)]
        caption = line(715, 480, "תמונה מתוך העיר", 16)
        order = editorial_order(image, [*left, caption, *right])
        self.assertIsNotNone(order)
        self.assertEqual(order.lines, [*right, caption, *left])
