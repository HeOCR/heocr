"""The numbers of a list that hang in a column of their own on a scan (heocr.ocr.list_numbers): drawn numbers, and a scripted reader."""

import unittest

from PIL import Image, ImageDraw, ImageFont

from heocr.ocr import list_numbers
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord

FONT = ImageFont.load_default(40)
ITEMS = ["הגנן ניקה את המרזבים", "השכן הביא סולם", "הוועד קנה רעפים", "הילדים שתלו עץ"]
RIGHT = 700  # where the items begin; the numbers hang to the right of it


class Scripted:
    """Stands in for the number reader: each number has a text of its own, given at every height it is read at."""

    lang = "eng"

    def __init__(self, *texts, sure=97.0):
        self.texts, self.sure, self.asked = texts, sure, 0

    def recognize_batch(self, images, dpi, *, psm):
        out = []
        for _ in images:
            text = self.texts[self.asked // len(list_numbers.HEIGHTS)]
            text = text if isinstance(text, str) else text[self.asked % len(list_numbers.HEIGHTS)]
            self.asked += 1
            word = OcrWord(text, [0, 0, 9, 9], self.sure)
            out.append(OcrResult([OcrLine(text, [0, 0, 9, 9], [self.sure], ("1", "1"), [word])]))
        return out


def page(shown, items=ITEMS, left=760, pitch=80):
    """The items' lines, and the column of what is ``shown`` beside them, which the page's reader took for one line."""
    image = Image.new("L", (1000, 460), 236)
    draw, lines, boxes = ImageDraw.Draw(image), [], []
    for k, sign in enumerate(shown):
        draw.text((left, 50 + k * pitch), sign, font=FONT, fill=30)
        boxes.append(draw.textbbox((left, 50 + k * pitch), sign, font=FONT))
    for k, item in enumerate(items):
        box = [200.0, 52.0 + k * 80, float(RIGHT), 94.0 + k * 80]
        lines.append(OcrLine(item, box, [92.0], ("1", "1"), [OcrWord(item, list(box), 92.0)]))
    box = [float(min(b[0] for b in boxes)), float(min(b[1] for b in boxes)), float(max(b[2] for b in boxes)), float(max(b[3] for b in boxes))]
    lines.insert(0, OcrLine("ב NN ₪", box, [40.0], ("2", "1"), [OcrWord("ב NN ₪", list(box), 40.0)]))
    return image, lines


class ListNumbersTest(unittest.TestCase):
    def texts(self, shown, readings, sure=97.0, **kind):
        image, lines = page(shown, **kind)
        self.count = list_numbers.read(image, lines, Scripted(*readings, sure=sure))
        self.lines = lines
        return [line.text for line in lines]

    def unchanged(self, shown, readings, **kind):
        texts = self.texts(shown, readings, **kind)
        self.assertEqual((self.count, texts[0]), (0, "ב NN ₪"))
        self.assertFalse(any(word.inserted for line in self.lines for word in line.words))

    def test_each_number_goes_before_its_item(self):
        texts = self.texts(["2.", "3.", "4.", "5."], ["2", "3", "4", "5"])
        self.assertEqual(texts, [f"{k}. {item}" for k, item in enumerate(ITEMS, 2)])
        self.assertEqual(self.count, 4)
        line = self.lines[0]
        self.assertEqual([word.text for word in line.words], ["2.", ITEMS[0]])
        self.assertTrue(line.words[0].inserted)
        self.assertEqual(len(line.confidences), 2)
        self.assertGreater(line.bbox[2], RIGHT)

    def test_numbers_without_a_stop_get_none(self):
        self.assertEqual(self.texts(["1", "2", "3"], ["1", "2", "3"])[0], "1 " + ITEMS[0])

    def test_numbers_that_do_not_go_up_by_one_are_left(self):
        self.unchanged(["2.", "4.", "6."], ["2", "4", "6"])
        self.unchanged(["2.", "3.", "4."], ["2", "3", "7"])

    def test_every_number_must_be_read_the_same_way_twice(self):
        self.unchanged(["2.", "3.", "4."], ["2", ("3", "8", "5"), "4"])
        self.assertEqual(self.texts(["2.", "3.", "4."], ["2", ("3", "8", "3"), "4"])[1], "3. " + ITEMS[1])

    def test_two_numbers_are_enough_only_when_sure(self):
        self.assertEqual(self.texts(["2.", "3."], ["2", "3"])[0], "2. " + ITEMS[0])
        self.unchanged(["2.", "3."], ["2", "3"], sure=70.0)

    def test_every_number_needs_a_line_of_its_own(self):
        self.unchanged(["2.", "3.", "4."], ["2", "3", "4"], items=ITEMS[:2])
        self.unchanged(["2.", "3.", "4."], ["2", "3", "4"], pitch=44)

    def test_two_numbers_beside_one_tall_line_leave_the_column(self):
        image, lines = page(["1.", "2.", "3."], pitch=40)
        lines[1:] = [lines[1], lines[2]]
        lines[1].bbox[3], lines[2].bbox[1:4:2] = 128.0, [130.0, 172.0]
        self.assertEqual(list_numbers.read(image, lines, Scripted("1", "2", "3")), 0)

    def test_a_column_far_from_the_text_is_left(self):
        self.unchanged(["2.", "3.", "4."], ["2", "3", "4"], left=950)

    def test_other_signs_in_the_column_leave_it(self):
        self.unchanged(["2.", "3-", "4."], ["2", "3", "4"])

    def test_numbers_on_the_left_belong_to_lines_that_start_there(self):
        self.unchanged(["2.", "3.", "4."], ["2", "3", "4"], left=130)
        latin = ["Clean the roof", "Bring a ladder", "Buy new tiles"]
        self.assertEqual(self.texts(["2.", "3.", "4."], ["2", "3", "4"], left=130, items=latin)[0], "2. Clean the roof")
        latin[1] = "הסולם ladder"
        self.assertEqual(self.texts(["2.", "3.", "4."], ["2", "3", "4"], left=130, items=latin)[1], "3. הסולם ladder")
        self.unchanged(["2.", "3.", "4."], ["2", "3", "4"], items=["Clean the roof", "Bring a ladder", "Buy new tiles"])

    def test_a_number_can_stand_after_a_word_that_opens_the_list(self):
        image, lines = page(["1.", "2.", "3."])
        opening = [780.0 + 60, 52.0, 960.0, 94.0]
        lines[1].words.insert(0, OcrWord("הדיירים:", opening, 92.0))
        lines[1].text, lines[1].bbox[2] = "הדיירים: " + lines[1].text, opening[2]
        self.assertEqual(list_numbers.read(image, lines, Scripted("1", "2", "3")), 3)
        self.assertEqual([word.text for word in lines[0].words], ["הדיירים:", "1.", ITEMS[0]])
        self.assertEqual(lines[1].text, "2. " + ITEMS[1])

    def test_a_number_on_a_word_of_the_line_leaves_the_column(self):
        image, lines = page(["1.", "2.", "3."])
        lines[1].words[0].bbox[2] = lines[1].bbox[2] = 960.0
        self.assertEqual(list_numbers.read(image, lines, Scripted("1", "2", "3")), 0)

    def test_a_number_the_line_has_is_not_put_twice(self):
        items = ["2. הגנן ניקה את המרזבים", *ITEMS[1:3]]
        self.assertEqual(self.texts(["2.", "3.", "4."], ["2", "3", "4"], items=items)[:2], [items[0], "3. " + ITEMS[1]])

    def test_time_that_is_up_leaves_the_lines(self):
        image, lines = page(["2.", "3.", "4."])
        self.assertEqual(list_numbers.read(image, lines, Scripted("2", "3", "4"), stop=lambda: True), 0)
        self.assertEqual(len(lines), 5)


if __name__ == "__main__":
    unittest.main()
