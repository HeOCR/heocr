"""Figures of a table read a second time to see whether they are borne out (heocr.ocr.lone): drawn figures and a scripted reader."""

import unittest

from PIL import Image, ImageDraw, ImageFont

from heocr.ocr import OcrUnavailable, lone
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord


def line_of(*words) -> OcrLine:
    """A line of (text, left, right, confidence) words, 30 pixels high, at the height ``top`` of the first."""
    made = [OcrWord(text, [left, 100, right, 130], confidence) for text, left, right, confidence in words]
    return OcrLine(" ".join(w.text for w in made), [min(w.bbox[0] for w in made), 100, max(w.bbox[2] for w in made), 130],
                   [w.confidence for w in made], ("1", "1"), made)


def drawn(*texts, size=(900, 260)) -> tuple[Image.Image, list]:
    """Grey paper with each (text, left) drawn 30 pixels high or so, and their boxes."""
    image = Image.new("L", size, 236)
    draw, font = ImageDraw.Draw(image), ImageFont.load_default(40)
    boxes = []
    for text, left in texts:
        draw.text((left, 95), text, font=font, fill=30)
        boxes.append(list(draw.textbbox((left, 95), text, font=font)))
    return image, boxes


class Again:
    """Stands in for Tesseract: answers each batch with its next list of (text, confidence), and the last one again."""

    lang, psm, version, route, failures, models, hebrew_page = "heb", 3, "tesseract made up", None, 0, {"heb": "0"}, None

    def __init__(self, *batches):
        self.batches = list(batches)

    def recognize_batch(self, images, dpi, *, psm):
        assert psm in (7, 8)
        images = list(images)
        answers = self.batches.pop(0) if len(self.batches) > 1 else self.batches[0]
        if isinstance(answers, Exception):
            raise answers
        assert len(answers) == len(images)
        return [OcrResult([line_of((text, 0, 9, confidence))] if text else []) for text, confidence in answers]

class ConfirmTest(unittest.TestCase):
    def marked(self, *batches, texts=("62", "415"), other=None):
        image, boxes = drawn((texts[0], 100), (texts[1], 500))
        lines = [OcrLine(text, box, [99.0], ("1", "1"), [OcrWord(text, box, 99.0)]) for text, box in zip(texts, boxes)]
        lone.confirm_lines(Again(*batches), image, lines, other)
        return [line.words[0].unconfirmed for line in lines], [line.text for line in lines]

    def test_a_sure_number_is_read_again_too_and_stays_as_it_was_read(self):
        same, changed = [("62", 95.0), ("415", 95.0)], [("62", 95.0), ("475", 95.0)]
        self.assertEqual(self.marked(same), ([False, False], ["62", "415"]))
        self.assertEqual(self.marked(same, changed), ([False, True], ["62", "415"]))  # the sizes do not agree
        self.assertEqual(self.marked(changed), ([False, True], ["62", "415"]))

    def test_a_reader_of_another_kind_can_bear_it_out(self):
        changed = [("62", 95.0), ("475", 95.0)]
        self.assertEqual(self.marked(changed, other=lambda: Again([("02", 95.0), ("₪415.", 95.0)]))[0], [False, False])
        self.assertEqual(self.marked(changed, other=lambda: None)[0], [False, True])

    def test_a_failed_reading_confirms_nothing(self):
        self.assertEqual(self.marked(OcrUnavailable("gone"))[0], [True, True])

    def test_a_value_torn_in_pieces_is_not_borne_out(self):
        image, boxes = drawn(("15", 100), ("2000", 180))
        line = OcrLine("15 2000", [100, 95, 300, 130], [99.0] * 2, ("1", "1"), [OcrWord(t, b, 99.0) for t, b in zip(("15", "2000"), boxes)])
        ratio = OcrLine("15 / 2000", [100, 95, 300, 130], [99.0] * 3, ("1", "1"), [OcrWord(t, boxes[0], 99.0) for t in ("15", "/", "15")])
        lone.confirm_lines(Again([("15", 95.0)] * 2), image, [line, ratio])
        self.assertEqual([word.unconfirmed for word in (*line.words, *ratio.words)], [True, True, False, False, False])

    def test_long_lines_are_left_out(self):
        image, (box, _) = drawn(("62", 100), ("7", 500))
        line = OcrLine("בשנת 62 היו כאן שלושה", box, [99.0] * 5, ("1", "1"), [OcrWord(t, box, 99.0) for t in "בשנת 62 היו כאן שלושה".split()])
        lone.confirm_lines(Again([("", -1.0)]), image, [line])
        self.assertFalse(any(word.unconfirmed for word in line.words))


if __name__ == "__main__":
    unittest.main()
