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


class SettleTest(unittest.TestCase):
    """Doubtful figures on a photo: cut free of the lines beside them and read again (``lone.settle_lines``)."""

    def page(self, text="7", line_at=None):
        image, (box, _) = drawn((text, 200), ("", 600))
        loose = [box[0] - 10, box[1] - 15, box[2] + 25, box[3] + 15]  # a detector's piece is larger than the figure in it
        if line_at is not None:
            ImageDraw.Draw(image).line([(box[2] + line_at, 0), (box[2] + line_at, image.height)], fill=30, width=3)
        return image, loose

    def settled(self, first, confidence, *batches, line_at=None, other=None, text="7"):
        image, box = self.page(text, line_at)
        line = OcrLine(first, box, [confidence], ("1", "1"), [OcrWord(first, list(box), confidence)])
        engine = Again(*batches)
        lone.settle_lines(engine, image, [line], other)
        return line, len(engine.batches)

    def test_the_line_beside_a_figure_is_taken_out_of_its_cut(self):
        image, box = self.page(line_at=12)
        free, crossed = lone.cut_free(image, box)
        alone, clear = lone.cut_free(*self.page())
        self.assertTrue(crossed)
        self.assertFalse(clear)
        self.assertEqual(free.size, alone.size)
        self.assertLess(sum(abs(a - b) for a, b in zip(free.tobytes(), alone.tobytes())) / len(free.tobytes()), 3)

    def test_a_figure_whose_line_runs_through_its_box_is_what_the_new_readings_say(self):
        line, _ = self.settled("2", 96.0, [("7", 95.0)], line_at=12)
        self.assertEqual((line.text, line.words[0].text, line.words[0].unconfirmed), ("7", "7", False))
        (kept,) = line.number_readings
        self.assertEqual((kept["first"], kept["second"], kept["first_confidence"]), ("2", "7", 96.0))

    def test_a_sure_figure_with_nothing_in_its_box_is_not_asked_about(self):
        line, _ = self.settled("2", 96.0, [("7", 95.0)])
        self.assertEqual((line.text, line.words[0].unconfirmed, line.number_readings), ("2", False, []))
        self.assertEqual(self.settled("2", 70.0, [("7", 95.0)])[0].text, "7")

    def test_readings_that_do_not_agree_leave_it_open(self):
        for batches, other in (([("7", 95.0)], [("1", 97.0)]), ([("", -1.0)], [("", -1.0)]), ([("7", 20.0)], [("", -1.0)])):
            with self.subTest(batches=batches, other=other):
                line, _ = self.settled("2", 70.0, batches, other=lambda: Again(other))
                self.assertEqual((line.text, line.words[0].unconfirmed), ("2", True))
        line, _ = self.settled("2", 70.0, OcrUnavailable("gone"))
        self.assertEqual((line.text, line.words[0].unconfirmed), ("2", True))

    def test_the_first_reading_counts_too(self):
        line, _ = self.settled("7", 70.0, [("ד", 96.0)], other=lambda: Again([("7", 96.0)]))
        self.assertEqual((line.text, line.words[0].unconfirmed, line.number_readings), ("7", False, []))

    def test_a_figure_that_only_lost_a_digit_is_marked(self):
        line, _ = self.settled("43", 60.0, [("4", 95.0)], text="4")
        self.assertEqual((line.text, line.words[0].unconfirmed), ("43", True))
        self.assertEqual(self.settled("43", 60.0, [("7", 95.0)])[0].text, "7")

    def test_a_letter_becomes_a_figure_only_when_the_other_reader_sees_it(self):
        self.assertEqual(self.settled("ד", 60.0, [("7", 90.0)], other=lambda: Again([("", -1.0)]))[0].text, "ד")
        self.assertEqual(self.settled("ד", 60.0, [("7", 90.0)], other=lambda: Again([("7", 90.0)]))[0].text, "7")
        self.assertFalse(self.settled("ד", 60.0, [("", -1.0)])[0].words[0].unconfirmed)

    def test_a_longer_number_keeps_its_text_and_is_marked(self):
        line, _ = self.settled("-4715", 70.0, [("4715", 95.0)], text="4715")  # the sign stands apart
        self.assertEqual((line.text, line.words[0].unconfirmed), ("-4715", False))
        line, _ = self.settled("4115", 70.0, [("4715", 95.0)], text="4715")
        self.assertEqual((line.text, line.words[0].unconfirmed), ("4115", True))


if __name__ == "__main__":
    unittest.main()
