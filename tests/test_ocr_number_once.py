"""A printed number that Tesseract cut into two lines side by side comes back once."""

import unittest
from types import SimpleNamespace

from PIL import Image

from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf.reader import _page_number_pass


def line(*words, confidence=80):
    """(text, left, right) or (text, left, right, top)."""
    made = [OcrWord(w[0], [w[1], w[3] if len(w) > 3 else 50, w[2], (w[3] if len(w) > 3 else 50) + 20], confidence) for w in words]
    box = [min(w.bbox[0] for w in made), min(w.bbox[1] for w in made), max(w.bbox[2] for w in made), max(w.bbox[3] for w in made)]
    return OcrLine(" ".join(w.text for w in made), box, [w.confidence for w in made], words=made)


def read(lines, *tokens, confidence=95):
    english = OcrResult([line(*tokens, confidence=confidence)])
    result = OcrResult(lines)
    _page_number_pass(SimpleNamespace(lang="eng", recognize=lambda image, dpi, psm: english), Image.new("L", (600, 300), 255), result, 150)
    return result


class NumberOnceTest(unittest.TestCase):
    def test_a_number_cut_into_two_lines_comes_back_once(self):
        result = read([line((",316", 145, 200)), line(("47", 100, 140)), line(("640", 100, 140, 100))], ("47,316", 100, 200))
        self.assertEqual([part.text for part in result.lines], ["47,316", "640"])
        self.assertEqual(result.lines[0].bbox, [100, 50, 200, 70])
        self.assertEqual(result.lines[0].words[0].bbox, [100, 50, 200, 70])
        self.assertEqual(result.lines[0].number_readings[0]["first"], "47 ,316")

    def test_the_line_with_other_words_keeps_it(self):
        result = read([line(("47", 100, 140)), line(("סכום", 300, 360), (",316", 145, 200))], ("47,316", 100, 200))
        self.assertEqual([part.text for part in result.lines], ["סכום 47,316"])
        result = read([line(("סך", 20, 60), ("47", 100, 140)), line((",316", 145, 200), ("שקל", 220, 260), ("חדש", 270, 300))], ("47,316", 100, 200))
        self.assertEqual([part.text for part in result.lines], ["סך", "47,316 שקל חדש"])

    def test_a_number_read_whole_in_one_line_is_not_given_to_another(self):
        result = read([line(("47", 100, 140)), line(("47,316", 100, 200))], ("47,316", 100, 200))
        self.assertEqual([part.text for part in result.lines], ["47", "47,316"])

    def test_numbers_of_two_rows_stay_two(self):
        rows = [line(("47,316", 100, 200, 40)), line(("52,804", 100, 200, 62))]
        self.assertEqual([part.text for part in read(rows, ("47,316", 100, 200, 41)).lines], ["47,316", "52,804"])
        self.assertEqual([part.text for part in read(rows, ("47,316", 100, 200, 40), ("52,804", 100, 200, 62)).lines], ["47,316", "52,804"])

    def test_an_unsure_reading_leaves_the_pieces(self):
        result = read([line((",316", 145, 200)), line(("47", 100, 140))], ("47,316", 100, 200), confidence=20)
        self.assertEqual([part.text for part in result.lines], [",316", "47"])

    def test_neighbours_that_are_not_its_parts_stay(self):
        result = read([line(("7", 100, 120)), line(("47,316", 125, 200))], ("47,316", 100, 200))
        self.assertEqual([part.text for part in result.lines], ["7", "47,316"])

    def test_numbers_of_neighbouring_columns_stay_two(self):
        for left, together in ((149, True), (152, False), (200, False)):  # the text is 20 high
            with self.subTest(left=left):
                result = read([line(("64", 100, 140)), line(("052", left, left + 60))], ("64052", 100, left + 60))
                self.assertEqual([part.text for part in result.lines], ["64052"] if together else ["64", "052"])


if __name__ == "__main__":
    unittest.main()
