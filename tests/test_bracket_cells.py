"""Printed boxes put into the pieces' lines (heocr.ocr.bracketcells): invented rows and a scripted box finder."""

import unittest
from types import SimpleNamespace

from PIL import Image

from heocr.ocr.bracketcells import settle
from heocr.ocr.pieces import Piece
from heocr.ocr.tesseract import OcrLine, OcrWord


def row(k, *words):
    """A cell 200 pixels wide at row ``k``: (text, left, right) words from the right."""
    made = [OcrWord(text, [x0, 100 * k, x1, 100 * k + 30], 80.0) for text, x0, x1 in words]
    return OcrLine(" ".join(w.text for w in made), [0, 100 * k, 200, 100 * k + 30], [80.0] * len(made), (str(k), "0"), made)


class SettleTest(unittest.TestCase):
    def settle(self, lines, boxes):
        asked = []

        def crop(i):
            asked.append(i)
            return SimpleNamespace(height=30, number=i), lambda x, y: (x, y)

        read = [(line, i) for i, line in enumerate(lines)]
        found = [Piece((100, 100 * i + 15), 200, 30, 0.0) for i in range(len(lines))]
        written = settle(read, found, crop, lambda image: boxes.get(image.number, []))
        return [line.text for line in lines], written, asked

    def test_what_stands_in_the_boxs_place_gives_way_and_the_word_beside_it_stays(self):
        lines = [row(0, ("נבדק\u200e", 100, 200), ("]xX(", 0, 50)), row(1, ("נבדק", 100, 200), ("1", 0, 10), ("]", 35, 50)), row(2, ("נבדק(", 45, 200))]
        texts, written, _ = self.settle(lines, {0: [(0, 50, "[X]")], 1: [(0, 50, "[ ]")], 2: [(0, 50, "[ ]")]})
        self.assertEqual((texts, written), (["נבדק [X]", "נבדק [ ]", "נבדק [ ]"], 3))
        self.assertEqual([len(line.words) == len(line.confidences) for line in lines], [True] * 3)

    def test_the_column_is_followed_to_boxes_missing_from_the_text(self):
        lines = [row(k, ("נבדק", 100, 200), *([("[]", 0, 50)] if k == 1 else [])) for k in range(4)] + [row(30, ("נבדק", 100, 200))]
        texts, _, asked = self.settle(lines, {k: [(0, 50, "[ ]")] for k in range(5)})
        self.assertEqual(texts, ["נבדק [ ]"] * 5)  # found[4] stands right below
        self.assertEqual(asked[0], 1)

    def test_an_unsure_box_and_a_word_that_is_read_are_left(self):
        lines = [row(0, ("נבדק", 100, 200), ("[א]", 0, 50)), row(1, ("(הערה)", 0, 60)), row(2, ("שורה", 0, 200))]
        texts, written, asked = self.settle(lines, {0: [(0, 50, "unsure")], 1: [(0, 60, "[ ]")]})
        self.assertEqual((texts, written), (["נבדק [א]", "(הערה)", "שורה"], 0))


if __name__ == "__main__":
    unittest.main()
