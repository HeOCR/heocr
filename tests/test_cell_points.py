"""The decimal point of a table cell's number that the line model saw but wasn't sure enough of. Invented numbers only."""
import unittest
from types import SimpleNamespace

from PIL import Image

from heocr.ocr.crnn import CrnnReader, LineReading, reread_lines, with_point
from heocr.ocr.tesseract import OcrLine, OcrWord


class Unsure(CrnnReader):
    """A model that reads ``texts`` and is sure enough only of those in ``sure``."""

    def __init__(self, texts, sure=()):
        self.texts, self.sure, self.min_confidence, self.settles_words, self.alphabet = texts, sure, 0.9, True, tuple("0123456789.,")
        self.asked = 0

    def read_many(self, crops, *, gated=True, **options):
        self.asked += not gated
        texts = [self.texts[crop.getpixel((0, 0))] for crop in crops]
        return [LineReading(text, ((text, 0.8),), confidence=0.95 if text in self.sure else 0.8) if text in self.sure or not gated else None for text in texts]


def cells(texts):
    """One line for each text, each on its own shade so that the model knows which it reads."""
    page = Image.new("L", (100, 40 * len(texts)))
    lines = []
    for k, text in enumerate(texts):
        page.paste(k, (0, 40 * k, 100, 40 * k + 40))
        box = [20, 40 * k + 10, 60, 40 * k + 28]
        lines.append(OcrLine(text, box, [90.0], words=[OcrWord(text, box, 90.0)] if text else []))
    return page, lines


class CellPointsTest(unittest.TestCase):
    def test_only_a_point_is_added(self):
        for first, unsure, expected in (("79", "7.9", "7.9"), ("(1,1192)", "1,119.2", "(1,119.2)"), ("11192", "1,119.2", "1,119.2"),
                                        ("79", "7,9", None), ("79", "79", None), ("7.9", "79", None), ("79", "7.8", None), ("79", "17.9", None),
                                        ("7,9", "7.9", None), ("1,234", "1.234", None), ("1234", "1.234", None), ("5123456", "5,123.456", None), ("12345", "12.345", None), ("12345", "123.45", "123.45"), ("1.", "1.", None), ("79 80", "7.9 8.0", None), ("79 80", "7.9", None), ("79", "7.9 8.0", None), ("79", "7.9.1", None), ("", "7.9", None)):
            with self.subTest(first=first, unsure=unsure):
                self.assertEqual(with_point(first, unsure), expected)

    def test_a_cell_the_model_is_unsure_of_keeps_its_digits_and_gets_the_point(self):
        page, lines = cells(["79", "354", "812", "46"])
        reader = Unsure(["7.9", "35.4", "31.2", "4.6"], sure=("4.6",))
        out = reread_lines(SimpleNamespace(_crnn=reader, _deadline=None, _keep_points=False), page, lines)
        self.assertEqual([line.text for line in out], ["7.9", "35.4", "812", "4.6"])
        self.assertEqual([line.confidence for line in out], [0.8, 0.8, None, 0.95])
        self.assertEqual(out[0].figures, (("7.9", 0.8),))

    def test_the_model_is_asked_again_only_for_whole_numbers(self):
        for text in ("7.9", "שם", "7", "7 9"):
            page, lines = cells([text, "46"])
            reader = Unsure(["7.9", "4.6"], sure=("4.6",))
            self.assertEqual(reread_lines(SimpleNamespace(_crnn=reader, _deadline=None, _keep_points=False), page, lines)[0].text, text)
            self.assertEqual(reader.asked, 0)

    def test_a_row_read_whole_is_left_alone(self):
        page, lines = cells(["79", "46"])
        reader = Unsure(["7.9", "4.6"], sure=("4.6",))
        self.assertEqual(reread_lines(SimpleNamespace(_crnn=reader, _deadline=None, _keep_points=False), page, lines, whole_rows=True)[0].text, "79")


if __name__ == "__main__":
    unittest.main()
