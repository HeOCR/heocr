"""Of a scan's line that stands in two boxes, the text has the words once; lines that only look alike stay."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import heocr
from heocr.contract import Block, Line
from heocr.ocr.lines_twice import drop
from tests.synth.pdf import PdfPage, make_pdf

FAKE = [sys.executable, str(Path(__file__).parent / "synth" / "fake_tesseract.py")]
WHOLE = "הילדים יצאו אל הגינה הקטנה שליד הבית"


def page(*blocks):
    """Blocks of (text, box) lines."""
    return [Block("text", "\n".join(text for text, _ in lines), lines=[Line(text, list(box)) for text, box in lines], source="ocr")
            for lines in blocks]


def texts(blocks):
    return [block.text for block in blocks]


class LinesTwiceTest(unittest.TestCase):
    def test_the_end_of_a_line_in_a_box_of_its_own_goes_with_its_block(self):
        blocks, count = drop(page([("הקטנה שליד הבית", (100, 95, 260, 122))], [(WHOLE, (110, 102, 500, 121))]))
        self.assertEqual(texts(blocks), [WHOLE])
        self.assertEqual(count, len("הקטנהשלידהבית"))

    def test_a_line_without_its_first_word_goes_from_the_next_block(self):
        after = "ואחר כך שבו כולם לאכול ארוחת ערב"
        blocks, _ = drop(page([(WHOLE, (100, 100, 580, 150))], [("יצאו אל הגינח הקטנה שליד הבית", (109, 105, 516, 149)), (after, (100, 160, 580, 210))]))
        self.assertEqual(texts(blocks), [WHOLE, after])
        self.assertEqual(blocks[1].bbox, [100, 160, 580, 210])

    def test_of_two_equal_readings_the_first_stays(self):
        blocks, _ = drop(page([(WHOLE, (100, 100, 500, 140))], [(WHOLE, (101, 102, 500, 141))]))
        self.assertEqual(texts(blocks), [WHOLE])

    def test_lines_that_only_look_alike_stay(self):
        note = "ראו שם בפרק הראשון של הספר"
        for name, other in {
            "close notes, one below the other": (note, (100, 110, 500, 150)),
            "another figure": (note + " 12", (100, 101, 500, 141)),
            "a refrain, its first box over both rows": (note, (100, 140, 500, 180)),
            "beside it": (note, (520, 100, 920, 140)),
        }.items():
            first = (note, (100, 100, 500, 180 if "refrain" in name else 140))
            if name == "another figure":
                first = (note + " 14", first[1])
            with self.subTest(name):
                blocks, count = drop(page([first], [other]))
                self.assertEqual((len(blocks), count), (2, 0))

    def test_the_same_words_under_the_next_column_stay(self):
        name = "תולדות העיר ירושלים"
        for case, whole, box in (
            ("read once, for the right column", name, (100, 100, 450, 140)),
            ("read once, for the left column", name, (1150, 100, 1500, 140)),
            ("with the page's number", "14 " + name, (100, 100, 450, 140)),
            ("columns close together", name, (100, 100, 750, 140)),
            ("a sentence that has them at its start", name + " מאת חבר הוועד הראשון של העיר", (100, 100, 560, 140)),
        ):
            with self.subTest(case):
                blocks, count = drop(page([(whole, (100, 100, 1500, 140))], [(name, box)]))
                self.assertEqual((len(blocks), count), (2, 0))

    def test_the_place_is_found_in_pointed_print_and_with_a_figure(self):
        for whole, part, box in (
            ("הַיְלָדִים יָצְאוּ אל הגינה הקטנה שליד הבית", "הַיְלָדִים יָצְאוּ", (1040, 100, 1500, 140)),
            (WHOLE + " בשנת 1912", "שליד הבית בשנת 1912", (100, 100, 680, 140)),
            ("הבית הלבן של העיר עמד ליד הבית הלבן של העיר", "הבית הלבן של העיר", (100, 100, 650, 140)),
        ):
            with self.subTest(part):
                self.assertEqual(texts(drop(page([(whole, (100, 100, 1500, 140))], [(part, box)]))[0]), [whole])

    def test_a_short_word_or_scattered_letters_stay(self):
        for text in ("הבית", "הדאה יששכר"):
            with self.subTest(text):
                self.assertEqual(drop(page([(WHOLE, (100, 100, 500, 140))], [(text, (100, 100, 200, 140))]))[1], 0)

    def test_only_what_ocr_read_as_text_is_looked_at(self):
        blocks = page([(WHOLE, (100, 100, 500, 140))], [(WHOLE, (100, 100, 500, 140))])
        blocks[1].source = "text_layer"
        self.assertIs(drop(blocks)[0], blocks)

    def test_a_scanned_page_says_that_a_line_was_left_out(self):
        from PIL import Image, ImageDraw

        rows = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"]
        for n, (text, top, height) in enumerate(((WHOLE, 300, 50), ("הקטנה שליד הבית", 296, 60), ("ואחר כך שבו כולם לאכול ארוחת ערב", 420, 50))):
            words = text.split()
            for k, word in enumerate(words):
                left = 1900 - 200 * (k + (7 - len(words) if n == 1 else 0))
                rows.append(f"5\t1\t{n + 1}\t1\t1\t{k + 1}\t{left}\t{top}\t180\t{height}\t95.0\t{word}")
        picture = Image.new("L", (2479, 3508), 255)
        for top in (300, 420):
            ImageDraw.Draw(picture).rectangle((700, top + 5, 2080, top + 45), fill=0)
        with tempfile.TemporaryDirectory() as folder:
            tsv = Path(folder) / "page.tsv"
            tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
            (Path(folder) / "heb.traineddata").write_bytes(b"fake heb model")
            with mock.patch.dict(os.environ, {"FAKE_TSV": str(tsv), "FAKE_TESSDATA": folder}):
                os.environ.pop("TESSDATA_PREFIX", None)
                doc = heocr.extract(make_pdf([PdfPage(rasters=[(0, 0, 595, 842, picture)])]), tesseract=FAKE)
        self.assertEqual(doc.text.count("הקטנה שליד הבית"), 1, doc.text)
        self.assertIn("ארוחת ערב", doc.text)
        self.assertIn("ocr_line_read_twice", doc.pages[0].flags)


if __name__ == "__main__":
    unittest.main()
