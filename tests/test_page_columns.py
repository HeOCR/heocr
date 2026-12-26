"""Two columns of text on a scanned page are found and read one at a time: drawn pages and a scripted engine, invented text only."""

from io import BytesIO
import random
import unittest
from unittest.mock import Mock, patch

import heocr
from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import page_columns, reader

SIZE = 1000, 1400
LEFT, RIGHT = (60, 480), (520, 940)
ROWS = range(200, 1200, 25)


def print_word(draw, x0, x1, y):
    """A word of upright strokes with white between them."""
    for x in range(x0, max(x0 + 1, x1 - 2), 7):
        draw.rectangle((x, y, x + 2, y + 11), fill=40)
        draw.rectangle((x, y, x + 5, y + 1), fill=40)


def words(draw, x0, x1, y, seed=0):
    """A line of running text from ``x0`` to ``x1``: words a normal space apart."""
    rng, x = random.Random(1000 * y + x0 + seed), x0
    while x < x1:
        end = min(x1, x + rng.randint(25, 70))
        print_word(draw, x, end, y)
        x = end + 9


def cells(draw, columns, y, wide=45):
    for x in columns:
        print_word(draw, x, x + wide, y)


def sheet(left=words, right=words, rows=ROWS, head=True, foot=False):
    image = Image.new("L", SIZE, 235)
    draw = ImageDraw.Draw(image)
    for y in rows:
        for (x0, x1), fill in ((LEFT, left), (RIGHT, right)):
            fill(draw, x0, x1, y)
    if head:
        words(draw, 60, 940, 100)
    if foot:
        words(draw, 60, 940, 1300)
    return image


def table_row(draw, x0, x1, y):
    cells(draw, range(x0, x1 - 40, 125), y)


class FindTest(unittest.TestCase):
    def test_two_columns_of_text(self):
        for name, image in {"text": sheet(), "with a foot": sheet(foot=True), "no heading": sheet(head=False),
                            "a list of numbers in one column": sheet(left=table_row)}.items():
            with self.subTest(name):
                columns = page_columns.find(image)
                self.assertIsNotNone(columns)
                self.assertAlmostEqual(columns.x, 0.5, delta=0.01)
                if name != "no heading":
                    self.assertTrue(112 / 1400 <= columns.top <= 200 / 1400, columns)

    def test_a_sheet_not_laid_straight(self):
        for degrees in (-1.7, 1.7):
            columns = page_columns.find(sheet().rotate(degrees, resample=Image.Resampling.BICUBIC, fillcolor=235))
            self.assertIsNotNone(columns)
            self.assertGreater(columns.lean * degrees, 0)  # turned to the left, the gap runs to the right on its way down

    def test_what_is_no_page_of_two_columns(self):
        def across(draw, x0, x1, y):
            words(draw, 60, 940, y)

        def narrow(draw, x0, x1, y):
            words(draw, x0, x1 if x0 == LEFT[0] else x0 + 200, y)

        ruled = sheet(table_row, words)
        ImageDraw.Draw(ruled).line((60, 1206, 940, 1206), fill=40, width=4)
        sideways = Image.new("L", SIZE, 235)
        draw = ImageDraw.Draw(sideways)
        for x in [*range(80, 480, 25), *range(530, 930, 25)]:  # the rows of a table on its side
            for y in range(200, 1200, 130):
                draw.rectangle((x, y, x + 11, y + 60), fill=40)
        for name, image in {"a table": sheet(table_row, table_row), "one column": sheet(across, across), "a column and notes": sheet(right=narrow),
                            "a few lines": sheet(rows=range(200, 340, 25)), "a ruling below both": ruled, "a table on its side": sideways,
                            "nothing": Image.new("L", SIZE, 235), "a line": Image.new("L", (900, 60), 235)}.items():
            with self.subTest(name):
                self.assertIsNone(page_columns.find(image))

    def test_the_page_is_parted_in_reading_order(self):
        image = sheet(foot=True).convert("RGB")
        columns = page_columns.find(image)
        for rtl, first, second in ((True, RIGHT, LEFT), (False, LEFT, RIGHT)):
            pages = page_columns.apart(image, columns, rtl)
            ink = [[page.convert("L").crop(box).getextrema()[0] < 100 for box in ((0, 90, 1000, 120), (first[0], 190, first[1], 1220),
                                                                                (second[0], 190, second[1], 1220), (0, 1290, 1000, 1320))]
                   for page in pages]
            self.assertEqual(ink, [[True, True, False, False], [False, False, True, True]])
            self.assertEqual({page.size for page in pages}, {SIZE})


class ReadTest(unittest.TestCase):
    def read(self, image, **options):
        """What the reader makes of ``image`` with an engine that reads one line of each column wherever it sees print."""
        def recognize(page, dpi=300, **_):
            gray, lines = page.convert("L"), []
            for n, y in enumerate([100, *ROWS, 1300]):
                for name, (x0, x1) in (("ימין", RIGHT), ("שמאל", LEFT)):
                    if gray.crop((x0, y, x1, y + 12)).getextrema()[0] < 100:
                        found = [OcrWord(text, [x0 + 105 * k, y, x0 + 105 * k + 90, y + 12], 95) for k, text in enumerate((name, "שורה", "בגינה", str(n)))]
                        lines.append(OcrLine(" ".join(w.text for w in found), [x0, y, x1, y + 12], [95] * 4, ("1", str(len(lines))), found))
            return OcrResult(lines)

        engine = Mock(psm=3, lang="heb", hebrew_page=True, version="invented", route=None, failures=0)
        engine.recognize.side_effect = recognize
        engine.recognize_batch.side_effect = lambda images, *a, **k: [OcrResult([]) for _ in images]
        stream = BytesIO()
        image.save(stream, "PNG", dpi=(120, 120))
        with patch.object(reader, "engine_for", return_value=engine), patch.object(reader, "_ocr_number_engine", return_value=None):
            return heocr.extract(stream.getvalue(), **options)

    def test_each_column_is_read_to_its_end(self):
        doc = self.read(sheet(head=False))
        page, = doc.pages
        self.assertIn("ocr_columns_apart", page.flags)
        sides = [word for block in doc.blocks for word in block.text.split() if word in ("ימין", "שמאל")]
        self.assertEqual(sides, ["ימין"] * len(ROWS) + ["שמאל"] * len(ROWS))
        self.assertFalse(doc._reading_columns)

    def test_other_pages_and_the_switch(self):
        self.assertNotIn("ocr_columns_apart", self.read(sheet(table_row, table_row)).pages[0].flags)
