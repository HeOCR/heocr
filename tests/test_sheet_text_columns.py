"""Two columns of text with many figures on a scan are not taken for a number table: a scripted engine, invented text only."""
from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import heocr
from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import numeric_grid, reader

SENTENCE = [f"{'plan' if i % 3 else 1960 + i}" for i in range(24)]  # words and years a normal space apart


def line(number, words):
    return OcrLine(" ".join(w.text for w in words), [min(w.bbox[0] for w in words), words[0].bbox[1],
                   max(w.bbox[2] for w in words), words[0].bbox[3]], [w.confidence for w in words], ("1", str(number)), words)


def page(kinds):
    """One printed line for each letter: r a table row, n a row of four columns, s a sentence across the page,
    e the short end of a paragraph, l a label of four long words, c a line of two columns of text."""
    lines = []
    for n, kind in enumerate(kinds):
        y = 20 + 30 * n
        if kind in "rn":
            columns, step = (6, 160) if kind == "r" else (4, 240)
            words = [OcrWord(str(1234 + 13 * n + c), [25 + step * c, y, 65 + step * c, y + 12], 96) for c in range(columns)]
        elif kind == "l":
            words = [OcrWord("description", [25 + 118 * c, y, 135 + 118 * c, y + 12], 96) for c in range(4)]
        elif kind == "c":
            words = [OcrWord(str(1960 + i) if i % 3 == n % 2 else "plan", [x, y, x + 32, y + 12], 96)
                     for i in range(23) for x in [25 + 38 * i + 60 * (i > 11)]]
        else:
            words = [OcrWord(t, [25 + 38 * i, y, 57 + 38 * i, y + 12], 96)
                     for i, t in enumerate(SENTENCE if kind == "s" else SENTENCE[1:3])]
        lines.append(line(n, words))
    return OcrResult(lines)


class SheetTextColumnsTest(unittest.TestCase):
    def test_two_columns_of_text_are_told_from_a_table(self):
        for name, kinds, expected in (("two columns", "c" * 14, True), ("with titles across them", "s" + "c" * 7 + "s" + "c" * 7, True),
                                      ("a table", "r" * 14, False), ("a table and notes", "r" * 14 + "sse", False),
                                      ("a table under some text", "c" * 6 + "r" * 8, False),
                                      ("a narrow table with long notes", "n" * 12 + "s" * 8, False),
                                      ("a table with many labels", "rl" * 8 + "l", False)):
            with self.subTest(name):
                table, _ = numeric_grid.reconstruct(page(kinds), 1000, default_rtl=False)
                self.assertEqual(numeric_grid.text_columns(table), expected)

    def test_two_columns_of_text_are_read_the_ordinary_way(self):
        doc = self.read("c" * 14)
        self.assertNotIn("ocr_numeric_grid", doc.pages[0].flags)
        self.assertEqual([block.kind for block in doc.blocks if block.kind == "table"], [])
        self.assertIn("ocr_numeric_grid", self.read("r" * 14).pages[0].flags)

    def read(self, kinds):
        result = page(kinds)
        stream = BytesIO()
        image = Image.new("L", (1000, 40 + 30 * len(kinds)), 255)
        for word in (word for printed in result.lines for word in printed.words):
            ImageDraw.Draw(image).text(word.bbox[:2], word.text, fill=0)
        image.save(stream, "PNG", dpi=(300, 300))
        engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
        engine.recognize.return_value = result
        with (
            patch.object(reader, "engine_for", return_value=engine),
            patch.object(reader, "short_for_ink", return_value=(False, 0)),
            patch.object(numeric_grid, "candidate", return_value=True),
            patch("heocr.ocr.table_turns.numeric_turn", return_value=0),
            patch("heocr.pdf.numeric_lattice.bundled", return_value=None),
        ):
            doc = heocr.extract(stream.getvalue(), check_numbers=False, ocr_try_turns=False)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc


if __name__ == "__main__":
    unittest.main()
