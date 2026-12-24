"""A paragraph above or below a scanned number table stays out of its grid: a scripted engine, invented text only."""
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
    """One printed line for each letter: r a table row, s a sentence across the page, e the short end of a paragraph."""
    lines = []
    for n, kind in enumerate(kinds):
        y = 20 + 30 * n
        if kind == "r":
            words = [OcrWord(str(1234 + 13 * n + c), [25 + 160 * c, y, 65 + 160 * c, y + 12], 96) for c in range(6)]
        else:
            words = [OcrWord(t, [25 + 38 * i, y, 57 + 38 * i, y + 12], 96)
                     for i, t in enumerate(SENTENCE if kind == "s" else SENTENCE[1:3])]
        lines.append(line(n, words))
    return OcrResult(lines)


class SheetParagraphsTest(unittest.TestCase):
    def own(self, kinds):
        result = page(kinds)
        table, _ = numeric_grid.reconstruct(result, 960, default_rtl=False)
        kept = numeric_grid.without_prose(result, table)
        return None if kept is None else "".join(kinds[int(line.paragraph[1])] for line in kept.lines)

    def test_a_paragraph_below_or_above_leaves_the_table(self):
        for kinds in ("r" * 12 + "sse", "sse" + "r" * 12, "r" * 12 + "ses", "sess" + "r" * 12 + "ses"):
            with self.subTest(kinds=kinds):
                self.assertEqual(self.own(kinds).strip("e"), "r" * 12)

    def test_the_sheet_stays_as_it_is(self):
        for name, kinds in (("no sentence", "r" * 12), ("a title", "s" + "r" * 12), ("a title and a note", "s" + "r" * 12 + "s"),
                            ("a crowded row", "r" * 6 + "s" + "r" * 6), ("two tables", "r" * 8 + "sse" + "r" * 8)):
            with self.subTest(name):
                self.assertIsNone(self.own(kinds))

    def read(self, kinds):
        result = page(kinds)
        stream = BytesIO()
        image = Image.new("L", (960, 40 + 30 * len(kinds)), 255)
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

    def test_the_paragraph_is_written_as_text_after_the_table(self):
        doc = self.read("r" * 12 + "sse")
        self.assertEqual([block.kind for block in doc.blocks][:2], ["table", "text"])
        table = doc.blocks[0]
        self.assertEqual((len(table.cells), len(table.cells[0])), (12, 6))
        self.assertNotIn("plan", " ".join(cell.text for row in table.cells for cell in row))
        text = " ".join(block.text for block in doc.blocks if block.kind == "text")
        self.assertEqual(text.split(), SENTENCE * 2 + SENTENCE[1:3])
        self.assertIn("ocr_sheet_without_paragraphs", doc.pages[0].flags)

    def test_a_sheet_without_a_paragraph_has_no_such_flag(self):
        doc = self.read("s" + "r" * 12)
        self.assertEqual([block.kind for block in doc.blocks], ["table"])
        self.assertNotIn("ocr_sheet_without_paragraphs", doc.pages[0].flags)


if __name__ == "__main__":
    unittest.main()
