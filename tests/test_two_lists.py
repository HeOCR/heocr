"""Two numbered lists side by side in one number grid are given one after the other: a scripted engine, invented text only."""
from dataclasses import replace
from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import heocr
from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import numeric_grid, reader
from heocr.pdf.ocrrows import Piece, TableRows


def printed(number, cells, height=30):
    """One printed line, and its cells: each ``(x, text)`` or None."""
    y = 20 + height * number
    pieces = [[] if cell is None else [OcrWord(t, [cell[0] + 60 * k, y, cell[0] + 60 * k + 12 * len(t), y + 12], 96)
                                      for k, t in enumerate(cell[1].split())] for cell in cells]
    words = [word for piece in pieces for word in piece]
    line = OcrLine(" ".join(w.text for w in words), [min(w.bbox[0] for w in words), y, max(w.bbox[2] for w in words), y + 12],
                   [w.confidence for w in words], ("1", str(number)), words)
    return line, [[Piece(line, piece)] if piece else [] for piece in pieces]


def grid(first, second, words=("gate 1931", "wall 1957"), **more):
    """A grid of four columns: the numbers ``first`` and ``second``, each with its text to the right of it."""
    made = [printed(n, [a and (20, a), a and (80, words[0]), b and (500, b), b and (560, words[1])])
            for n, (a, b) in enumerate(zip(first, second)) if a or b]
    return TableRows([cells for _, cells in made], [line for line, _ in made], **more)


def up(*numbers):
    return [n and f"{n}." for n in numbers]


FIRST, SECOND = up(1, 2, 3, 4, 1, 2, 3, 4, 5, 6), up(5, 6, 1, 2, 3, 4, 5, 6, 7, 8)


def texts(table):
    return [" ".join(piece.text for cell in row for piece in cell) for row in table.rows]


def titled(table):
    """What the heading step makes of a sheet: its first row is one cell over all columns."""
    return replace(table, rows=[[[piece for cell in table.rows[0] for piece in cell]]] + table.rows[1:], cell_boxes=None,
                   spans={(0, 0): len(table.rows[0])}, header_rows=1)


class TwoListsTest(unittest.TestCase):
    def test_the_first_list_comes_first(self):
        halves = numeric_grid.two_lists(grid(FIRST, SECOND))
        self.assertEqual([texts(half) for half in halves],
                         [[f"{n} gate 1931" for n in FIRST], [f"{n} wall 1957" for n in SECOND]])

    def test_a_table_stays_whole(self):
        counted = up(*range(1, 11))
        for name, table in (("rows counted once", grid(counted, ["1840"] * 10)),
                            ("rows counted twice", grid(counted, counted)),
                            ("small figures", grid(up(1, 2, 9, 9, 3, 4, 9, 9, 5, 6, 9, 9, 7, 8, 9, 9, 1, 2, 9, 9, 3, 4), FIRST + FIRST + FIRST[:2])),
                            ("a short list", grid(FIRST, up(5, 6, 7, 8, 9, 10) + [None] * 4)),
                            ("a cell over two rows", grid(FIRST, SECOND, rowspans={(0, 1): 2})),
                            ("a cell over two columns", grid(FIRST, SECOND, spans={(0, 1): 2})),
                            ("a title in one cell", self.titled(grid(FIRST, SECOND))),
                            ("three lists", self.beside(grid(FIRST, SECOND), up(*range(3, 13))))):
            with self.subTest(name):
                self.assertEqual([id(t) for t in numeric_grid.two_lists(table)], [id(table)])

    def titled(self, table):
        table.rows[0] = table.rows[0][1:2]
        return table

    def beside(self, table, numbers):
        for r, number in enumerate(numbers):
            table.rows[r] += [[Piece(table.lines[r], [OcrWord(number, [900, 0, 920, 12], 96)])]]
        return table

    def test_the_numbers_must_open_both_halves(self):
        table = grid(FIRST, SECOND)
        led = TableRows([[[]] + row for row in table.rows], table.lines)
        near = TableRows([[row[0], row[2], row[1] + row[3]] for row in table.rows], table.lines)
        self.assertEqual([len(numeric_grid.two_lists(t)) for t in (table, led, near)], [2, 1, 1])

    def test_each_half_keeps_its_own_lines_and_places(self):
        table = grid(FIRST[:8] + [None, None], [None, None] + SECOND[2:])
        table.cell_boxes = [[[c, r, c + 1, r + 1] for c in range(4)] for r in range(10)]
        table.lines[3].numbers_replaced = 2
        table.lines[3].number_readings = [{"first": "1981", "second": "1931"}, {"first": "1951", "second": "1957"}]
        one, other = numeric_grid.two_lists(table)
        self.assertEqual((len(one.rows), len(other.rows)), (8, 8))
        self.assertEqual((one.cell_boxes[7][1], other.cell_boxes[0][0]), ([1, 7, 2, 8], [2, 2, 3, 3]))
        for half, kept in ((one, "1931"), (other, "1957")):
            self.assertEqual([line.text for line in half.lines], texts(half))
            self.assertTrue(all(piece.line in half.lines for row in half.rows for cell in row for piece in cell))
            line = next(line for line in half.lines if line.number_readings)
            self.assertEqual(([r["second"] for r in line.number_readings], line.numbers_replaced), ([kept], 1))

    def test_the_page_gives_one_table_after_the_other(self):
        doc = self.read(grid(FIRST, SECOND))
        tables = [block for block in doc.blocks if block.kind == "table"]
        self.assertEqual([[row[0].text for row in table.cells] for table in tables], [FIRST, SECOND])
        self.assertIn("ocr_two_lists", doc.pages[0].flags)
        self.assertTrue(all("ocr_numeric_grid" in table.flags for table in tables))
        doc = self.read(grid(up(*range(1, 11)), ["1840"] * 10))
        self.assertEqual(len([block for block in doc.blocks if block.kind == "table"]), 1)
        self.assertNotIn("ocr_two_lists", doc.pages[0].flags)

    def read(self, table):
        stream = BytesIO()
        image = Image.new("L", (1000, 400), 255)
        for word in (word for printed_line in table.lines for word in printed_line.words):
            ImageDraw.Draw(image).text(word.bbox[:2], word.text, fill=0)
        image.save(stream, "PNG", dpi=(300, 300))
        engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
        engine.recognize.return_value = OcrResult(table.lines)
        with (
            patch.object(reader, "engine_for", return_value=engine),
            patch.object(reader, "short_for_ink", return_value=(False, 0)),
            patch.object(numeric_grid, "candidate", return_value=True),
            patch.object(numeric_grid, "reconstruct", return_value=(table, False)),
            patch("heocr.pdf.numeric_wraps.join", return_value=None),
            patch("heocr.pdf.numeric_headers.recover", side_effect=lambda table, *rest: titled(table)),
            patch("heocr.ocr.table_turns.numeric_turn", return_value=0),
            patch("heocr.pdf.numeric_lattice.bundled", return_value=None),
        ):
            doc = heocr.extract(stream.getvalue(), check_numbers=False, ocr_try_turns=False)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc


if __name__ == "__main__":
    unittest.main()
