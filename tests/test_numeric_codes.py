"""A column of codes beside the row names of a number sheet, on invented tables. No OCR executable or weights."""
import unittest
from unittest.mock import patch

from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf.numeric_codes import apart, divided, second_code
from heocr.pdf.ocrrows import Piece, TableRows

WIDE = 760
NAMES = ["Boats and rafts", "Carts", "Kites and balloons", "Lamps", "Bells", "Drums and flutes", "Ropes", "Tents"]
CODES = ["11", "12-13", "14", "15,16", "17", "18", "19-21", "22"]


def words(text, x, y, space=5):
    out = []
    for part in text.split():
        out.append(OcrWord(part, [x, y, x + 8 * len(part), y + 14], 94))
        x += 8 * len(part) + space
    return out


def sheet(rows, *, rtl=False, code_at=10, name_at=70):
    """Three columns of figures and one of all text beside them, as the sheet's grid has it. ``rows``: (code, name, first figure)."""
    grid, boxes, lines = [], [], []
    for r, (code, name, first) in enumerate(rows):
        y = 40 + 30 * r
        text = words(code, code_at, y) + words(name, name_at, y)
        cells = [text] + [words(f"{first + 7 * k:,}" if isinstance(first, int) else first, 320 + 140 * k, y) for k in range(3)]
        places = [[a, y - 8, b, y + 22] for a, b in ((0, 300), (300, 440), (440, 580), (580, WIDE))]
        if rtl:  # the same sheet in a mirror
            for w in [w for cell in cells for w in cell]:
                w.bbox = [WIDE - w.bbox[2], w.bbox[1], WIDE - w.bbox[0], w.bbox[3]]
            places = [[WIDE - b, top, WIDE - a, bottom] for a, top, b, bottom in places]
        row = []
        for cell in cells:
            if cell:
                lines.append(OcrLine(" ".join(w.text for w in cell), [min(w.bbox[0] for w in cell), y, max(w.bbox[2] for w in cell), y + 14],
                                     [94] * len(cell), ("1", str(y)), cell))
            row.append([Piece(lines[-1], list(cell))] if cell else [])
        grid.append(row)
        boxes.append(places)
    return TableRows(grid, lines, cell_boxes=boxes)


def texts(table):
    return [[" ".join(w.text for piece in cell for w in piece.words) for cell in row] for row in table.rows]


def records(codes=CODES):
    return [(code, name, 1200 + 11 * k) for k, (code, name) in enumerate(zip(codes, NAMES))]


class CodesTest(unittest.TestCase):
    def test_codes_get_a_column_of_their_own(self):
        for rtl in (False, True):
            with self.subTest(rtl=rtl):
                table = sheet([("Code", "Goods", "")] + records(), rtl=rtl)
                out = apart(table)
                self.assertEqual([row[:2] for row in texts(out)], [["Code", "Goods"], *map(list, zip(CODES, NAMES))])
                self.assertEqual([row[2:] for row in texts(out)], [row[1:] for row in texts(table)])
                self.assertEqual({len(row) for row in out.rows}, {5})
                for row, places in zip(out.rows, out.cell_boxes):
                    self.assertEqual(len(places), 5)
                    for cell, (a, _, b, _) in zip(row, places):
                        self.assertTrue(all(a <= w.bbox[0] and w.bbox[2] <= b for piece in cell for w in piece.words))
                self.assertIs(out.lines, table.lines)

    def test_a_title_and_a_note_over_the_strip_stay_whole(self):
        table = sheet([("", "", "")] + records() + [("", "", "")])
        for r, text in ((0, "Table 7. Goods sold at the fair"), (-1, "A note under the table")):
            table.rows[r][0] = [Piece(table.lines[0], words(text, 20, 40 if r == 0 else 40 + 30 * (len(table.rows) - 1)))]
        out = texts(apart(table))
        self.assertEqual([out[0][:2], out[-1][:2]], [["", "Table 7. Goods sold at the fair"], ["", "A note under the table"]])

    def test_a_narrow_strip_needs_lines_without_a_code(self):
        close = [("10-11", name, first) for _, name, first in records()]
        self.assertEqual(len(apart(sheet(close, name_at=60)).rows[0]), 4)
        bare = [line for record in close for line in (record, ("", "and other goods", ""))]
        out = apart(sheet(bare, name_at=60))
        self.assertEqual([row[:2] for row in texts(out)[:2]], [["10-11", NAMES[0]], ["", "and other goods"]])

    def test_a_narrow_strip_shows_beside_centred_codes(self):
        rows = records(["10-11", "12", "13-14", "15-16", "17", "18-19", "20-21", "22-23"])
        table = sheet(rows, name_at=60)
        for row in (table.rows[1], table.rows[4]):
            code = row[0][0].words[0]
            code.bbox = [code.bbox[0] + 12, code.bbox[1], code.bbox[2] + 12, code.bbox[3]]
        self.assertEqual([row[:2] for row in texts(apart(table))], [[code, name] for code, name, _ in rows])

    def test_letters_and_numbers_are_two_columns(self):
        table = sheet([("Code", "Goods", "")] + records(), code_at=60, name_at=120)
        for row, letter in zip(table.rows, ["Part", *"ABCDEFGH"]):
            y = row[0][0].words[0].bbox[1]
            row[0].insert(0, Piece(row[0][0].line, words(letter, 10, y)))
        self.assertEqual([row[:3] for row in texts(apart(table))], [["Part", "Code", "Goods"], *map(list, zip("ABCDEFGH", CODES, NAMES))])

    def test_a_column_of_letters_can_be_there_already(self):
        def lettered(first, heading):
            table = sheet([(heading, "Goods", "")] + records(), code_at=60, name_at=120)
            for row, places, letter in zip(table.rows, table.cell_boxes, [first, *"ABCDEFGH"]):
                y = row[0][0].words[0].bbox[1]
                row.insert(0, [Piece(row[0][0].line, words(letter, 10, y))] if letter else [])
                places[:1] = [[0, y - 8, 50, y + 22], [50, y - 8, 300, y + 22]]
            return table

        out = apart(lettered("Part", "Code"))
        self.assertEqual([row[:3] for row in texts(out)], [["Part", "Code", "Goods"], *map(list, zip("ABCDEFGH", CODES, NAMES))])
        # Without a heading over each, the two can be one column: the table stays as it is.
        for first, heading in (("Part", ""), ("", "Code"), ("", "")):
            with self.subTest(first=first, heading=heading):
                table = lettered(first, heading)
                self.assertIs(apart(table), table)

    def test_row_numbers_stay_with_the_names(self):
        plain = [str(k) for k in range(1, 9)]
        for numbers in (plain, [f"{n}." for n in plain], [f"{n}." for n in range(21, 29)], ["1", "2", "3", "4", "1", "2", "3", "4"],
                        ["1.", "2.", "3.", "", "5.", "6.", "7.", "8."]):
            for rtl in (False, True):
                with self.subTest(numbers=numbers, rtl=rtl):
                    for head in ([], [("", "Goods", "")], [("Goods", "", "")], [("All goods", "", "")]):  # one heading, wherever it stands
                        table = sheet(head + records(numbers), rtl=rtl)
                        self.assertIs(apart(table), table)
                    # With a heading of their own they are a printed column.
                    out = texts(apart(sheet([("No", "Goods", "")] + records(numbers), rtl=rtl)))
                    self.assertEqual([row[0] for row in out], ["No", *numbers])
        # Codes that only happen to rise by one are codes.
        for codes in ([str(n) for n in range(31, 39)], ["1", *(str(n) for n in range(111, 118))]):
            with self.subTest(codes=codes):
                self.assertEqual(len(apart(sheet(records(codes))).rows[0]), 5)

    def test_names_that_go_on_in_a_second_line(self):
        def wrapped(codes):
            return sheet([("Code", "Goods", "")] + [line for record in records(codes) for line in (record, ("", "and other goods", ""))])

        out = texts(apart(wrapped(CODES)))
        self.assertEqual([row[:2] for row in out[1:]], [pair for code, name in zip(CODES, NAMES) for pair in ([code, name], ["", "and other goods"])])
        numbered = wrapped([f"{n}." for n in range(1, 9)])
        numbered.rows[0][0] = numbered.rows[0][0] and [Piece(numbered.lines[0], words("Goods", 70, 40))]
        self.assertIs(apart(numbered), numbered)

    def test_other_names_stay_one_column(self):
        for rows in (
            [("", name, first) for _, name, first in records()],
            records(["1990", "1991", "1992", "1993", "1994", "1995", "1996", "1997"]),  # years are names
            records(["11", "12", "", "", "", "", "", ""]),  # two numbers are no column
            [("", f"{10 * k + 1}-{10 * k + 10} workers", first) for k, (_, _, first) in enumerate(records())],  # sizes: words of the name
        ):
            table = sheet(rows)
            self.assertIs(apart(table), table)


class CodeOnceTest(unittest.TestCase):
    """The crop of a name can show the end of the column of codes beside it."""

    def test_the_code_at_its_end_of_the_name(self):
        for code, name, first, expected in (
            ("16", "16 Carts", True, ("16", "Carts")), ("16", "Carts 16", False, ("16", "Carts")), ("19-20", "19\u201320 Toys, new", True, ("19\u201320", "Toys, new")),
            ("35 B, C,", "35 B, C Mills", True, ("35 B, C", "Mills")), ("16", ": 16 Carts", True, (": 16", "Carts")),
            ("16", "Carts 16", True, None), ("16", "16 Carts", False, None), ("16", "6 Carts", True, None), ("16", "160 Carts", True, None),
            ("16", "16", True, None), ("16", "Carts", True, None), ("", "16 Carts", True, None)):
            with self.subTest(code=code, name=name, first=first):
                self.assertEqual(second_code(code, name, first), expected)

    def once(self, name, whole, *, reads=None, code_reads=None, rtl=False):
        """What the first row's name becomes: Tesseract has ``name``, the model reads ``reads`` there and ``whole`` in the undivided cell."""
        from heocr.ocr import crnn
        from heocr.pdf.reader import _code_once

        rows = records()
        rows[0] = ("11", name, rows[0][2])
        full = sheet(rows, rtl=rtl)
        table = apart(full)
        cut = divided(full, table)
        self.assertEqual(len(cut), len(CODES))
        (code,), (piece,) = table.rows[0][:2]
        self.assertEqual((code.text, piece.text), ("11", name))
        found = {id(code): (code_reads or "11", None, (("11", 0.9),)), id(piece): (reads, {"second": "11"}, tuple((f, 0.9) for f in crnn.figures(reads)))}
        asked = []

        def reader(doc, image, tables):
            asked.extend(piece for table in tables for row in table.rows for cell in row for piece in cell)
            return {} if whole is None else {id(piece): (whole, None, ()) for piece in asked}

        with patch.object(crnn, "read_row_tables", side_effect=reader):
            out = _code_once(None, None, table, cut, found)
        self.assertEqual({k: v for k, v in out.items() if k != id(piece)}, {id(code): found[id(code)]})
        self.assertEqual(len(asked) <= 1, True)
        return out[id(piece)], len(asked)

    def test_the_second_code_goes(self):
        self.assertEqual(self.once("Boats and rafts", "11 Boats and rafts", reads="11 Boats and rafts"), (("Boats and rafts", None, ()), 1))
        text, note, figures = self.once("Boats of 40 feet", "11 Boats of 48 feet", reads="11 Boats of 48 feet")[0]
        self.assertEqual((text, figures, note["first"], note["second"]), ("Boats of 48 feet", (("48", 0.9),), "40", "48"))

    def test_a_number_of_the_name_stays(self):
        kept = "11 Boats and rafts"
        for name, whole in (("11 Boats and rafts", "11 11 Boats and rafts"), ("11 Boats and rafts", "11 Boats and rafts"),  # Tesseract has it there
                            ("Boats and rafts", "11 11 Boats and rafts"), ("Boats and rafts", "17 Boats and rafts"), ("Boats and rafts", None)):
            with self.subTest(name=name, whole=whole), patch("heocr.pdf.numeric_codes.WORDS", 1):
                self.assertEqual(self.once(name, whole, reads=kept)[0][0], kept)

    def test_the_column_of_codes_is_never_changed(self):
        # The crop of a code can show the name too. That reading stays as it is.
        self.assertEqual(self.once("Boats", "11 Boats", reads="Boats", code_reads="11 Boats"), (("Boats", {"second": "11"}, ()), 0))

    def test_a_cell_divided_in_three_is_left(self):
        from heocr.pdf.reader import _code_once

        full = sheet(records())
        table = apart(full)
        code, name = table.rows[0][0][0], table.rows[0][1][0]
        table.rows[0][1:2] = [[Piece(name.line, name.words[:1])], [Piece(name.line, name.words[1:])]]
        found = {id(part): ("11 " + part.text, None, ()) for cell in table.rows[0][1:3] for part in cell}
        self.assertIs(_code_once(None, None, table, [piece for piece in divided(full, table) if piece.words[0] is code.words[0]], found), found)

    def test_names_without_a_second_code_are_not_read_again(self):
        for reads in ("Boats and rafts", "Boats and rafts 11", "1 Boats and rafts"):
            text, asked = self.once("Boats and rafts", "11 Boats and rafts", reads=reads)
            self.assertEqual((text[0], asked), (reads, 0))


if __name__ == "__main__":
    unittest.main()
