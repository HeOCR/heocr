"""A column of codes beside the row names of a number sheet, on invented tables. No OCR executable or weights."""
import unittest
from unittest.mock import patch

from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf.numeric_codes import apart, divided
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

    def test_a_strip_that_leans_with_the_page(self):
        # The page lies a little turned: down the sheet, the codes come to stand where the names began.
        for lean in (0.016, -0.016):
            for rtl in (False, True):
                with self.subTest(lean=lean, rtl=rtl):
                    many = [(f"{k + 11}-{k + 12}", NAMES[k % 8], 1200 + 11 * k) for k in range(0, 60, 2)]
                    table = sheet(many, rtl=rtl, name_at=66)
                    for w in [w for row in table.rows for cell in row for piece in cell for w in piece.words]:
                        by = lean * (w.bbox[1] - 480)
                        w.bbox = [w.bbox[0] + by, w.bbox[1], w.bbox[2] + by, w.bbox[3]]
                    self.assertEqual([row[:2] for row in texts(apart(table))], [[code, name] for code, name, _ in many])

    def test_a_strip_is_not_made_up_by_leaning(self):
        table = sheet([(code, name, first) for code, name, first in records()], name_at=70)
        for r, row in enumerate(table.rows):  # each name starts where its own code ends
            x = max(w.bbox[2] for w in row[0][0].words[: len(CODES[r].split())]) + 4
            row[0] = [Piece(row[0][0].line, words(CODES[r], 10, 40 + 30 * r) + words(NAMES[r], x, 40 + 30 * r))]
        self.assertIs(apart(table), table)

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


class ReadingTest(unittest.TestCase):
    """The text of cells that were taken to pieces for a column of codes."""

    def parts(self, seen):
        """``seen``: how the reader reads whole cells, by what they hold. The two parts of each cell that are given a text."""
        from heocr.ocr import crnn
        from heocr.pdf.reader import _SheetWords

        def reader(doc, image, tables):
            return {id(piece): (seen[piece.text], None, ()) for table in tables for row in table.rows for cell in row for piece in cell
                    if piece.text in seen}

        whole = sheet(records())
        table = apart(whole)
        cut = divided(whole, table)
        with patch.object(crnn, "read_row_tables", side_effect=reader):
            found = _SheetWords(None, None, [cut]).parts(table, cut)
        return [[(piece.text if found[id(piece)][0] is None else found[id(piece)][0]) if id(piece) in found else None
                 for cell in row[:2] for piece in cell] for row in table.rows]

    def test_only_the_cells_with_a_code_were_divided(self):
        whole = sheet([("", "Goods", 1100)] + records())
        cut = divided(whole, apart(whole))
        self.assertEqual(texts(cut), [[f"{code} {name}"] for code, name in zip(CODES, NAMES)])
        self.assertIsNone(divided(whole, whole))

    def test_a_cell_is_read_whole_and_its_words_shared_out(self):
        out = self.parts({"11 Boats and rafts": "11 Boats and crafts", "12-13 Carts": "12-18 Carts"})
        self.assertEqual(out, [["11", "Boats and crafts"], ["12-18", "Carts"], *map(list, zip(CODES[2:], NAMES[2:]))])

    def test_a_reading_that_can_t_be_shared_out_is_left(self):
        # A name in the code's place, a code in the name's, and nothing left for the code: these parts are read one by one.
        out = self.parts({"12-13 Carts": "12-13,Carts", "17 Bells": "17Bells"})
        self.assertEqual([out[1], out[4]], [[None, None]] * 2)
        self.assertEqual(out[0], ["11", "Boats and rafts"])



if __name__ == "__main__":
    unittest.main()
