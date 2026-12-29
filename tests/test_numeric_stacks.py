"""Number tables that stand below each other on a scan, on invented sheets. No OCR executable or weights."""
from io import BytesIO
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf.numeric_stacks import lines_beside, tables_below
from heocr.pdf.ocrrows import Piece, TableRows

X = [10, 200, 340, 480]
TITLE = "Boats hired on the lake"
HEAD = ["Season", "Rowing boats", "Sailing boats", "Pedal boats"]


def printed(text, x, y):
    words, at = [], x
    for part in text.split():
        words.append(OcrWord(part, [at, y, at + 7 * len(part), y + 14], 94))
        at += 7 * len(part) + 6
    return OcrLine(text, [x, y, at - 6, y + 14], [94] * len(words), ("1", str(y)), words)


def years(first, count=4):
    return [[str(first + i)] + [str(1210 + 10 * i + c) for c in range(3)] for i in range(count)]


def grid(*rows, rtl=False):
    """A plain grid with one row for each list of cells, 30 pixels a row; a text alone is a line that starts in the second column."""
    out = []
    for i, row in enumerate(rows):
        row = ["", row, "", ""] if isinstance(row, str) else row
        out.append([[Piece(line, line.words)] if text and (line := printed(text, x, 60 + 30 * i)) else [] for text, x in zip(row, X)])
    boxes = [[[a, 56 + 30 * i, b, 86 + 30 * i] for a, b in zip(X, X[1:] + [620])] for i in range(len(rows))]
    if rtl:
        out, boxes = [row[::-1] for row in out], [row[::-1] for row in boxes]
    return TableRows(out, [piece.line for row in out for cell in row for piece in cell], cell_boxes=boxes)


def texts(table):
    return [[" ".join(piece.text for piece in cell) for cell in row] for row in table.rows]


ABOVE = [printed(TITLE, 200, 20)]


class TablesBelowTest(unittest.TestCase):
    def test_each_table_has_its_own_heading_and_no_title(self):
        for rtl in (False, True):
            with self.subTest(rtl=rtl):
                table = grid(HEAD, *years(1990), ["", "", "", ""], TITLE, HEAD, *years(1994), TITLE, HEAD, *years(1998), rtl=rtl)
                parts = tables_below(table, ABOVE)
                turned = -1 if rtl else 1
                self.assertEqual([[row[::turned] for row in texts(part)][:2] for part in parts],
                                 [[HEAD, years(first)[0]] for first in (1990, 1994, 1998)])
                self.assertEqual([len([row for row in texts(part) if any(row)]) for part in parts], [5, 5, 5])
                for part in parts:
                    self.assertEqual(len(part.rows), len(part.cell_boxes))
                    self.assertNotIn(TITLE, [line.text for line in part.lines])

    def test_a_badly_read_heading_under_the_same_title(self):
        head = ["Seasom", "Rovving", "", "Pedal boats"]
        self.assertEqual(len(tables_below(grid(HEAD, *years(1990), TITLE, head, *years(1994)), ABOVE)), 2)
        self.assertEqual(len(tables_below(grid(HEAD, *years(1990), "Prices of tickets", head, *years(1994)), ABOVE)), 1)

    def test_a_title_of_other_words(self):
        self.assertEqual(len(tables_below(grid(HEAD, *years(1990), "Prices asked for one hour", HEAD, *years(1994)), ABOVE)), 2)

    def test_group_names_with_words_of_the_title_are_no_title(self):
        above = [printed("Rowing and sailing boats hired on the lake by season and price", 200, 20)]
        table = grid(HEAD, *years(1990), ["", "Rowing", "", "sailing boats"], ["Season", "Rowing boats", "Sailing", "Canoes"], *years(1994))
        self.assertEqual(len(tables_below(table, above)), 1)

    def test_a_heading_of_several_rows_stays_whole(self):
        upper, middle = ["", "Boats with", "Boats with", "Boats with"], ["", "oars", "a sail", "pedals"]
        lower = ["Season", "hired", "hired", "hired"]
        names = [upper, middle, lower]
        parts = tables_below(grid(*names, *years(1990), TITLE, *names, *years(1994), TITLE, *names, *years(1998)), ABOVE)
        self.assertEqual([texts(part)[:3] for part in parts], [names] * 3)

    def test_a_tilted_heading_is_one_table_with_all_its_rows(self):
        # On a tilted page the names of one printed row stand in two rows of the grid.
        names = [["", "", "", "Pedal boats"], ["", "", "Sailing boats", ""], ["Season", "Rowing boats", "", ""]]
        parts = tables_below(grid(*names, *years(1990), TITLE, *names, *years(1994)), ABOVE)
        self.assertEqual([texts(part)[:3] for part in parts], [names] * 2)

    def test_names_that_stand_above_the_first_grid_belong_to_the_next_heading(self):
        upper = ["", "Boats with", "Boats with", "Boats with"]
        head = ["Season", "oars", "a sail", "pedals and"]
        above = ABOVE + [printed(name, x, 40) for name, x in zip(upper, X) if name]
        parts = tables_below(grid(head, *years(1990), TITLE, upper, head, *years(1994)), above)
        self.assertEqual([texts(part)[:2] for part in parts], [[head, years(1990)[0]], [upper, head]])

    def test_names_with_words_of_the_title_stay_in_the_heading(self):
        upper = ["", "on the lake", "hired", "Boats"]
        parts = tables_below(grid(upper, HEAD, *years(1990), TITLE, upper, HEAD, *years(1994)), ABOVE)
        self.assertEqual([texts(part)[:2] for part in parts], [[upper, HEAD]] * 2)

    def test_a_title_in_the_first_grid_is_the_title_of_the_next_table_too(self):
        title = "Boats of every kind that people hired on the lake in the summer"
        parts = tables_below(grid(title, HEAD, *years(1990), title, HEAD, *years(1994)), [])
        self.assertEqual([texts(part)[:2] for part in parts], [[["", title, "", ""], HEAD], [HEAD, years(1994)[0]]])

    def test_a_heading_over_several_columns_is_no_title_below_one(self):
        over = ["", "Boats of every kind that people hired there in summer", "", ""]
        parts = tables_below(grid(over, HEAD, *years(1990), TITLE, over, HEAD, *years(1994)), ABOVE)
        self.assertEqual([texts(part)[:2] for part in parts], [[over, HEAD]] * 2)

    def test_the_rest_of_a_line_between_two_tables_is_kept(self):
        table = grid(HEAD, *years(1990), TITLE, HEAD, *years(1994))
        line = table.lines[-len(years(1994)) * 4 - 4]  # "Season" of the second heading, read as one line with a word above it
        word = OcrWord("Open", [10, 212, 38, 226], 94)
        table.rows[6][0] = [Piece(line, list(line.words))]
        line.words.insert(0, word)
        table.rows[5][0] = [Piece(line, [word])]
        parts = tables_below(table, ABOVE)
        self.assertEqual(len(parts), 2)
        self.assertEqual([left.text for left in lines_beside(ABOVE + table.lines, table, parts)], [TITLE, TITLE, "Open"])

    def test_columns_named_by_numbers(self):
        title, head = ["", "Families", "by number", "of boats"], ["Season", "1", "2", "3"]
        parts = tables_below(grid(title, head, *years(1990), title, head, *years(1994)), [])
        self.assertEqual([texts(part)[:2] for part in parts], [[title, head]] * 2)

    def test_one_table_stays_one(self):
        part = ["", "Spring", "", ""]
        for rows in (
            [HEAD, *years(1990, 8)],
            [HEAD, *years(1990), part, *years(1994)],  # a heading over some rows
            [["", *TITLE.split()[:3]], HEAD, *years(1990), part, HEAD, *years(1994)],  # its column names again, over its next part
            [HEAD, *years(1990), TITLE, ["Season", "Kayaks", "Rafts", "Canoes"], *years(1994)],  # other columns
            [["", "Absolute", "numbers", "per season"], *years(1990), ["", "Percentages", "", ""], *years(1994),
             ["", "Absolute", "numbers", "per season"], *years(1998)],  # the label of two of its parts
            [HEAD, *years(1990), TITLE, HEAD],  # nothing below them
        ):
            with self.subTest(rows=len(rows)):
                table = grid(*rows)
                self.assertEqual([id(t) for t in tables_below(table, [])], [id(table)])


class ProseAtEdgeTest(unittest.TestCase):
    first = "The boats went out on the lake in groups of 12 people."
    second = "The last boats came back to the harbour before dark."

    def layout(self, rows, rtl=False, overlap=False):
        from heocr.pdf.reader import _sheet_tables

        table = grid(*rows, rtl=rtl)
        # The fit splits a sentence at column cuts, even through a continuous phrase.
        for row in table.rows:
            if sum(map(bool, row)) == 1:
                piece = next(cell.pop() for cell in row if cell)
                for cell, words in zip(row[1:], [piece.words[:4], piece.words[4:8], piece.words[8:]]):
                    if words:
                        cell.append(Piece(piece.line, words))
        if overlap:
            table.lines[1].bbox[3] = table.lines[2].bbox[1] + 1
        doc = Mock(_ocr_settings={"numeric_headers": False})
        result = OcrResult(table.lines)
        _, _, parts, _, _, other, _ = _sheet_tables(doc, result, None, table, rtl, None)
        self.assertEqual(len(parts), 1)
        return parts[0], [line.text for line in other]

    def test_heading_and_repeated_paragraph_leave_the_grid_in_order(self):
        paragraph = [self.first, self.second]
        body = [HEAD, *years(2000, 8)]
        for rtl in (True, False):
            with self.subTest(rtl=rtl):
                part, other = self.layout([TITLE, *paragraph, *body, *paragraph], rtl)
                self.assertEqual(other, [TITLE, *paragraph, *paragraph])
                self.assertEqual(texts(part), [row[::-1] if rtl else row for row in body])
                self.assertEqual(len(part.cell_boxes), len(body))
                self.assertEqual(len(part.lines), len(body) * len(HEAD))

    def test_released_note_keeps_its_number_and_the_readers_disagreement(self):
        from heocr.pdf.reader import _edge_numbers

        table = grid(*years(2000), "(?) Prices include tax and a ticket for the boat.")
        line = table.lines[-1]
        marker = Piece(line, line.words[:1])
        rest = Piece(line, line.words[1:])
        table.rows[-1] = [[marker], [rest], [], []]
        note = {"first": "", "second": "7", "second_model": "crnn"}
        readings = {id(marker): ("(7)", note, ()), id(rest): ("Another wording", None, ())}
        with patch("heocr.ocr.crnn.read_row_tables", return_value=readings) as read:
            title, released = _edge_numbers(None, None, table, TableRows(table.rows[:-1], table.lines[:-1]), [ABOVE[0], line])
        self.assertIs(title, ABOVE[0])
        self.assertEqual(read.call_args.args[2][0].rows, [table.rows[-1]])
        self.assertEqual(released.text, "(7) Prices include tax and a ticket for the boat.")
        self.assertEqual(released.words[0].text, "(7)")
        self.assertEqual(released.number_readings, [note])
        self.assertEqual(line.words[0].text, "(?)")

    def test_tightly_spaced_labels_with_cuts_in_the_gaps_stay(self):
        # One OCR line, with enough space for a column cut after each group of words.
        labels = "Boats for the island Boats for the island Boats for the island"
        line = printed(labels, 200, 60)
        for cut in X[2:]:
            self.assertFalse(any(word.bbox[0] < cut < word.bbox[2] for word in line.words))
        rows = [labels, labels, *years(2000)]
        part, other = self.layout(rows)
        self.assertEqual(other, [])
        self.assertEqual(len(part.rows), len(rows))

    def test_one_line_can_fit_the_cuts_by_chance_inside_a_paragraph(self):
        paragraph = [self.first, "Boats for the island leave when ice melts in the spring.", self.second]
        middle = printed(paragraph[1], 200, 60)
        self.assertFalse(any(w.bbox[0] < x < w.bbox[2] for w in middle.words for x in X[2:]))
        part, other = self.layout([*years(2000), *paragraph])
        self.assertEqual(other, paragraph)
        self.assertEqual(texts(part), years(2000))

    def test_prose_beside_the_first_row_is_not_a_separate_band(self):
        rows = [self.first, self.second, *years(2000)]
        part, other = self.layout(rows, overlap=True)
        self.assertEqual(other, [])
        self.assertEqual(len(part.rows), len(rows))

    def test_one_long_label_separate_columns_and_internal_notes_stay(self):
        names = ["At the start", "Boats for hire", "Seats per boat", "Available now"]
        for rows in ([self.first, HEAD, *years(2000)], [names, names, *years(2000)],
                     [*years(2000), self.first, self.second, *years(2004)]):
            with self.subTest(rows=rows):
                part, other = self.layout(rows)
                self.assertEqual(other, [])
                self.assertEqual(len(part.rows), len(rows))


class PageTest(unittest.TestCase):
    def read(self, fitted, paragraph=()):
        """Two tables of eight years on one page. ``fitted``: with the grid the table model gives, or without the model."""
        lines, rows, y = [], [], 20
        for first in (1980, 1990):
            lines.append(title := printed(TITLE, 200, y))
            if rows:
                rows.append([[], [Piece(title, title.words)], [], []])
            for row in [HEAD, *years(first, 8)]:
                y += 34
                line = [printed(text, x, y) for text, x in zip(row, X)]
                lines += line
                rows.append([[Piece(cell, cell.words)] for cell in line])
            y += 60
        for text in paragraph:
            lines.append(line := printed(text, 200, y))
            rows.append([[], [Piece(line, line.words)], [], []])
            y += 34
        page = Image.new("L", (640, y), 255)
        pen = ImageDraw.Draw(page)
        for line in lines:
            for word in line.words:
                pen.text(word.bbox[:2], word.text, fill=0)
        stream = BytesIO()
        page.save(stream, "PNG", dpi=(300, 300))
        boxes = [[[a, top - 4, b, top + 20] for a, b in zip(X, X[1:] + [620])] for row in rows
                 for top in [next(cell[0].bbox[1] for cell in row if cell)]]
        grid = TableRows(rows, lines[1:], cell_boxes=boxes)
        engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
        engine.recognize.return_value = OcrResult(lines)
        with (
            patch("heocr.pdf.reader.engine_for", return_value=engine),
            patch("heocr.ocr.table_turns.numeric_turn", return_value=0),
            patch("heocr.pdf.numeric_grid.candidate", return_value=True),
            patch("heocr.pdf.numeric_grid.prepare", side_effect=lambda image, dpi: (image.convert("L"), image, 0)),
            patch("heocr.pdf.numeric_lattice.bundled", return_value=object() if fitted else None),
            patch("heocr.pdf.numeric_lattice.refine", return_value=(grid, False)),
            patch("heocr.pdf.scantables.page_boxes", return_value=[]),
        ):
            doc = heocr.extract(stream.getvalue(), check_numbers=False)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertIn("ocr_tables_below", doc.pages[0].flags)
        self.assertEqual("ocr_numeric_edge_prose" in doc.pages[0].flags, bool(paragraph))
        self.assertEqual(doc.pages[0].signals.get("ocr_numeric_edge_prose"), len(paragraph) or None)
        return doc.blocks

    def test_only_the_released_lines_are_counted_not_the_title_between_tables(self):
        paragraph = [ProseAtEdgeTest.first, ProseAtEdgeTest.second]
        blocks = self.read(fitted=True, paragraph=paragraph)
        self.assertEqual([block.text for block in blocks if block.kind == "text"], [TITLE, TITLE, *paragraph])

    def test_amount_check_sees_both_tables_after_the_edge_paragraph_is_released(self):
        from heocr.ocr import amount_marks

        paragraph = [ProseAtEdgeTest.first, ProseAtEdgeTest.second]
        with patch.object(amount_marks, "check", wraps=amount_marks.check) as check:
            blocks = self.read(fitted=True, paragraph=paragraph)
        check.assert_called_once()
        checked = check.call_args.args[1]
        self.assertEqual([block.text for block in checked if block.kind == "text"], [TITLE, TITLE, *paragraph])
        tables = [block for block in checked if block.kind == "table"]
        self.assertEqual(tables, [block for block in blocks if block.kind == "table"])
        self.assertEqual([[cell.text for row in table.cells for cell in row] for table in tables],
                         [[value for row in [HEAD, *years(first, 8)] for value in row] for first in (1980, 1990)])

    def test_the_page_has_the_title_between_its_tables(self):
        blocks = self.read(fitted=True)
        self.assertEqual([block.kind for block in blocks], ["text", "table"] * 2)
        self.assertEqual([block.text for block in blocks if block.kind == "text"], [TITLE] * 2)
        for block, first in zip([block for block in blocks if block.kind == "table"], (1980, 1990)):
            self.assertEqual([[cell.text for cell in row] for row in block.cells], [HEAD, *years(first, 8)])

    def test_without_the_table_model_the_tables_are_apart_too(self):
        blocks = self.read(fitted=False)
        for block, first in zip([block for block in blocks if block.kind == "table"], (1980, 1990), strict=True):
            self.assertEqual([sorted(cell.text for cell in row) for row in block.cells][-9:], [sorted(row) for row in [HEAD, *years(first, 8)]])


if __name__ == "__main__":
    unittest.main()
