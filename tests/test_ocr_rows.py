"""Unruled tables on OCR pages (heocr.pdf.ocrrows): cells given back in rows. Values invented."""

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import heocr
from heocr.contract import Document
from heocr.ocr.shallow_skew import Layout
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import ocrrows
from heocr.pdf.ocrrows import table_rows
from heocr.pdf.tables import Rule

SCALE = 300 / 72  # pixels per point at 300 dpi
H = 40  # a line's height in pixels


def line(words: list[tuple[str, float, float]], top: float, block: str) -> OcrLine:
    """One OCR line of (text, left, right) words, Tesseract's order kept."""
    ws = [OcrWord(text, [x0, top, x1, top + H], 90.0) for text, x0, x1 in words]
    return OcrLine(" ".join(w.text for w in ws), [min(w.bbox[0] for w in ws), top, max(w.bbox[2] for w in ws), top + H],
                   [90.0] * len(ws), (block, "1"), ws)


# Three columns, read by Tesseract as three blocks, one after the other (right to left, the RTL order).
ROWS = [("17", "02.05.2021", "4,310"), ("23", "11.08.2021", "980"), ("31", "29.12.2021", "12,045"), ("42", "06.03.2022", "57")]
X = {0: (2000, 2080), 1: (1500, 1760), 2: (1000, 1150)}  # right column first


def column_major() -> list[OcrLine]:
    out = []
    for col in range(3):
        for r, row in enumerate(ROWS):
            out.append(line([(row[col], *X[col])], 300 + 80 * r, str(col + 1)))
    return out


class OcrRowsTest(unittest.TestCase):
    def test_two_widely_separated_headed_panels_keep_their_own_entries(self) -> None:
        from heocr.pdf.ocrpanels import headed_panels

        def column(edge, entries, block):
            return [line([(a, edge - 65, edge), (b, edge - 130, edge - 90), (str(120 + i), edge - 190, edge - 150)],
                         370 + 76 * i, block) for i, (a, b) in enumerate(entries)]

        right = column(2150, [("פתיחת", "חשבון"), ("עדכון", "כתובת"), ("הזמנת", "ציוד"), ("שינוי", "הרשאה")], "1")
        left = column(1060, [("קבלת", "טופס"), ("בדיקת", "רישום"), ("אישור", "בקשה"), ("תיאום", "בדיקה")], "2")
        heads = [line([("פעולות", 2070, 2150)], 263, "1"), line([("הערות", 990, 1060)], 265, "2")]
        (body,) = table_rows(right + left, SCALE, rtl=True)
        panels = headed_panels(body, right + left + heads, rtl=True)
        self.assertEqual(panels.columns, [[heads[0], *right], [heads[1], *left]])
        self.assertIsNone(headed_panels(body, right + left + heads[:1], rtl=True))
        body.horizontal_rules = True
        self.assertIsNone(headed_panels(body, right + left + heads, rtl=True))

    def test_piece_table_keeps_an_independently_spaced_sidebar_outside(self) -> None:
        from heocr.pdf.ocrrows import Piece, TableRows, split_table_sidebar

        texts = [("פריט", "כמות", "מחיר"), ("ספר", "4", "105"), ("מפתח", "5", "211"),
                 ("ידית", "6", "413"), ("תיק", "7", "284"), ("לוח", "8", "702")]

        def scanned(offsets):
            core = [[line([(text, x, x + 80)], 250 + 60 * r, str(x))
                     for text, x in zip(row, (2050, 1650, 1250), strict=True)] for r, row in enumerate(texts)]
            aside = [line([("הערות", 710, 785), ("למחסן", 600, 685)], 250 + 60 * r + offset, "aside")
                     for r, offset in enumerate(offsets)]
            grid = [[[Piece(item, item.words)] for item in row] + [[Piece(aside[r], aside[r].words)] if r < len(aside) else []]
                    for r, row in enumerate(core)]
            return TableRows(grid, [item for row in core for item in row] + aside), aside

        table, notes = scanned((0, 14, 18, 17))
        fitted, sidebar = split_table_sidebar(table, SCALE, rtl=True)
        self.assertEqual(sidebar, notes)
        self.assertEqual([[cell[0].text for cell in row] for row in fitted.rows], [list(row) for row in texts])
        aligned, _ = scanned((0, 0, 0, 0))
        self.assertIsNone(split_table_sidebar(aligned, SCALE, rtl=True))

    def test_tilted_table_requires_text_above_and_in_its_column(self) -> None:
        from heocr.pdf import reader

        places = Layout(.65, 1240)
        tables = table_rows(column_major(), SCALE, rtl=True)
        bounds = reader._level_ocr_tables(tables, places)
        below = line([("תודה", 1400, 1540)], 655, "text")
        caption = line([("סיכום", 1400, 1540)], 220, "text")
        adjacent = line([("הערה", 500, 640)], 220, "text")
        alongside = line([("הערה", 1400, 1540)], 320, "text")
        self.assertNotEqual(reader._split_ocr_table_paragraphs([caption, below], tables, places, bounds)[1].paragraph,
                            below.paragraph)
        for previous in (adjacent, alongside):
            self.assertEqual(reader._split_ocr_table_paragraphs([previous, below], tables, places, bounds),
                             [previous, below])

    def test_one_alphabetical_sequence_continues_down_both_columns(self) -> None:
        right = ("אגוז", "בצל", "גזר", "דבש", "ורד", "חיטה")
        left = ("כרוב", "לימון", "מלח", "נענע", "פלפל", "תאנה")
        first = [line([(word, 2000, 2090)], 350 + 80 * j, "1") for j, word in enumerate(right)]
        second = [line([(word, 850, 950)], 350 + 80 * j, "2") for j, word in enumerate(left)]
        heading = line([("מצרכים", 1250, 1500)], 275, "3")
        source = first + [heading] + second
        lists = []
        self.assertEqual(table_rows(source, SCALE, rtl=True, column_lists=lists), [])
        ordered = ocrrows.place_column_lists(source, lists)
        self.assertEqual([item.text for item in ordered], [heading.text, *right, *left])
        self.assertIs(ordered[1].words, first[0].words)
        self.assertEqual(len({item.paragraph for item in ordered[1:]}), 1)

        # Keep the same order if OCR read the two entries as one line.
        across = [line([(a, 2000, 2090), (b, 850, 950)], 350 + 80 * j, "1")
                  for j, (a, b) in enumerate(zip(right, left))]
        lists = []
        self.assertEqual(table_rows([heading, *across], SCALE, rtl=True, column_lists=lists), [])
        ordered = ocrrows.place_column_lists([heading, *across], lists)
        self.assertEqual([item.text for item in ordered], [heading.text, *right, *left])
        self.assertEqual({id(word) for item in ordered for word in item.words},
                         {id(word) for item in [heading, *across] for word in item.words})

        # A paired glossary can be in alphabetical order on just one side.
        paired = [line([(word, 850, 950)], 350 + 80 * j, "2")
                  for j, word in enumerate((left[3], left[0], left[5], left[2], left[1], left[4]))]
        (table,) = table_rows(first + paired, SCALE, rtl=True)
        self.assertEqual([[cell[0].text for cell in row] for row in table.rows],
                         [[a.text, b.text] for a, b in zip(first, paired)])

    def test_list_numbers_continue_across_the_gutter(self) -> None:
        def items(first, x):
            return [line([(f"({n + first}) פריט", x, x + 150)], 350 + 80 * n, str(x))
                    for n in range(6)]

        right = items(1, 2000)
        self.assertEqual(table_rows(right + items(7, 900), SCALE, rtl=True), [])
        self.assertEqual(len(table_rows(right + items(1, 900), SCALE, rtl=True)), 1)

    def test_shallow_tilt_keeps_distant_amounts_with_their_labels(self) -> None:
        charges = [("חניה", "1,730"), ("ביקור", "65"), ("חלק", "240"), ("לתשלום", "2,035")]
        for angle in (-0.75, 0.75):
            with self.subTest(angle=angle):
                pieces = []
                for col, (x0, x1) in enumerate(((2000, 2180), (400, 540))):
                    for r, row in enumerate(charges):
                        top = 300 + 120 * r + math.tan(math.radians(angle)) * ((x0 + x1) / 2 - 1250)
                        pieces.append(line([(row[col], x0, x1)], top, str(col)))
                self.assertEqual(table_rows(pieces, SCALE, rtl=True), [])
                original = [piece.bbox for piece in pieces]
                with Layout(angle, 1250).lines(pieces):
                    tables = table_rows(pieces, SCALE, rtl=True)
                self.assertEqual([piece.bbox for piece in pieces], original)
                self.assertEqual(tables[0].bbox, [400, min(box[1] for box in original), 2180, max(box[3] for box in original)])
                actual = [[" ".join(p.text for p in cell) for cell in row] for table in tables for row in table.rows]
                self.assertEqual(actual, [list(row) for row in charges])

    def test_columns_read_one_after_another_come_back_in_rows(self) -> None:
        lines = column_major()
        tables = table_rows(lines, SCALE, rtl=True)
        self.assertEqual(len(tables), 1)
        table = tables[0]
        texts = [[" ".join(p.text for p in cell) for cell in row] for row in table.rows]
        self.assertEqual(texts, [list(row) for row in ROWS])
        self.assertEqual(len(table.lines), len(lines))
        self.assertEqual(table.duplicates, 0)

    def test_form_tracks_cut_from_a_table_stay_together_before_it(self) -> None:
        from heocr.pdf import reader

        right = [line([("תאריך: 21.09.2026", 2140, 2350)], 140, "right"),
                 line([("אישור: התקבל", 2140, 2350)], 220, "right")]
        left = [line([("מספר תיק: 873291", 1210, 1380)], 140, "left"),
                line([("טלפון: 000-123-4567", 1210, 1380)], 220, "left")]
        later = line([("הערות לתשלום", 2040, 2300)], 670, "later")
        check = {"first": "873293", "second": "873291"}
        left[0].number_readings.append(check)
        source = [*right, later, *left, *column_major()]
        tables = table_rows(source, SCALE, rtl=True)
        self.assertEqual([texts(table) for table in tables], [[list(row) for row in ROWS]])
        held = {id(item) for table in tables for item in table.lines}
        remaining = [item for item in source if id(item) not in held]
        doc = Document("", 0, "pdf", "invented OCR lines")
        engine = SimpleNamespace(lang="heb", psm=3, version="scripted")
        records = reader._OcrLineRecords()
        reader._ocr_blocks(doc, 0, engine, OcrResult(remaining), SCALE, line_records=records)
        right_block, later_block, left_block = doc.blocks
        table_blocks, _ = reader._ocr_row_tables(doc, 0, engine, tables, SCALE)
        reader._place_ocr_row_tables(doc, 0, table_blocks, tables, SCALE, Layout(0, 1250 / SCALE), [], records)
        self.assertEqual(doc.blocks, [right_block, left_block, *table_blocks, later_block])
        self.assertEqual(left_block.checks, {"number_readings": [check]})

    def test_left_to_right_document_reads_columns_left_first(self) -> None:
        table = table_rows(column_major(), SCALE, rtl=False)[0]
        self.assertEqual([" ".join(p.text for p in cell) for cell in table.rows[0]], list(reversed(ROWS[0])))

    def test_a_list_of_charges_with_wide_spaces_between_its_rows(self) -> None:
        """Labels on one side, amounts on the other: read as two columns, its rows two line heights apart."""
        charges = [("חניה", "1,730"), ("ביקור", "65"), ("חלק חילוף", "240"), ("לתשלום", "₪ 2,035")]

        def read(pitch, left):
            return [line([(text, *x)], 300 + pitch * r, block) for block, x, column in (("1", (2000, 2180), 0), ("2", (900, 1040), 1))
                    for r, text in enumerate(row[column] for row in left)]
        (table,) = table_rows(read(120, charges), SCALE, rtl=True)
        self.assertEqual([[" ".join(p.text for p in cell) for cell in row] for row in table.rows], [list(row) for row in charges])
        self.assertEqual(table_rows(read(200, charges), SCALE, rtl=True), [])  # too far apart to be one list
        # One more row that does not fit the columns must not cost the table its close rows.
        close = read(80, charges)
        odd = [line([("סך", 1950, 2180)], 620 + 60, "3"), line([("75", 1880, 1930)], 620 + 60, "4"), line([("9", 900, 940)], 620 + 60, "5")]
        (table,) = table_rows(close + odd, SCALE, rtl=True)
        self.assertEqual(len(table.rows), len(charges))
        words = [("חניה", "בחצר"), ("ביקור", "בבוקר"), ("חלק", "חדש"), ("סוף", "היום")]
        self.assertEqual(table_rows(read(120, words), SCALE, rtl=True), [])  # two columns of words

    def test_column_names_above_a_widely_spaced_list_belong_to_it(self) -> None:
        names, rows = ("סעיף", "תכנון", "בפועל"), [("גינון", "2,150", "1,980"), ("ניקיון", "640", "705"), ("תאורה", "75", "90")]
        columns = ((2000, 2120), (1500, 1620), (1000, 1120))

        def read(names, pitch=120, above=120):
            out = []
            for c, x in enumerate(columns):  # column by column, as Tesseract can give them
                out += [line([(names[c], *x)], 300 - above, str(c + 1))] if c < len(names) else []
                out += [line([(row[c], *x)], 300 + pitch * r, str(c + 1)) for r, row in enumerate(rows)]
            return [[" ".join(p.text for p in cell) for cell in row] for table in table_rows(out, SCALE, rtl=True) for row in table.rows]
        self.assertEqual(read(names), [list(names), *map(list, rows)])
        self.assertEqual(read(names[:2]), [["סעיף", "תכנון", ""], *map(list, rows)])  # one column without a name
        self.assertEqual(read(names, above=300), [list(row) for row in rows])  # too far above
        self.assertEqual(read(("טלפון", "2031", "בפועל")), [list(row) for row in rows])  # no names
        rows.pop()
        self.assertEqual(read(names), [])  # names and two rows are no table: another reading may find all of it

    def test_a_line_of_boxes_or_fields_is_no_row_of_names(self) -> None:
        charges = [("שכירות", "310"), ("קסדה", "45"), ("לתשלום", "355")]

        def read(above, boxes=(), at=180):
            out = [line([(text, *x)], at, str(k)) for k, (text, x) in enumerate(zip(above, ((2000, 2180), (900, 1040))))]
            out += [line([(row[c], *x)], 300 + 120 * r, str(c + 1)) for c, x in enumerate(((2000, 2180), (900, 1040))) for r, row in enumerate(charges)]
            return [[" ".join(p.text for p in cell) for cell in row] for table in table_rows(out, SCALE, rtl=True, boxes=boxes) for row in table.rows]
        rows = [list(row) for row in charges]
        self.assertEqual(read(("פריט", "מחיר")), [["פריט", "מחיר"], *rows])
        self.assertEqual(read(("בוקר", "ערב"), [(2200, 178, 2240, 218), (1060, 178, 1100, 218)]), rows)  # painted out, one was ticked
        self.assertEqual(read(("מספר", "חדר"), [(600, 160, 880, 235)]), rows)  # a number in boxes stood there
        self.assertEqual(read(("פריט", "מחיר"), [(2200, 60, 2240, 100), (2200, 700, 2240, 740)]), [["פריט", "מחיר"], *rows])  # boxes in other lines
        self.assertEqual(read(("☐ בוקר", "☒ ערב")), rows)
        self.assertEqual(read(("שם:", "דפנה")), rows)
        # The same line below the list stays out of it, as before.
        self.assertEqual(read(("בוקר", "ערב"), [(2200, 658, 2240, 698)], at=660), rows)

    @staticmethod
    def two_page_columns(shift):
        """Labels and amounts in each of two page columns; those on the left stand ``shift`` pixels lower. Read column by column."""
        goods = ("לחם", "חלב", "ביצים", "תפוחים", "קמח", "סוכר", "שמן", "מלח")
        return [line([(f"{100 + 10 * r + side}" if amounts else goods[r], *x)], 300 + 60 * r + shift * side, f"{side}{amounts}")
                for side, xs in enumerate((((2000, 2200), (1500, 1640)), ((1200, 1400), (700, 840))))
                for amounts, x in enumerate(xs) for r in range(len(goods))]

    def test_the_tables_of_two_page_columns_are_two_tables(self) -> None:
        """The rows have the same distance from each other in both, but they are not level: no row goes over both columns."""
        tables = table_rows(self.two_page_columns(26), SCALE, rtl=True)
        self.assertEqual([(len(t.rows), len(t.rows[0])) for t in tables], [(8, 2)] * 2)
        self.assertEqual(sorted(t.column for t in tables), [(700, 1400), (1500, 2200)])

    def test_rows_that_are_level_over_the_whole_page_are_one_table(self) -> None:
        tables = table_rows(self.two_page_columns(0), SCALE, rtl=True)
        self.assertEqual([(len(t.rows), len(t.rows[0]), t.column) for t in tables], [(8, 4, None)])

    @staticmethod
    def running(text, left, right, top, block):
        """A line of running text from ``left`` to ``right``, its first word on the right."""
        words = text.split()
        step = (right - left) / len(words)
        return line([(word, right - step * (k + 1) + 12, right - step * k) for k, word in enumerate(words)], top, block)

    def test_running_text_in_both_columns_tells_them_apart_also_when_their_rows_are_level(self) -> None:
        text = "אנו מודיעים בזה כי הוגשו בקשות אלה לפי החוק"
        notices = [self.running(text, left, right, top, f"t{left}") for left, right in ((1500, 2200), (720, 1440)) for top in (150, 210)]
        rows = self.two_page_columns(0)
        tables = table_rows([*notices, *rows], SCALE, rtl=True)
        self.assertEqual([(len(t.rows), len(t.rows[0])) for t in tables], [(8, 2)] * 2)
        columns = ocrrows.page_columns([*notices, *rows], SCALE, rtl=True)
        self.assertEqual([len(column) for column in columns], [18, 18])
        self.assertGreater(min(item.bbox[0] for item in columns[0]), max(item.bbox[2] for item in columns[1]))  # the right one first

    def test_text_over_the_whole_page_leaves_a_wide_table_whole(self) -> None:
        text = "אנו מודיעים בזה כי הוגשו בקשות אלה לפי החוק ולפי התקנות שהותקנו על פיו"
        over = [self.running(text, 700, 2200, top, "t") for top in (90, 150, 210)]
        rows = self.two_page_columns(0)
        tables = table_rows([*over, *rows], SCALE, rtl=True)
        self.assertEqual([(len(t.rows), len(t.rows[0])) for t in tables], [(8, 4)])
        self.assertEqual(len(ocrrows.page_columns([*over, *rows], SCALE, rtl=True)), 1)

    def test_one_line_of_text_over_both_sides_is_enough_to_leave_a_form_whole(self) -> None:
        text = "אנו מודיעים בזה כי הוגשו בקשות אלה לפי החוק"
        notices = [self.running(text, left, right, top, f"t{left}") for left, right in ((1500, 2200), (720, 1440)) for top in (150, 210)]
        over = self.running(text, 720, 2200, 1000, "o")
        self.assertEqual(len(ocrrows.page_columns([*notices, *self.two_page_columns(0)], SCALE, rtl=True)), 2)
        self.assertEqual(len(ocrrows.page_columns([*notices, *self.two_page_columns(0), over], SCALE, rtl=True)), 1)
        marks = [self.running("4 | 0 | 5 | 7 | 6", left, right, top, f"t{left}") for left, right in ((1500, 2200), (720, 1440)) for top in (150, 210)]
        self.assertEqual(len(ocrrows.page_columns([*marks, *self.two_page_columns(0)], SCALE, rtl=True)), 1)

    @staticmethod
    def ruled(*vertical):
        """The rulings of a page, (x, top, bottom) in its pixels."""
        return lambda: ([], [Rule(x / SCALE, top / SCALE, bottom / SCALE) for x, top, bottom in vertical])

    def test_a_rule_between_two_columns_of_a_dictionary(self) -> None:
        """Headwords with short explanations. The rows that are level by chance look like a table over both columns."""
        def column(left, tops, block):
            return [line([("ערך", left + 340, left + 460), ("פירוש", left + 130, left + 330)], top, block) for top in tops]

        tops = range(300, 1800, 100)
        page = column(1300, tops, "1") + column(300, [top if k < 6 else top + 50 for k, top in enumerate(tops)], "2")
        self.assertEqual([len(table.rows) for table in table_rows(page, SCALE, rtl=True, rulings=self.ruled())], [6])
        self.assertEqual(table_rows(page, SCALE, rtl=True, rulings=self.ruled((1150, 290, 900), (1152, 910, 1850))), [])  # a scan has it in two parts
        self.assertEqual(len(table_rows(page, SCALE, rtl=True, rulings=self.ruled((1150, 290, 900)))), 1)  # too short

    @staticmethod
    def verse(left, tops, block, words=("שיר", "ערב", "בהר", "רחוק")):
        """A column of verse: lines of phrases, ragged where they end."""
        out = []
        for k, top in enumerate(tops):
            count = 3 + k % 2
            width = 600 // len(words)
            out.append(line([(words[(k + n) % len(words)], left + 600 - (n + 1) * width + 10, left + 600 - n * width - 10)
                             for n in range(count)], top, block))
        return out

    def test_columns_of_verse_with_a_rule_between_them_are_no_table(self) -> None:
        """Verse in two columns on one leading: every row is level with one beside it, as a table's are. The rule and the phrases on
        both sides tell them apart."""
        tops = range(300, 1500, 60)
        page = self.verse(1300, tops, "1") + self.verse(300, tops, "2")
        self.assertTrue(table_rows(page, SCALE, rtl=True, cell_lines=True))  # no rule: two columns of cells
        rule = self.ruled((1100, 290, 1500))
        self.assertEqual(table_rows(page, SCALE, rtl=True, rulings=rule), [])
        self.assertEqual(table_rows(page, SCALE, rtl=True, cell_lines=True, rulings=rule), [])
        columns = ocrrows.verse_columns(page, SCALE, True, rule)
        self.assertEqual([len(column) for column in columns], [len(tops), len(tops)])
        self.assertTrue(all(line.bbox[0] >= 1300 for line in columns[0]))  # the right column first
        for rulings in (self.ruled((1100, 290, 700)), None):  # a short rule is none, but the bare strip between them still divides them
            self.assertEqual([len(column) for column in ocrrows.verse_columns(page, SCALE, True, rulings)], [len(tops), len(tops)])

    def test_columns_of_verse_with_no_rule_are_divided_at_the_bare_strip_between_them(self) -> None:
        """A title over both columns is read before them, a line over both under them after them."""
        tops = range(300, 2700, 60)  # a page's worth: a line or two may run over the strip
        title = line([("שירים", 1000, 1200), ("ופזמונים", 700, 980)], 200, "0")
        end = line([("סוף", 1000, 1200), ("הספר", 700, 980)], 2800, "3")
        page = [title, *self.verse(1300, tops, "1"), *self.verse(300, tops, "2"), end]
        columns = ocrrows.verse_columns(page, SCALE, True, None)
        self.assertEqual([len(column) for column in columns], [len(tops) + 1, len(tops) + 1])
        self.assertIs(columns[0][0], title)
        self.assertIs(columns[1][-1], end)
        self.assertTrue(all(line.bbox[0] >= 1300 for line in columns[0][1:]))  # the right column first
        narrow = self.verse(1300, tops, "1") + self.verse(705, tops, "2")  # a strip narrower than half a line's height is no gutter
        self.assertEqual(len(ocrrows.verse_columns(narrow, SCALE, True, None)), 1)

    def test_a_running_head_in_pieces_stays_one_row_over_both_columns(self) -> None:
        """The chapter stands over the strip, the book's name and the page number over one column each."""
        tops = range(300, 2700, 60)
        chapter = line([("פרק", 1000, 1200), ("שלישי", 700, 980)], 200, "0")
        book, number = line([("שירים", 1500, 1700)], 204, "1"), line([("עמוד", 400, 520)], 196, "2")
        right, left = self.verse(1300, tops, "3"), self.verse(300, tops, "4")
        head = []
        columns = ocrrows.verse_columns([number, chapter, book, *right, *left], SCALE, True, None, head)
        self.assertEqual({id(x) for x in head}, {id(book), id(chapter), id(number)})
        self.assertEqual([len(column) for column in columns], [len(tops) + 3, len(tops)])
        self.assertEqual([id(x) for x in columns[1]], [id(x) for x in left])
        head = []
        ocrrows.verse_columns([number, book, *right, *left], SCALE, True, None, head)  # nothing over the strip: each stays with its column
        self.assertEqual(head, [])

    def test_a_running_head_read_in_two_lines_stays_one_row(self) -> None:
        """The book and the chapter come as one line, which begins where the right column does; the page number stands alone."""
        tops = range(300, 2700, 60)
        both = line([("שירים", 1710, 1890), ("פרק", 1000, 1200), ("שלישי", 700, 980)], 200, "0")
        number = line([("עמוד", 400, 520)], 196, "2")
        right, left = self.verse(1300, tops, "3"), self.verse(300, tops, "4")
        head = []
        columns = ocrrows.verse_columns([number, both, *right, *left], SCALE, True, None, head)
        self.assertEqual({id(x) for x in head}, {id(both), id(number)})
        self.assertEqual([id(x) for x in columns[1]], [id(x) for x in left])

    def test_a_first_line_too_long_for_its_column_is_no_running_head(self) -> None:
        """No head: the first line of the right column runs over the strip. The line beside it still opens the left column."""
        tops = range(300, 2700, 60)
        right, left = self.verse(1300, tops, "1"), self.verse(300, tops, "2")
        right[0] = line([("שיר", 1710, 1890), ("ערב", 1410, 1690), ("בהר", 1110, 1390), ("רחוק", 860, 1090)], 300, "1")
        left[0] = line([("שיר", 710, 840), ("ערב", 510, 690), ("בהר", 310, 490)], 300, "2")
        head = []
        columns = ocrrows.verse_columns([*right, *left], SCALE, True, None, head)
        self.assertEqual(([[id(x) for x in column] for column in columns], head), ([[id(x) for x in right], [id(x) for x in left]], []))

    def test_a_bare_strip_between_labels_and_figures_leaves_the_table(self) -> None:
        tops = range(300, 1500, 60)
        labels = self.verse(1300, tops, "1")
        figures = [line([(f"{k}4,5", 600, 800)], top, "2") for k, top in enumerate(tops)]
        self.assertEqual(len(ocrrows.verse_columns([*labels, *figures], SCALE, True, None)), 1)

    def test_notes_beside_running_text_on_a_leading_of_their_own_are_no_columns(self) -> None:
        """Side notes are set between the lines of the text beside them, not level with them."""
        page = self.verse(1300, range(300, 1500, 60), "1") + self.verse(300, range(330, 1500, 90), "2")
        self.assertEqual(len(ocrrows.verse_columns(page, SCALE, True, None)), 1)

    def test_a_rule_between_a_column_of_labels_and_one_of_figures_leaves_the_table(self) -> None:
        tops = range(300, 1500, 60)
        labels = self.verse(1300, tops, "1")
        figures = [line([(f"{k}4,5", 600, 800)], top, "2") for k, top in enumerate(tops)]
        rule = self.ruled((1100, 290, 1500))
        self.assertTrue(table_rows([*labels, *figures], SCALE, rtl=True, cell_lines=True, rulings=rule))
        self.assertEqual(len(ocrrows.verse_columns([*labels, *figures], SCALE, True, rule)), 1)

    def test_a_rule_inside_a_table_of_two_columns_leaves_it_whole(self) -> None:
        tops = range(300, 1200, 70)
        page = [line([(f"סעיף{k}", 1300, 1500)], top, "1") for k, top in enumerate(tops)] + [line([(f"{k}45", 900, 1000)], top, "2") for k, top in enumerate(tops)]
        found = [table_rows(page, SCALE, rtl=True, rulings=rulings) for rulings in (self.ruled(), self.ruled((1150, 290, 1200)))]
        self.assertEqual([[len(row) for row in table.rows] for table in found[0]], [[2] * len(tops)])
        self.assertEqual([table.rows for table in found[1]], [table.rows for table in found[0]])

    def test_a_table_is_placed_in_its_page_column(self) -> None:
        from types import SimpleNamespace
        from heocr.pdf.reader import _joins_tables, _place_tables

        def block(name, *bbox, kind="text"):
            return SimpleNamespace(name=name, bbox=list(bbox), kind=kind, flags=[])

        def placed(columns):
            doc = SimpleNamespace(blocks=[block("right, top", 300, 10, 500, 50), block("right, bottom", 300, 200, 500, 250),
                                          block("left, top", 50, 10, 250, 90), block("left, bottom", 50, 220, 250, 260)])
            _place_tables(doc, 0, tables, columns)
            return [b.name for b in doc.blocks]

        tables = [block("right table", 300, 60, 500, 190, kind="table"), block("left table", 50, 100, 250, 210, kind="table")]
        self.assertEqual(placed([(300, 500), (50, 250)]),
                         ["right, top", "right table", "right, bottom", "left, top", "left table", "left, bottom"])
        self.assertEqual(placed(()), ["right, top", "right table", "left table", "right, bottom", "left, top", "left, bottom"])
        self.assertTrue(_joins_tables([block("both", 50, 60, 500, 210, kind="table")], tables))
        self.assertFalse(_joins_tables(tables, tables))
        self.assertFalse(_joins_tables([block("below both", 50, 300, 500, 400, kind="table")], tables))

    def test_a_number_given_twice_is_dropped_once(self) -> None:
        # A number split over two blocks is read again whole, and both pieces then carry it and its box.
        lines = column_major()
        lines += [line([(row[1], *X[1])], 300 + 80 * r, "9") for r, row in enumerate(ROWS)]
        table = table_rows(lines, SCALE, rtl=True)[0]
        self.assertEqual([[" ".join(p.text for p in cell) for cell in row] for row in table.rows], [list(row) for row in ROWS])
        self.assertEqual(table.duplicates, len(ROWS))
        self.assertEqual(len(table.lines), len(lines))

    def test_a_table_read_row_by_row_keeps_tesseracts_order(self) -> None:
        # Each row is one Tesseract line, its cells a wide gap apart: Tesseract read the rows in order already.
        lines = [line([(row[0], *X[0]), (row[1], *X[1]), (row[2], *X[2])], 300 + 80 * r, "1") for r, row in enumerate(ROWS)]
        self.assertEqual(table_rows(lines, SCALE, rtl=True), [])

    def test_headed_numeric_rows_read_across_still_make_a_table(self) -> None:
        headings = ("פריט", "כמות", "סכום")
        values = [("ספר", "2", "75"), ("עט", "14", "130"),
                  ("תיק", "3", "425"), ("דפים", "6", "82")]
        lines = [line([(value, *X[column]) for column, value in enumerate(row)], 300 + 90 * r, "1")
                 for r, row in enumerate([headings, *values])]
        trailing = line([("יתרה לתשלום:", *X[0]), ("712", *X[2])], 750, "1")
        (table,) = table_rows([*lines, trailing], SCALE, rtl=True)
        self.assertTrue(table.row_major)
        self.assertEqual([[cell[0].text for cell in row] for row in table.rows],
                         [list(row) for row in [headings, *values]])
        self.assertEqual(table.lines, lines)
        self.assertEqual(table_rows(lines[1:], SCALE, rtl=True), [])
        self.assertEqual(table_rows(lines, SCALE, rtl=True, boxes=([2000, 400, 2040, 420],)), [])

    def test_a_number_split_over_two_blocks_keeps_its_whole_reading(self) -> None:
        # One piece keeps its part of the date ("02.05."), inside the box of the whole reading the other got.
        lines = column_major()
        lines = [line([(row[1][:6], 1500, 1640)], 300 + 80 * r, "0") for r, row in enumerate(ROWS)] + lines
        table = table_rows(lines, SCALE, rtl=True)[0]
        self.assertEqual([[" ".join(p.text for p in cell) for cell in row] for row in table.rows], [list(row) for row in ROWS])
        self.assertEqual(table.duplicates, len(ROWS))

    def test_leftover_marks_inside_a_number_are_dropped(self) -> None:
        lines = column_major()
        lines = [line([("1.", 1640, 1750)], 300 + 80 * r, "0") for r in range(len(ROWS))] + lines
        table = table_rows(lines, SCALE, rtl=True)[0]
        self.assertEqual([[" ".join(p.text for p in cell) for cell in row] for row in table.rows], [list(row) for row in ROWS])

    def test_overlapping_short_labels_are_not_discarded_as_numeric_marks(self) -> None:
        lines = column_major()
        lines += [line([("אב", 1640, 1750)], 300 + 80 * r, "9") for r in range(len(ROWS))]
        # The overlap leaves two distinct pieces in one band, so reconstruction must
        # decline the ambiguous table and preserve the original OCR lines.
        self.assertEqual(table_rows(lines, SCALE, rtl=True), [])

    def test_prose_in_two_columns_is_not_a_table(self) -> None:
        words_right = [("אחת", 2100, 2160), ("שתיים", 1990, 2080), ("שלוש", 1890, 1970), ("ארבע", 1790, 1870), ("חמש", 1700, 1770)]
        words_left = [("שש", 1300, 1350), ("שבע", 1200, 1280), ("שמונה", 1090, 1180), ("תשע", 1000, 1070), ("עשר", 900, 980)]
        lines = [line(words_right, 300 + 80 * r, "1") for r in range(5)] + [line(words_left, 300 + 80 * r, "2") for r in range(5)]
        self.assertEqual(table_rows(lines, SCALE, rtl=True), [])

    def test_two_rows_are_not_a_table(self) -> None:
        lines = [ln for ln in column_major() if ln.bbox[1] < 300 + 80 * 2]
        self.assertEqual(table_rows(lines, SCALE, rtl=True), [])

    def test_a_row_with_two_pieces_in_one_column_leaves_the_page_as_read(self) -> None:
        lines = column_major()
        # A second piece in the middle column's band of one row, longer than leftover marks and not part
        # of that row's date: the columns are not stable.
        lines.append(line([("QX-418", 1640, 1700)], 300 + 80 * 1, "4"))
        self.assertEqual(table_rows(lines, SCALE, rtl=True), [])

    def test_a_line_crossing_the_table_edge_keeps_the_page_as_read(self) -> None:
        lines = column_major()
        # A long caption line under the table whose first words sit in the table's last row band.
        lines.append(line([("סהכ", 2000, 2080), ("לתשלום", 1500, 1600), ("בשקלים", 1380, 1490), ("כולל", 1290, 1370), ("מעמ", 1200, 1280)], 300 + 80 * 3, "5"))
        tables = table_rows(lines, SCALE, rtl=True)
        for table in tables:
            taken = {id(w) for row in table.rows for cell in row for p in cell for w in p.words}
            for ln in table.lines:
                self.assertTrue(all(id(w) in taken for w in ln.words))



class OcrRowsReaderTest(unittest.TestCase):
    """A scanned page through the reader, with the fake Tesseract reading the table column by column."""

    FAKE = [sys.executable, str(Path(__file__).parent / "synth" / "fake_tesseract.py")]

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tessdata = Path(tmp.name) / "tessdata"
        tessdata.mkdir()
        (tessdata / "heb.traineddata").write_bytes(b"fake heb model")
        rows = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"]
        # A title line, then the table's three columns as three blocks, one after the other.
        for n, (word, x0, x1) in enumerate([("סיכום", 1900, 2080), ("תשלומים", 1600, 1860), ("לשנה", 1400, 1560)], start=1):
            rows.append(f"5\t1\t1\t1\t1\t{n}\t{x0}\t300\t{x1 - x0}\t{H}\t92.0\t{word}")
        for col in range(3):
            x0, x1 = X[col]
            for r, row in enumerate(ROWS):
                rows.append(f"5\t1\t{col + 2}\t1\t{r + 1}\t1\t{x0}\t{500 + 80 * r}\t{x1 - x0}\t{H}\t90.0\t{row[col]}")
        self.tsv = Path(tmp.name) / "columns.tsv"
        self.tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
        patcher = mock.patch.dict(os.environ, {"FAKE_TESSDATA": str(tessdata), "FAKE_TSV": str(self.tsv)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("TESSDATA_PREFIX", None)

    def extract(self):
        from tests.synth.pdf import PdfPage, make_pdf

        pdf = make_pdf([PdfPage(images=[(0, 0, 595, 842)], image_gray=0xFF)])
        return heocr.extract(pdf, tesseract=self.FAKE, ocr_model="heb", check_numbers=False)

    def test_each_panel_heading_and_entries_precede_the_next_panel(self):
        rows = [self.tsv.read_text(encoding="utf-8").splitlines()[0]]

        def write(block, number, x, y, words):
            rows.extend(f"5\t1\t{block}\t1\t{number}\t{i + 1}\t{x - 78 * i}\t{y}\t68\t{H}\t95.0\t{word}"
                        for i, word in enumerate(words))

        right = ("פתיחת חשבון", "עדכון כתובת", "הזמנת ציוד", "שינוי הרשאה")
        left = ("קבלת טופס", "בדיקת רישום", "אישור בקשה", "תיאום בדיקה")
        write(1, 1, 2070, 263, ["פעולות"])
        for i, item in enumerate(right):
            write(1, i + 2, 2070, 370 + 76 * i, [*item.split(), str(310 + i)])
        write(2, 1, 2070, 805, ["סוף", "הדוח"])
        write(3, 1, 1000, 265, ["הערות"])
        for i, item in enumerate(left):
            write(3, i + 2, 1000, 370 + 76 * i, [*item.split(), str(540 + i)])
        self.tsv.write_text("\n".join(rows), encoding="utf-8")
        doc = self.extract()
        self.assertTrue(all(block.kind == "text" for block in doc.blocks))
        self.assertEqual(doc.text.splitlines(), [
            "פעולות", *(f"{item} {310 + i}" for i, item in enumerate(right)),
            "הערות", *(f"{item} {540 + i}" for i, item in enumerate(left)), "סוף הדוח",
        ])

    def test_layout_tilt_restores_phone_to_form_row_and_keeps_source_boxes(self):
        from heocr.pdf import reader

        fields = [("טלפון", "000-123-4567"), ("שם", "ענן"), ("הזמנה", "25013"), ("כמות", "34")]
        header = self.tsv.read_text(encoding="utf-8").splitlines()[0]
        for angle in (-0.8, 0.8):
            with self.subTest(angle=angle):
                tsv = [header]
                tops = []
                for col, x in enumerate((2000, 400)):
                    for r, row in enumerate(fields, 1):
                        top = round(500 + 84 * r + math.tan(math.radians(angle)) * (x + 80 - 1240))
                        tops.append(top)
                        tsv.append(f"5\t1\t{col + 1}\t1\t{r}\t1\t{x}\t{top}\t160\t{H}\t95.0\t{row[col]}")
                self.tsv.write_text("\n".join(tsv) + "\n", encoding="utf-8")
                for coarse, estimates in ((0.0, [angle]), (angle, [0.0, angle])):
                    with self.subTest(coarse=coarse):
                        with mock.patch.object(reader, "skew_angle", return_value=coarse), \
                                mock.patch.object(reader.shallow_skew, "estimate", side_effect=estimates):
                            doc = self.extract()
                        (table,) = [b for b in doc.blocks if b.kind == "table"]
                        self.assertEqual([[cell.text for cell in row] for row in table.cells], [list(row) for row in fields])
                        for actual, original in zip(table.bbox, (400, min(tops), 2160, max(tops) + H)):
                            self.assertAlmostEqual(actual, original / SCALE)
                        self.assertNotIn("deskew_degrees", doc.pages[0].signals)

    def test_a_tilted_table_separates_text_from_its_closing(self):
        from heocr.pdf import reader

        angle = .65
        slope = math.tan(math.radians(angle))
        tsv = [self.tsv.read_text(encoding="utf-8").splitlines()[0]]

        def word(text, block, line, number, x, y, width):
            top = round(y + slope * (x + width / 2 - 1240))
            tsv.append(f"5\t1\t{block}\t1\t{line}\t{number}\t{x}\t{top}\t{width}\t{H}\t91.0\t{text}")

        for line, base, words in ((1, 300, ("סיכום", "תשלומים", "לשנה")), (2, 850, ("בברכה",))):
            for number, text in enumerate(words, 1):
                word(text, 1, line, number, 1900 - number * 240, base, 180)
        for col, (left, right) in X.items():
            for line, row in enumerate(ROWS, 1):
                word(row[col], col + 2, line, 1, left, 440 + line * 70, right - left)
        self.tsv.write_text("\n".join(tsv) + "\n", encoding="utf-8")
        with mock.patch.object(reader, "skew_angle", return_value=0.0), \
                mock.patch.object(reader.shallow_skew, "estimate", return_value=angle):
            doc = self.extract()
        self.assertEqual([block.kind for block in doc.blocks], ["text", "table", "text"])
        self.assertEqual(doc.blocks[0].text, "סיכום תשלומים לשנה")
        self.assertEqual(doc.blocks[2].text, "בברכה")
        self.assertEqual([[cell.text for cell in row] for row in doc.blocks[1].cells], [list(row) for row in ROWS])

    def test_widely_spaced_grade_rows_stay_in_a_shallow_tilt_table(self):
        from heocr.pdf import reader

        rows = [("לשון", "פטור", "93", "7"), ("חשבון", "טוב", "8", "108"),
                ("מדעים", "מעולה", "91", "2504"), ("ספרות", "טוב", "104", "21"),
                ("אנגלית", "מצוין", "95", "711")]
        angle = .65
        slope = math.tan(math.radians(angle))
        tsv = [self.tsv.read_text(encoding="utf-8").splitlines()[0]]
        for column, x in enumerate((2070, 1530, 950, 370)):
            for number, row in enumerate(rows, 1):
                top = round(400 + 105 * number + slope * (x + 60 - 1240))
                tsv.append(f"5\t1\t{column + 1}\t1\t{number}\t1\t{x}\t{top}\t120\t{H}\t93.0\t{row[column]}")
        self.tsv.write_text("\n".join(tsv) + "\n", encoding="utf-8")
        with mock.patch.object(reader, "skew_angle", return_value=0.0), \
                mock.patch.object(reader.shallow_skew, "estimate", return_value=angle):
            doc = self.extract()
        self.assertEqual([block.kind for block in doc.blocks], ["table"])
        self.assertEqual([[cell.text for cell in row] for row in doc.blocks[0].cells], [list(row) for row in rows])

    def test_the_table_comes_back_in_rows_after_the_title(self) -> None:
        doc = self.extract()
        self.assertEqual([b.kind for b in doc.blocks], ["text", "table"])
        self.assertEqual(doc.blocks[0].text, "סיכום תשלומים לשנה")
        table = doc.blocks[1]
        self.assertEqual([[c.text for c in row] for row in table.cells], [list(row) for row in ROWS])
        self.assertIn("unruled_table", table.flags)
        self.assertEqual((table.source, table.direction), ("ocr", "rtl"))
        self.assertIn("unruled_tables", doc.pages[0].flags)
        self.assertEqual(doc.text, "סיכום תשלומים לשנה\n" + "\n".join(" | ".join(row) for row in ROWS) + "\n")
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_table_stays_between_lines_from_one_ocr_paragraph(self):
        source = self.tsv.read_text(encoding="utf-8").splitlines()
        for x in (1800, 350):
            with self.subTest(closing_left=x):
                closing = f"5\t1\t1\t1\t2\t1\t{x}\t900\t120\t{H}\t95.0\tתודה"
                self.tsv.write_text("\n".join(source[:4] + [closing] + source[4:]), encoding="utf-8")
                doc = self.extract()
                if x == 1800:
                    self.assertEqual([block.kind for block in doc.blocks], ["text", "table", "text"])
                    self.assertEqual(doc.blocks[0].text, "סיכום תשלומים לשנה")
                    self.assertEqual(doc.blocks[2].text, "תודה")
                else:
                    self.assertEqual([block.kind for block in doc.blocks], ["text", "table"])
                    self.assertEqual(doc.blocks[0].text, "סיכום תשלומים לשנה\nתודה")

    def test_detached_clause_numbers_rejoin_only_unique_lines_in_a_margin_track(self) -> None:
        header = self.tsv.read_text(encoding="utf-8").splitlines()[0]
        items = [
            (1, 1, 554, 230, 8, 6, "19"), (2, 1, 555, 330, 8, 6, "21"),
            (3, 1, 579, 460, 8, 6, "8"),
            (4, 1, 300, 205, 219, 10, "מבוא להוראות התחנה"),
            (4, 2, 300, 228, 219, 10, "הציוד יישאר בתוך הארגז"),
            (5, 1, 300, 328, 220, 10, "הדלת תיסגר בשעות הערב"),
            (6, 1, 300, 458, 233, 10, "הארגז יוצב ליד העמוד"),
        ]
        for ambiguous in (False, True):
            with self.subTest(ambiguous=ambiguous):
                rows = [header]
                extra = [(7, 1, 299, 328, 221, 10, "שורה נוספת חופפת לחלוטין")] if ambiguous else []
                for b, l, x, y, w, h, content in items + extra:
                    dims = "\t".join(str(round(v * SCALE)) for v in (x, y, w, h))
                    rows.append(f"5\t1\t{b}\t1\t{l}\t1\t{dims}\t90.0\t{content}")
                self.tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
                doc = self.extract()
                flagged = [b for b in doc.blocks if "reading_order_ocr_margin_numbers_unverified" in b.flags]
                if ambiguous:
                    self.assertEqual(flagged, [])
                    self.assertEqual([b.text for b in doc.blocks[:3]], ["19", "21", "8"])
                else:
                    self.assertEqual([b.text for b in flagged], [
                        "מבוא להוראות התחנה\n19\nהציוד יישאר בתוך הארגז", "21\nהדלת תיסגר בשעות הערב",
                    ])
                    self.assertEqual(doc.blocks[0].text, "8")
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_full_width_rule_keeps_upper_columns_ahead_of_the_lower_section(self) -> None:
        from PIL import Image, ImageDraw
        from tests.synth.pdf import PdfPage, make_pdf

        rows = [self.tsv.read_text(encoding="utf-8").splitlines()[0]]
        paragraphs = [
            (330, 140, "טור ימני"), (330, 485, "מודעה ימנית"),
            (55, 145, "טור שמאלי"), (55, 485, "מודעה שמאלית"),
        ]
        for b, (x, y, text) in enumerate(paragraphs, 1):
            for l in range(1, 4):
                for n, word in enumerate((text + " מתוך מסמך מודפס לדוגמה").split(), 1):
                    dims = "\t".join(str(round(v * 300 / 72)) for v in (x + 210 - 35 * n, y + 18 * l, 28, 10))
                    rows.append(f"5\t1\t{b}\t1\t{l}\t{n}\t{dims}\t90.0\t{word}")
        self.tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")

        for right_edge, expected in ((560, (0, 2, 1, 3)), (280, (0, 1, 2, 3))):
            with self.subTest(right_edge=right_edge):
                raster = Image.new("L", (595, 842), 255)
                ImageDraw.Draw(raster).line((35, 390, right_edge, 390), fill=0, width=3)
                pdf = make_pdf([PdfPage(rasters=[(0, 0, 595, 842, raster)])])
                doc = heocr.extract(pdf, tesseract=self.FAKE, ocr_model="heb", check_numbers=False)
                self.assertEqual([b.lines[0].text for b in doc.blocks],
                                 [paragraphs[i][2] + " מתוך מסמך מודפס לדוגמה" for i in expected])
                self.assertEqual("reading_order_ocr_bands_unverified" in doc.pages[0].flags, right_edge == 560)
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_switched_off_the_page_keeps_tesseracts_order(self) -> None:
        with mock.patch("heocr.pdf.reader.OCR_TABLE_ROWS", False):
            doc = self.extract()
        self.assertNotIn("table", [b.kind for b in doc.blocks])
        self.assertNotIn("unruled_tables", doc.pages[0].flags)
        # Column by column: every cell of the first column comes before any of the second.
        self.assertLess(doc.text.index(ROWS[-1][0]), doc.text.index(ROWS[0][1]))

    def test_a_reference_read_after_the_body_stays_on_the_scan_header(self) -> None:
        lines = [self.tsv.read_text(encoding="utf-8").splitlines()[0]]
        for n, (text, x, y, width) in enumerate([
            ("מועצה מקומית לדוגמה", 1730, 150, 550), ("אישור מגורים", 1900, 244, 380),
            ("האישור נמסר לבקשת המבקשת", 1400, 420, 880), ("12/08/2026", 176, 157, 180),
            ("עמוד 1 מתוך 1", 175, 3230, 184),
        ], 1):
            lines.append(f"5\t1\t{n}\t1\t1\t1\t{x}\t{y}\t{width}\t{H}\t94.0\t{text}")
        self.tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
        doc = self.extract()
        self.assertEqual(doc.blocks[0].text, "מועצה מקומית לדוגמה 12/08/2026")
        self.assertEqual(doc.blocks[1].text, "אישור מגורים")
        self.assertEqual(doc.blocks[-1].text, "עמוד 1 מתוך 1")

    def test_a_late_paragraph_in_the_same_column_is_put_above_the_following_text(self) -> None:
        self.write_paragraphs([
            (1500, 590, "שורת פתיחה"), (1500, 700, "המשך הטקסט"), (1510, 430, "כותרת מקומית"),
            (300, 390, "טור נוסף"), (300, 460, "המשך הטור"),
        ])
        doc = self.extract()
        self.assertEqual([b.text for b in doc.blocks], ["כותרת מקומית", "שורת פתיחה", "המשך הטקסט", "טור נוסף", "המשך הטור"])
        self.assertIn("reading_order_ocr_adjusted_unverified", doc.pages[0].flags)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_overlapping_paragraph_boxes_keep_engine_order(self) -> None:
        self.write_paragraphs([(1500, 590, "קטע ראשון"), (1510, 580, "קטע חופף")])
        doc = self.extract()
        self.assertEqual([b.text for b in doc.blocks], ["קטע ראשון", "קטע חופף"])
        self.assertNotIn("reading_order_ocr_adjusted_unverified", doc.pages[0].flags)

    def test_repeated_scan_header_keeps_its_fragment_and_ocr_provenance(self) -> None:
        from tests.synth.pdf import PdfPage, make_pdf

        rows = [self.tsv.read_text(encoding="utf-8").splitlines()[0]]
        # Engine emits a body line first, then the left fragment of the header, then its anchor.
        for n, (x, y, width, text) in enumerate([
            (1600, 550, 620, "הוראות שימוש"), (910, 146, 130, "שנתי"),
            (1048, 144, 415, "עלון התחנה"), (1770, 145, 120, "עמוד"),
        ], 1):
            rows.append(f"5\t1\t{n}\t1\t1\t1\t{x}\t{y}\t{width}\t{H}\t90.0\t{text}")
        self.tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
        pdf = make_pdf([PdfPage(images=[(0, 0, 595, 842)], image_gray=0xFF) for _ in range(3)])
        doc = heocr.extract(pdf, tesseract=self.FAKE, ocr_model="heb", check_numbers=False)
        for page in range(3):
            blocks = [b for b in doc.blocks if b.page == page]
            self.assertEqual([(b.text, b.role) for b in blocks], [
                ("עלון התחנה", "header"), ("שנתי", "header"), ("הוראות שימוש", "body"), ("עמוד", "body"),
            ])
            self.assertTrue(all(b.ocr and b.ocr["mean_confidence"] == 90.0 for b in blocks))
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        short = heocr.extract(pdf, tesseract=self.FAKE, ocr_model="heb", check_numbers=False, max_pages=2)
        self.assertTrue(all(b.role == "body" for b in short.blocks))

    def write_paragraphs(self, paragraphs) -> None:
        rows = [self.tsv.read_text(encoding="utf-8").splitlines()[0]]
        for n, (x, y, text) in enumerate(paragraphs, 1):
            rows.append(f"5\t1\t{n}\t1\t1\t1\t{x}\t{y}\t700\t{H}\t90.0\t{text}")
        self.tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")


def piece(text: str, x0: float, x1: float, top: float, block: str = "0") -> OcrLine:
    """One photographed piece of text: its own OCR line, one word per word of the text spread over the width."""
    words = text.split()
    step = (x1 - x0) / len(words)
    ws = [OcrWord(w, [x1 - (i + 1) * step + 4, top, x1 - i * step - 4, top + H], 90.0) for i, w in enumerate(words)]
    return OcrLine(text, [x0, top, x1, top + H], [90.0] * len(ws), (block, "1"), ws)


COLUMNS = [(2000, 2300), (1600, 1850), (1200, 1450)]  # right column first; free strips of 150 pixels between them


def grid(rows, pitch: float = 100, top: float = 300, lean: float = 0.0):
    """Pieces of a table: ``rows`` holds, per row, per column, the lines of its cell (none when the cell is empty). A cell's
    next line stands 50 pixels below the one before; a row starts ``pitch`` pixels below the last line of the row above."""
    out, y = [], top
    for row in rows:
        for c, cell in enumerate(row):
            for k, text in enumerate(cell):
                x0, x1 = COLUMNS[c]
                out.append(piece(text, x0 + lean * (y + 50 * k), x1 + lean * (y + 50 * k), y + 50 * k, str(len(out))))
        y += pitch + 50 * (max(len(cell) for cell in row) - 1)
    return out


def texts(table):
    return [["\n".join(p.text for p in cell) for cell in row] for row in table.rows]


def spread(words_at, top: float, block: str = "names") -> OcrLine:
    """One OCR line read across a table: ``words_at`` holds each word with the pixels it spans."""
    ws = [OcrWord(text, [x0, top, x1, top + H], 90.0) for text, x0, x1 in words_at]
    return OcrLine(" ".join(w.text for w in ws), [min(w.bbox[0] for w in ws), top, max(w.bbox[2] for w in ws), top + H],
                   [90.0] * len(ws), (block, "1"), ws)


class HeaderLinesTest(unittest.TestCase):
    BODY = [[[f"שורה {r}"], [f"{r}.03.2021"], [f"{r},250"]] for r in range(1, 7)]

    def tables(self, extra):
        lines = grid(self.BODY) + extra
        return ocrrows.with_header_lines(table_rows(lines, SCALE, rtl=True, cell_lines=True), lines, rtl=True)

    def test_a_line_of_names_read_across_the_columns_is_the_tables_first_row(self) -> None:
        # Names set close, wider than the figures under them: one piece across the columns, too long for a row of cells.
        names = spread([("שם", 1960, 2060), ("תאריך", 1700, 1920), ("סכום", 1360, 1620)], 250)
        title = spread([("דוח", 1900, 2000), ("שנתי", 1700, 1860), ("ההוצאות", 1400, 1650)], 150, "title")  # over two columns
        table, = self.tables([names, title])
        self.assertEqual(table.header_rows, 1)
        self.assertEqual(texts(table)[0], ["שם", "תאריך", "סכום"])
        self.assertEqual(len(table.rows), 7)
        self.assertNotIn(title, table.lines)

    def test_a_name_wrapped_onto_a_second_line_stays_in_its_cell(self) -> None:
        names = spread([("שם", 1960, 2060), ("תאריך", 1700, 1920), ("סכום", 1450, 1560), ("כולל", 1340, 1430)], 200)
        wrapped = spread([("מע\"מ", 1300, 1400)], 250, "wrapped")
        table, = self.tables([names, wrapped])
        self.assertEqual(table.header_rows, 1)
        self.assertEqual(texts(table)[0], ["שם", "תאריך", "סכום כולל\nמע\"מ"])

    def test_a_row_of_figures_read_as_one_line_above_the_table_joins_it_as_a_body_row(self) -> None:
        row = spread([("שורה", 2100, 2200), ("0", 2060, 2090), ("0.03.2021", 1700, 1850), ("0,250", 1360, 1450)], 250)
        table, = self.tables([row])
        self.assertEqual(table.header_rows, 0)
        self.assertEqual(texts(table)[0], ["שורה 0", "0.03.2021", "0,250"])
        self.assertEqual(len(table.rows), 7)

    def test_a_line_over_two_columns_figures_is_no_row_of_names(self) -> None:
        prose = spread([("הערה", 1900, 2060), ("כללית", 1400, 1820)], 250)  # its second word lies over two columns
        table, = self.tables([prose])
        self.assertEqual(table.header_rows, 0)
        self.assertEqual(len(table.rows), 6)

    def test_a_sentence_whose_last_word_stands_over_the_next_column_stays_a_paragraph(self) -> None:
        # Every word is over one column at most, but the gap where the sentence passes into the next column is a word gap.
        prose = spread([("כל", 2250, 2300), ("הפרטים", 2110, 2240), ("יעודכנו", 1960, 2100), ("בהמשך.", 1780, 1950)], 250)
        table, = self.tables([prose])
        self.assertEqual(table.header_rows, 0)
        self.assertEqual(len(table.rows), 6)
        self.assertNotIn(prose, table.lines)
        with mock.patch.object(ocrrows, "HEADER_SPLIT_GAPS", 0.0):  # without the gap rule it would be the first row
            table, = self.tables([prose])
        self.assertEqual(texts(table)[0], ["כל הפרטים יעודכנו", "בהמשך.", ""])


class CellLinesTest(unittest.TestCase):
    ROWS = [
        [["מספר"], ["תאריך"], ["סכום"]],
        [["17"], ["02.05.2021", "ועוד"], ["4,310"]],
        [["23"], ["11.08.2021"], ["980", "ש״ח"]],
        [["31"], ["29.12.2021"], ["12,045"]],
        [["42"], ["06.03.2022"], ["57"]],
    ]

    def test_the_next_line_of_a_cell_is_part_of_the_cell(self) -> None:
        tables = table_rows(grid(self.ROWS), SCALE, rtl=True, cell_lines=True)
        self.assertEqual(len(tables), 1)
        self.assertEqual(texts(tables[0]), [
            ["מספר", "תאריך", "סכום"], ["17", "02.05.2021\nועוד", "4,310"], ["23", "11.08.2021", "980\nש״ח"],
            ["31", "29.12.2021", "12,045"], ["42", "06.03.2022", "57"],
        ])

    def test_without_the_option_every_line_is_a_row(self) -> None:
        # the earlier behaviour, for scans: a line with one piece ends the run of rows
        tables = table_rows(grid(self.ROWS), SCALE, rtl=True)
        self.assertTrue(all(len(row) == 3 for table in tables for row in table.rows))
        self.assertLess(sum(len(t.rows) for t in tables), len(self.ROWS))

    def test_a_table_of_one_line_rows_is_not_joined(self) -> None:
        rows = [[[str(10 * r)], ["05.0%d.2021" % (r % 9 + 1)], ["1,%d00" % r] if r % 2 else []] for r in range(8)]
        tables = table_rows(grid(rows, pitch=70), SCALE, rtl=True, cell_lines=True)
        self.assertEqual(sum(len(t.rows) for t in tables), 8)

    def test_a_label_with_its_amounts_is_a_row_beside_an_empty_column_of_notes(self) -> None:
        # Four rows stand closer together than the others, as in the groups of a balance sheet.
        names = "אבגדהוזחט"
        heights = [300, 380, 430, 480, 530, 610, 690, 770, 850]
        pieces = []
        for r, (name, y) in enumerate(zip(names, heights)):
            row = [f"סעיף {name}", "" if 2 <= r <= 4 else str(r + 3), f"{r + 1}1,400", f"{r + 1}0,750"]
            for c, (text, (x0, x1)) in enumerate(zip(row, [(1700, 2000), (1400, 1450), (900, 1100), (400, 600)])):
                if text:
                    pieces.append(piece(text, x0, x1, y, f"{r}{c}"))
        tables = table_rows(pieces, SCALE, rtl=True, cell_lines=True)
        self.assertEqual([row[0] for table in tables for row in texts(table)], [f"סעיף {name}" for name in names])

    def test_a_heading_far_below_a_row_is_a_row_not_a_line(self) -> None:
        rows = self.ROWS[:3] + [[["סיכום"], [], []]] + self.ROWS[3:]
        tables = table_rows(grid(rows), SCALE, rtl=True, cell_lines=True)
        self.assertNotIn("סיכום", [cell for table in tables for row in texts(table) for cell in row if "\n" in cell])

    def test_a_piece_read_across_two_columns_is_cut_where_the_other_rows_leave_a_gutter(self) -> None:
        rows = [[[f"שורה {r}"], [f"{r}.0{r}.2021"], [f"{r},250"]] for r in range(1, 13)]
        pieces = grid(rows)
        crossing = pieces[3 * 6 + 1]  # the date of the seventh row, read with its amount as one line: the amount runs into the gutter
        top = crossing.bbox[1]
        words = [OcrWord("7.07.2021", [1600, top, 1850, top + H], 90.0), OcrWord("7,250", [1250, top, 1590, top + H], 90.0)]
        pieces[3 * 6 + 1] = OcrLine("7.07.2021 7,250", [1250, top, 1850, top + H], [90.0, 90.0], crossing.paragraph, words)
        del pieces[3 * 6 + 2]
        tables = table_rows(pieces, SCALE, rtl=True, cell_lines=True)
        self.assertEqual(len(tables), 1)
        self.assertEqual(len(tables[0].rows), 12)
        self.assertEqual(texts(tables[0])[6], ["שורה 7", "7.07.2021", "7,250"])

    def test_columns_that_lean_are_found(self) -> None:
        tables = table_rows(grid(self.ROWS, lean=0.12), SCALE, rtl=True, cell_lines=True)
        self.assertEqual(len(tables), 1)
        self.assertEqual(texts(tables[0])[1], ["17", "02.05.2021\nועוד", "4,310"])

    def test_two_tables_side_by_side_are_two_tables(self) -> None:
        left = [[[f"{r}", ], [f"{r * 7},5"]] for r in range(1, 11)]
        right = [[[f"א{r}"], [f"ב{r}"], [f"{r}00"]] for r in range(1, 7)]
        pieces = []
        for r, row in enumerate(left):
            for c, cell in enumerate(row):
                x0, x1 = [(200, 350), (450, 700)][c]
                pieces.append(piece(cell[0], x0, x1, 300 + 70 * r, f"L{r}{c}"))
        for r, row in enumerate(right):
            for c, cell in enumerate(row):
                x0, x1 = [(1700, 1800), (1500, 1650), (1300, 1450)][c]
                pieces.append(piece(cell[0], x0, x1, 335 + 100 * r, f"R{r}{c}"))
        tables = table_rows(pieces, SCALE, rtl=True, cell_lines=True)
        self.assertEqual(sorted(len(t.rows) for t in tables), [6, 10])

    def test_one_wide_table_with_a_wide_gap_is_one_table(self) -> None:
        pieces = []
        for r in range(8):
            for c, (x0, x1) in enumerate([(2000, 2150), (1700, 1850), (700, 850), (400, 550)]):
                pieces.append(piece(f"{r}{c}7", x0, x1, 300 + 100 * r, f"{r}{c}"))
        tables = table_rows(pieces, SCALE, rtl=True, cell_lines=True)
        self.assertEqual([len(t.rows) for t in tables], [8])

    def test_a_table_in_the_middle_of_other_lines_is_not_cut_at_a_wide_gap(self) -> None:
        # Its left columns have lines of their own above them, its right ones above and below: the rows still stand at the same heights.
        pieces = [piece("כותרת", 400, 700, 100, "t"), piece("עוד", 450, 700, 190, "u")]
        pieces += [piece(f"מילה{k}", 1800, 2150, y, f"r{k}") for k, y in enumerate((100, 190, 280, 370, 460, 1500, 1600, 1700, 1850, 1950))]
        for r in range(6):
            for c, (x0, x1) in enumerate([(2000, 2150), (1700, 1850), (700, 850), (400, 550)]):
                pieces.append(piece(f"{r}{c}7", x0, x1, 600 + 120 * r, f"{r}{c}"))
        self.assertIsNone(ocrrows._sides([p for line in pieces for p in ocrrows._pieces(line, 100)], 50))

    GOODS = [["שולחן עגול לשישה, עץ אורן", "3", "380", "1,140"], ["כיסא", "16", "95", "1,520"], ["מדף", "2", "610", "1,220"], ["ארון", "1", "350", "350"]]
    PLACES = [(1500, 2100), (1200, 1290), (800, 950), (400, 600)]

    def goods(self, top=300, pitch=90):
        return [piece(text, x1 - 24 * len(text) if c == 0 else x0, x1, top + pitch * r, f"g{r}{c}")
                for r, row in enumerate(self.GOODS) for c, (text, (x0, x1)) in enumerate(zip(row, self.PLACES))]

    def test_one_longer_label_stands_in_a_table(self) -> None:
        (table,) = table_rows(self.goods(), SCALE, rtl=True, cell_lines=True)
        self.assertEqual(texts(table), self.GOODS)
        self.assertEqual([len(t.rows) for t in table_rows(self.goods(), SCALE, rtl=True)], [3])  # as before for scans read the ordinary way

    def test_the_sums_below_a_table_do_not_undo_it(self) -> None:
        sums = [piece(text, x0, x1, 700 + 90 * r, f"s{r}{c}") for r in range(2)
                for c, (text, x0, x1) in enumerate((("סכום", 1900, 2100), ("4,230", 1550, 1750)))]
        tables = table_rows(self.goods() + sums, SCALE, rtl=True, cell_lines=True)
        self.assertEqual(texts(tables[0]), self.GOODS)

    def test_adjacent_form_fields_do_not_extend_the_table_grid(self) -> None:
        fields = [piece(text, left, right, y)
                  for y, name, value in ((100, "חשבון", "17329"), (190, "סניף", "027"),
                                         (660, "יתרה", "4,230"), (750, "העברה", "21/09/2026"))
                  for text, left, right in ((name + ":", 2000, 2300), (value, 1870, 1940))]
        heading = piece("רכישות", 2000, 2300, 245)
        rows = [("תיאור", "כמות", "סכום"), ("שולחן", "3", "1,140"),
                ("כיסא", "16", "1,520"), ("מדף", "2", "1,220"), ("ארון", "1", "350")]
        (table,) = table_rows([*fields, heading, *grid([[[x] for x in row] for row in rows], pitch=80)],
                              SCALE, rtl=True, cell_lines=True)
        self.assertEqual(texts(table), [list(row) for row in rows])

    def test_labels_with_colons_can_still_name_aligned_table_rows(self) -> None:
        lines = self.goods()
        lines[:0] = [piece(text, left, right, 210)
                     for text, (left, right) in zip(("סך מלאי:", "5", "40", "200"), self.PLACES)]
        (table,) = table_rows(lines, SCALE, rtl=True, cell_lines=True)
        self.assertEqual(texts(table), [["סך מלאי:", "5", "40", "200"], *self.GOODS])

    def test_a_label_that_goes_on_below_does_not_end_the_table(self) -> None:
        lines = self.goods(pitch=90)
        lines = [line for line in lines if line.bbox[1] < 450] + [piece("מעץ מלא", 1850, 2100, 480, "w")] + [
            piece(line.text, line.bbox[0], line.bbox[2], line.bbox[1] + 90, f"m{n}") for n, line in enumerate(lines) if line.bbox[1] >= 450]
        tables = table_rows(lines, SCALE, rtl=True, cell_lines=True)
        self.assertEqual(len(tables), 1)
        self.assertEqual([row[1:] for row in texts(tables[0]) if any(row[1:])], [row[1:] for row in self.GOODS])

    def test_a_mark_several_lines_tall_beside_a_table_changes_nothing(self) -> None:
        lines = self.goods()
        mark = piece("ט", 100, 180, 330, "x")
        for item in (mark, *mark.words):
            item.bbox = [100, 330, 180, 560]
        (table,) = table_rows([*lines, mark], SCALE, rtl=True, cell_lines=True)
        self.assertEqual(texts(table), self.GOODS)


if __name__ == "__main__":
    unittest.main()
