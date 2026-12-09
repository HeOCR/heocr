"""Horizontal rules give rows to words already read; no second OCR is needed."""

from inspect import signature
from types import SimpleNamespace
import unittest

from PIL import Image, ImageDraw

from heocr import extract
from heocr.cli import _parser
from heocr.contract import Document
from heocr.pdf.ocrhorizontal import horizontal_tables
from heocr.pdf.reader import _ocr_row_tables
from tests.test_ocr_rows import SCALE, line


class HorizontalRulesTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("L", (2200, 1200), 255)
        self.draw = ImageDraw.Draw(self.image)
        self.rules = [180, 300, 420, 570, 690, 810, 930]
        for y in self.rules:
            self.draw.line((120, y, 2060, y), fill=0, width=2)
        self.header = ("שם פריט", "יחידות", "מדור")
        self.data = [("פיתוח", "105", "חדר"), ("תיקון", "41", "משרד"), ("קליטה", "", "מחסן"),
                     ("אריזה", "63", "חדר"), ("בדיקה", "64", "חצר"), ("הדפסה", "19", "חדר")]
        self.xs = [(1700, 1950), (1030, 1150), (420, 600)]

    def readings(self):
        # The centred middle heading extends across the body gutter.
        heading_xs = [self.xs[0], (795, 1160), self.xs[2]]
        source = [line([(self.header[c], *heading_xs[c])], 120, str(c)) for c in range(3)]
        for c in range(3):
            source.extend(line([(row[c], *self.xs[c])], y + 15, str(c))
                          for row, y in zip(self.data, self.rules) if row[c])
        source.append(line([("לפי רשימה", 1560, 1940)], 490, "0"))
        return source

    def test_rows_include_underline_heading_missing_cell_and_continuation(self):
        reading = self.readings()
        tail = line([("טקסט אחרי הטבלה", 1540, 2000)], 970, "0")
        (table,) = horizontal_tables(self.image, reading + [tail], SCALE, rtl=True)
        cells = [[" ".join(piece.text for piece in cell) for cell in row] for row in table.rows]
        expected = [list(row) for row in [self.header, *self.data]]
        expected[3][0] += " לפי רשימה"
        self.assertEqual(cells, expected)
        self.assertEqual({id(item) for item in table.lines}, {id(item) for item in reading})
        self.assertTrue(table.horizontal_rules)

    def test_vertical_dividers_leave_the_grid_reader_in_charge(self):
        self.draw.line((960, self.rules[0], 960, self.rules[-1]), fill=0, width=2)
        self.assertEqual(horizontal_tables(self.image, self.readings(), SCALE, rtl=True), [])

    def test_painted_out_form_marks_leave_the_existing_reading(self):
        boxes = [(765, 251, 795, 278)]
        self.assertEqual(horizontal_tables(self.image, self.readings(), SCALE, rtl=True, boxes=boxes), [])

    def test_underlined_prose_has_no_columns(self):
        reading = [line([("טקסט של שורה ארוכה", 385, 1910)], y + 22, "0")
                   for y in self.rules[:-1]]
        self.assertEqual(horizontal_tables(self.image, reading, SCALE, rtl=True), [])


class WrappedRulesTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("L", (2200, 1200), 255)
        draw = ImageDraw.Draw(self.image)
        for y in (280, 945):
            draw.line((120, y, 2060, y), fill=0, width=2)
        self.columns = [(1700, 1930), (1300, 1450), (820, 970), (360, 490)]
        self.headers = ["יישוב", "תיאור", "סכום", "שנה"]
        self.values = ["חיפה", "קו שדרוג", "-24.5", "2030"]
        self.reading = [self.row(self.headers, 215), self.row(self.values, 315)]
        self.reading.extend(line([(f"שלב {i}", *self.columns[1])], y, "body")
                            for i, y in enumerate((405, 495, 585, 675), 1))
        self.reading.extend(line([("טקסט מחוץ לטבלה", 880, 1890)], y, "outside")
                            for y in (110, 1010))

    def row(self, texts, y):
        return line([(text, *bounds) for text, bounds in zip(texts, self.columns, strict=True)], y, "row")

    def test_opt_in_in_api_and_cli(self):
        self.assertIsNone(signature(extract).parameters["ocr_wrapped_rule_tables"].default)
        self.assertIsNone(_parser().parse_args(["invented.png"]).ocr_wrapped_rule_tables)
        self.assertTrue(_parser().parse_args(["invented.png", "--ocr-wrapped-rule-tables"]).ocr_wrapped_rule_tables)
        self.assertIs(_parser().parse_args(["invented.png", "--no-ocr-wrapped-rule-tables"]).ocr_wrapped_rule_tables, False)

    def test_keeps_wrapped_words_in_their_cells_in_rtl_order(self):
        self.assertEqual(horizontal_tables(self.image, self.reading, SCALE, rtl=True), [])
        (table,) = horizontal_tables(self.image, self.reading, SCALE, rtl=True, wrapped_rows=True)
        self.assertEqual(table.header_rows, 1)
        self.assertTrue(table.wrapped_body)
        self.assertEqual(table.lines, self.reading[:-2])
        cells = [[[piece.text for piece in cell] for cell in row] for row in table.rows]
        self.assertEqual(cells, [
            [[text] for text in self.headers],
            [["חיפה"], ["קו שדרוג", "שלב 1", "שלב 2", "שלב 3", "שלב 4"], ["-24.5"], ["2030"]],
        ])
        doc = Document("", 0, "pdf", "invented OCR table")
        engine = SimpleNamespace(lang="heb", psm=3, version="scripted")
        blocks, _ = _ocr_row_tables(doc, 0, engine, [table], SCALE)
        self.assertIn("ocr_wrapped_rule_body", blocks[0].flags)
        self.assertEqual(blocks[0].cells[1][1].text, "קו שדרוג\nשלב 1\nשלב 2\nשלב 3\nשלב 4")

    def test_second_complete_band_is_not_claimed_as_a_wrapped_row(self):
        self.reading.append(self.row(["יפו", "בדיקה", "67.5", "2031"], 765))
        self.assertEqual(horizontal_tables(self.image, self.reading, SCALE, rtl=True, wrapped_rows=True), [])

    def test_line_with_text_outside_the_rules_stays_in_running_text(self):
        self.reading.append(line([("שלב נוסף", *self.columns[1]), ("שוליים", 2095, 2180)], 765, "body"))
        self.assertEqual(horizontal_tables(self.image, self.reading, SCALE, rtl=True, wrapped_rows=True), [])
