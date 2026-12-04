"""Horizontal rules give rows to words already read; no second OCR is needed."""

import unittest

from PIL import Image, ImageDraw

from heocr.pdf.ocrhorizontal import horizontal_tables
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
