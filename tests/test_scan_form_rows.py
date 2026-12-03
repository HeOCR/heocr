"""Form values and column names read after the row they belong to."""
import unittest

from heocr.pdf.ocrfieldrows import detached
from heocr.pdf.ocrrows import table_rows
from tests.test_ocr_rows import SCALE, line


class ScanFormRowsTest(unittest.TestCase):
    def test_detached_phone_and_date_match_their_own_labels(self):
        reading = [
            line([("טלפון לחזרה:", 1850, 2000)], 300, "1"),
            line([("תאריך הרישום", 1850, 2000)], 380, "1"),
            line([("אפשר לשמור עותק", 1700, 2000)], 490, "2"),
            line([("000-123-4567", 300, 490)], 303, "3"),
            line([("12/10/2025", 300, 490)], 377, "3"),
        ]
        self.assertEqual(detached(reading), {0: 3, 1: 4})

    def test_three_pairs_confirm_a_common_vertical_offset(self):
        labels = [line([(text, 1850, 2000)], 300 + i * 120, "1") for i, text in
                  enumerate(("טלפון לחזרה:", "תאריך הרישום:", "תאריך מסירה:"))]
        values = [line([(text, 300, 490)], 278 + i * 120, "2") for i, text in
                  enumerate(("000-123-4567", "12/10/2025", "15/11/2025"))]
        self.assertEqual(detached(labels + values), {0: 3, 1: 4, 2: 5})
        self.assertEqual(detached(labels[:2] + values[:2]), {})

    def test_ambiguous_and_invalid_values_stay_where_they_were(self):
        reading = [
            line([("טלפון:", 1820, 2000)], 300, "1"),
            line([("תאריך הרישום:", 1820, 2000)], 380, "1"),
            line([("000-123-4567", 400, 590)], 301, "2"),
            line([("000-654-3210", 400, 590)], 304, "3"),
            line([("32/10/2025", 400, 590)], 380, "3"),
        ]
        self.assertEqual(detached(reading), {})

    def test_a_broken_first_data_row_does_not_strand_a_period_heading(self):
        columns = ((1840, 1940), (1300, 1440), (650, 790))
        header = ("סעיף", "2025", "רבעון 1")
        rows = [("ציוד", "190", "355"), ("קסדה", "45", "96"), ("כלים", "120", "274")]
        source = [line([(text, x0, x1)], 180, str(c)) for c, (text, (x0, x1)) in
                  enumerate(zip(header, columns, strict=True))]
        source.append(line([("תאורה", *columns[0])], 300, "0"))
        source.extend(line([(row[c], x0, x1)], 420 + 120 * r, str(c))
                      for c, (x0, x1) in enumerate(columns) for r, row in enumerate(rows))
        (table,) = table_rows(source, SCALE, rtl=True)
        self.assertEqual([[cell[0].text for cell in row] for row in table.rows], [list(row) for row in [header, *rows]])
        self.assertNotIn(source[3], table.lines)

    def test_year_and_quarter_above_amounts_are_column_names(self):
        columns = ((1840, 1940), (1300, 1440), (650, 790))
        rows = [("ציוד", "190", "355"), ("קסדה", "45", "96"), ("כלים", "120", "274")]

        def read(first, second_offset=0):
            source = [
                line([(item, x0, x1)],
                     180 + r * 120, str(c))
                for c, (x0, x1) in enumerate(columns) for r, item in
                enumerate(row[c] for row in [first, *rows])
            ]
            # Shift the heading's middle column only when testing misalignment.
            middle = source[len(rows) + 1]
            middle.bbox = [middle.bbox[0] + second_offset, middle.bbox[1],
                           middle.bbox[2] + second_offset, middle.bbox[3]]
            middle.words[0].bbox = middle.bbox[:]
            return [[" ".join(p.text for p in cell) for cell in row]
                    for table in table_rows(source, SCALE, rtl=True) for row in table.rows]

        header = ("סעיף", "2025", "רבעון 1")
        self.assertEqual(read(header), [list(row) for row in [header, *rows]])
        self.assertEqual(read(("טלפון", "2025", "רבעון 1")), [list(row) for row in rows])
        self.assertEqual(read(("סעיף:", "2025", "רבעון 1")), [list(row) for row in rows])
        self.assertEqual(read(header, 160), [list(row) for row in rows])
