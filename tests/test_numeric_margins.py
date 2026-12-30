"""Invented scan rows, already read in the order of the table."""
import unittest

from heocr.contract import Block, Cell
from heocr.pdf.numeric_margins import separate


def sheet(head="River survey bulletin for summer", tail="(1) Counts include the ferry landing."):
    rows = [[head], ["Table 8. Passenger counts"], ["אלפי ש״ח"], ["Day", "East", "West"],
            ["Mon", "25", "42"], ["Tue", "10", "15"], ["Total", "35", "57"], [tail]]
    return Block("table", cells=[[Cell(s, bbox=[j * 50, i * 10, (j + 1) * 50, (i + 1) * 10])
                                  for j, s in enumerate(row + [""] * (3 - len(row)))] for i, row in enumerate(rows)],
                 direction="ltr", source="ocr", flags=["ocr_numeric_grid"])


class Margins(unittest.TestCase):
    def test_text_and_checks_follow_their_cells(self):
        b = sheet()
        original = [c.text for row in b.cells for c in row if c.text]
        b.cells[-1][0].flags = ["number_readers_differ"]
        b.checks = {"number_readings": [{"row": 7, "column": 0, "first": "a"},
                                        {"row": 6, "column": 1, "first": "b"}]}
        head, grid, tail = separate(b)
        self.assertEqual([head.text, *(c.text for row in grid.cells for c in row if c.text), tail.text], original)
        self.assertEqual(grid.bbox, [0, 10, 150, 70])
        self.assertEqual(grid.cells[1][0].text, "אלפי ש״ח")
        self.assertEqual(grid.cells[-1][0].text, "Total")
        self.assertIn("number_readers_differ", tail.lines[0].flags)
        self.assertEqual(tail.checks["number_readings"], [{"first": "a"}])
        self.assertEqual(grid.checks["number_readings"][0]["row"], 5)

    def test_keep_units_and_totals(self):
        for s in ["Source: Total from both banks", "(1) Thousands of passengers by district",
                  "הערה: כל הסכומים באלפי שקלים", "No explicit marker for this text"]:
            b = sheet("Units in thousands of passengers", s)
            self.assertEqual(separate(b), [b])

    def test_keep_spans_and_individual_figures(self):
        b = sheet()
        b.cells[0][0].rowspan = 2
        self.assertEqual(separate(b), [b])
        b = sheet()
        b.cells[0][1].text = "32"
        b.cells[-1][1].text = "9"
        self.assertEqual(separate(b), [b])

    def test_wrapped_hebrew_source_and_separate_title(self):
        b = sheet("דוח שבועי של ועדת הנהר המקומית", "מקור: דיווחי צוות הסירות המקומי")
        b.cells[1][0].text = "לוח 4 נוסעים"
        b.cells.append([Cell("המדידה נמשכה עד שעת הסגירה", bbox=[0, 80, 150, 90])])
        head, grid, tail = separate(b)
        self.assertEqual(len(tail.lines), 2)
        self.assertEqual(grid.cells[0][0].text, "לוח 4 נוסעים")
        self.assertIn("דוח", head.text)

    def test_both_title_languages_stay_together(self):
        b = sheet("לוח -9. פעילויות תרבות במחוז הדרום")
        b.checks = {"number_readings": [{"first": "22", "second": "23"}]}
        grid, note = separate(b)
        self.assertTrue(grid.cells[0][0].text.startswith("לוח"))
        self.assertEqual(grid.checks["number_readings"][0]["second"], "23")

    def test_detached_title_word(self):
        b = sheet("Results for the spring ferry season")
        b.cells[0][2].text = "לוח"
        grid, note = separate(b)
        self.assertEqual(grid.cells[0][2].text, "לוח")

    def test_hebrew_fragments_run_from_the_right_on_a_left_to_right_sheet(self):
        b = sheet(tail="בשעות הבוקר")
        b.cells[-1][1].text = "המעבורת יוצאת מהנמל הצפוני"
        b.cells[-1][2].text = "הערה:"
        tail = separate(b)[-1]
        self.assertEqual(tail.text, "הערה:\nהמעבורת יוצאת מהנמל הצפוני\nבשעות הבוקר")
