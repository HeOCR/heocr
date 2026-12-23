"""Statistics tables that draw column lines in the header only and row lines beside the labels only: the body closes as one
merged cell, and its numbers belong to the grid's cells (invented text and numbers)."""

import unittest

import heocr
from heocr.pdf.lines import Atom
from heocr.pdf.tables import _overprinted
from tests.synth.pdf import PdfPage, TextLine, make_pdf

XS = [100.0, 200.0, 300.0, 400.0, 500.0]  # the labels stand in the last column, on the right
TOP, STEP = 700.0, 24.0
HEAD = ["2023", "2022", "2021", "ענף מומצא"]
BODY = [["1,204", "1,150", "998", "אריגה"], ["87", "-", "91", "קדרות"], ["12.5", "11.0", "9.8", "נגרות"], ["3", "4", "15", "צורפות"]]


def table(body=BODY, extra=()):
    bottom = TOP - STEP * (len(body) + 1)
    rules = [(XS[0], y, XS[-1], y) for y in (TOP, TOP - STEP, bottom)] + [(x, TOP, x, bottom) for x in (XS[0], XS[-2], XS[-1])]
    rules += [(x, TOP, x, TOP - STEP) for x in XS[1:-2]]  # columns: in the header only
    rules += [(XS[-2], TOP - STEP * r, XS[-1], TOP - STEP * r) for r in range(2, len(body) + 1)]  # rows: beside the labels only
    lines = []
    for r, row in enumerate([HEAD, *body]):
        for c, text in enumerate(row):
            if text:
                hebrew = c == len(row) - 1
                lines.append(TextLine(text, XS[c + 1] - 8 if hebrew else XS[c] + 30, TOP - STEP * r - 16, size=10, rtl=hebrew))
    return make_pdf([PdfPage(lines=lines + list(extra), rules=rules)])


class NumberBody(unittest.TestCase):
    def read(self, pdf):
        doc = heocr.extract(pdf, ocr=False)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        (block,) = [b for b in doc.blocks if b.kind == "table"]
        return block

    def assert_split(self, body):
        block = self.read(table(body))
        self.assertEqual([[c.text for c in row] for row in block.cells], [list(reversed(row)) for row in [HEAD, *body]])
        self.assertTrue(all((c.colspan or 1) == (c.rowspan or 1) == 1 for row in block.cells for c in row))
        self.assertIn("table_number_body_split", block.flags)
        return block

    def assert_kept(self, pdf):
        block = self.read(pdf)
        self.assertNotIn("table_number_body_split", block.flags)
        return block

    def test_each_number_goes_to_its_row_and_column(self):
        block = self.assert_split(BODY)
        for actual, wanted in zip(block.cells[1][1].bbox, [XS[2], 842 - TOP + STEP, XS[3], 842 - TOP + 2 * STEP]):
            self.assertAlmostEqual(actual, wanted, delta=1)

    def test_a_row_without_numbers_stays_empty(self):
        self.assert_split([BODY[0], ["", "", "", "מלאכות אחרות"], *BODY[1:]])

    def test_words_in_the_merged_cell_keep_it_merged(self):
        note = TextLine("הנתונים יפורסמו בהמשך", 380, TOP - STEP * 3 - 16, size=10)
        block = self.assert_kept(table([BODY[0], ["", "", "", "קדרות"], ["", "", "", "נגרות"], BODY[3]], [note]))
        self.assertIn("הנתונים יפורסמו בהמשך", " ".join(c.text for row in block.cells for c in row))

    def test_a_number_across_a_column_line_keeps_it_merged(self):
        wide = TextLine("123,456,789", XS[1] - 20, TOP - STEP * 2 - 16, size=10, rtl=False)
        self.assert_kept(table([BODY[0], ["", "", "", "קדרות"], *BODY[2:]], [wide]))

    def test_one_row_or_one_column_of_numbers_keeps_it_merged(self):
        blank = ["", "", "", "קדרות"]
        self.assert_kept(table([BODY[0], blank, blank]))
        self.assert_kept(table([[row[0], "", "", row[3]] for row in BODY]))


def open_rows(body, *, drop=(), head=HEAD, extra=()):
    """The same table with whole column lines and no line between the body's rows. ``drop``: columns with no line in the body."""
    bottom = TOP - STEP * (len(body) + 1)
    rules = [(XS[0], y, XS[-1], y) for y in (TOP, TOP - STEP, bottom)]
    rules += [(x, TOP, x, TOP - STEP if c in drop else bottom) for c, x in enumerate(XS)]
    lines = []
    for r, row in enumerate([head, *body]):
        for c, text in enumerate(row):
            if text:
                hebrew = c == len(row) - 1 or not any(ch.isdigit() for ch in text) and text != "-"
                lines.append(TextLine(text, XS[c + 1] - 8 if hebrew else XS[c] + 30, TOP - STEP * r - 16, size=10, rtl=hebrew))
    return make_pdf([PdfPage(lines=lines + list(extra), rules=rules)])


SIX = [*BODY, ["8", "9", "10", "דפוס"], ["21", "22", "23", "רקמה"]]


class OpenRows(unittest.TestCase):
    """A body with column lines and no row lines: one row per text line."""

    read = NumberBody.read

    @staticmethod
    def rows(block):
        return [[c.text for c in row] for row in block.cells]

    def test_each_line_is_a_row(self):
        block = self.read(open_rows(SIX))
        self.assertEqual(self.rows(block), [list(reversed(row)) for row in [HEAD, *SIX]])
        self.assertIn("table_rows_unruled", block.flags)
        self.assertIsNotNone(block.cells[0][0].bbox)
        self.assertIsNone(block.cells[1][0].bbox)  # the page draws no line there

    def test_rows_go_on_after_a_line_with_a_label_only(self):
        body = [*SIX[:3], ["", "", "", "מלאכות אחרות"], *SIX[3:]]
        self.assertEqual(self.rows(self.read(open_rows(body))), [list(reversed(row)) for row in [HEAD, *body]])

    def test_columns_drawn_in_the_header_only(self):
        self.assertEqual(self.rows(self.read(open_rows(SIX, drop=(1, 2)))), [list(reversed(row)) for row in [HEAD, *SIX]])

    def test_a_number_over_a_header_column_line_is_one_cell_over_both_columns(self):
        wide = TextLine("123,456,789", XS[1] - 20, TOP - STEP * 4 - 16, size=10, rtl=False)
        body = [*SIX[:3], ["", "", "15", "צורפות"], *SIX[4:]]
        block = self.read(open_rows(body, drop=(1,), extra=[wide]))
        self.assertEqual([(c.text, c.colspan) for c in block.cells[4]], [("צורפות", 1), ("15", 1), ("123,456,789", 2)])
        self.assertEqual(self.rows(block)[5:], [list(reversed(row)) for row in SIX[4:]])

    def test_a_year_alone_over_a_header_column_line_is_a_heading(self):
        year = TextLine("2019", XS[1] - 10, TOP - STEP * 4 - 16, size=10, rtl=False)
        block = self.read(open_rows([*SIX[:3], ["", "", "", ""], *SIX[3:]], drop=(1, 2), extra=[year]))
        self.assertEqual([(c.text, c.colspan) for c in block.cells[4]], [("", 1), ("2019", 3)])
        self.assertEqual(self.rows(block)[5:], [list(reversed(row)) for row in SIX[3:]])

    def test_a_heading_over_a_header_column_line_is_one_cell_of_its_own_row(self):
        heading = TextLine("באלפי שקלים מומצאים", XS[2] + 30, TOP - STEP * 4 - 16, size=10)
        body = [*SIX[:3], ["", "", "", ""], *SIX[3:]]
        block = self.read(open_rows(body, drop=(1, 2), extra=[heading]))
        self.assertEqual([(c.text, c.colspan) for c in block.cells[4]], [("", 1), ("באלפי שקלים מומצאים", 3)])
        self.assertEqual(self.rows(block)[5:], [list(reversed(row)) for row in SIX[3:]])

    def test_wrapped_text_in_one_ruled_row_stays_one_row(self):
        text = ["מילים", "ארוכות", "שנשברו", "לכמה", "שורות", "בתא"]
        block = self.read(open_rows([["", w, w, w] for w in text]))
        self.assertNotIn("table_rows_unruled", block.flags)

    def test_a_label_wrapped_to_a_second_line_stays_in_its_row(self):
        rest = TextLine("ותפירה", XS[-1] - 8, TOP - STEP * 3 - 16 - 11, size=10)
        for drop in ((), (1, 2)):
            block = self.read(open_rows(SIX, drop=drop, extra=[rest]))
            wanted = [list(reversed(row)) for row in [HEAD, *SIX]]
            wanted[3][0] += "\nותפירה"
            self.assertEqual(self.rows(block), wanted)

    def test_a_ruled_row_of_wrapped_text_with_numbers_in_it_stays_one_row(self):
        text = ["אספקה עד 30 יום", "מחיר עד 500 שח", "הובלה 40 שח", "אחריות 24 חודש", "כולל התקנה"]
        lines, rules, y = [], [(40, 760, 500, 760)], 760
        for k in range(3):
            lines += [TextLine(t, right, y - 11 * (i + 1), size=9) for i, t in enumerate(text) for right in (265, 425)]
            lines.append(TextLine(str(k + 1), 440, y - 11, size=9, rtl=False))
            y -= 60
            rules.append((40, y, 500, y))
        block = self.read(make_pdf([PdfPage(lines=lines, rules=rules + [(x, 760, x, y) for x in (40, 270, 430, 500)])]))
        self.assertEqual(self.rows(block)[0], ["1", "\n".join(text), "\n".join(text)])
        self.assertNotIn("table_rows_unruled", block.flags)

    def test_a_ruled_row_of_many_lines_with_one_label_stays_one_row(self):
        # A timetable: each ruled row is a part of the day and holds a list of hours in each column.
        rules, lines, y = [(XS[0], TOP, XS[-1], TOP)], [], TOP
        for label in ("בוקר", "ערב"):
            lines.append(TextLine(label, XS[-1] - 8, y - 16, size=10))
            lines += [TextLine(f"{6 + k}:{10 * c}5", XS[c] + 30, y - 16 - 14 * k, size=10, rtl=False) for k in range(5) for c in range(3)]
            y -= 84
            rules.append((XS[0], y, XS[-1], y))
        block = self.read(make_pdf([PdfPage(lines=lines, rules=rules + [(x, TOP, x, y) for x in XS])]))
        self.assertEqual(self.rows(block)[0], ["בוקר", *("\n".join(f"{6 + k}:{10 * c}5" for k in range(5)) for c in (2, 1, 0))])

    def groups(self, *groups):
        """Ruled rows of several lines each; ``groups``: the lines of each, their cells from the left."""
        rules, lines, y = [(XS[0], TOP, XS[-1], TOP)], [], TOP
        for group in groups:
            for k, row in enumerate(group):
                for c, text in enumerate(row):
                    hebrew = any("א" <= ch <= "ת" for ch in text)
                    if text:
                        lines.append(TextLine(text, XS[c + 1] - 8 if hebrew else XS[c] + 30, y - 16 - 14 * k, size=10, rtl=hebrew))
            y -= 14 * len(group) + 14
            rules.append((XS[0], y, XS[-1], y))
        return self.rows(self.read(make_pdf([PdfPage(lines=lines, rules=rules + [(x, TOP, x, y) for x in XS])])))

    def test_a_label_of_two_lines_over_five_hours_keeps_its_row_whole(self):
        day = [[f"{7 + k}:05", f"{7 + k}:15", f"{7 + k}:25", label] for k, label in enumerate(["ראשון", "23.12", "", "", ""])]
        self.assertEqual(self.groups(day, day)[0][0], "ראשון\n23.12")

    def test_a_sparse_column_of_remarks_is_no_label_of_the_body(self):
        body = [["אומדן" if k == 2 else "", *row[1:]] for k, row in enumerate(SIX)]
        total = [["", "80", "90", "סך הכול"]]
        self.assertEqual(self.groups(body, total), [list(reversed(row)) for row in [*body, *total]])

    def test_a_column_of_figures_that_begins_late_is_no_label_of_the_body(self):
        body = [[str(50 + k) if k > 4 else "", str(20 + k), str(30 + k), str(1990 + k)] for k in range(9)]
        self.assertEqual(self.groups(body, body), [list(reversed(row)) for row in [*body, *body]])

    def test_two_ruled_groups_of_figures_are_read_line_by_line(self):
        rules, lines, y = [(XS[0], TOP, XS[-1], TOP)], [], TOP
        for group in (SIX, SIX[::-1]):
            for k, row in enumerate(group):
                lines += [TextLine(t, XS[c + 1] - 8 if c == 3 else XS[c] + 30, y - 16 - 14 * k, size=10, rtl=c == 3) for c, t in enumerate(row)]
            y -= 98
            rules.append((XS[0], y, XS[-1], y))
        block = self.read(make_pdf([PdfPage(lines=lines, rules=rules + [(x, TOP, x, y) for x in XS])]))
        self.assertEqual(self.rows(block), [list(reversed(row)) for row in [*SIX, *SIX[::-1]]])

    def test_a_heading_over_drawn_column_lines_is_one_cell_over_them(self):
        heading = TextLine("Invented units at 2015 prices", XS[0] + 20, TOP - STEP * 4 - 16, size=10, rtl=False)
        body = [*SIX[:3], ["", "", "", ""], *SIX[3:]]
        block = self.read(open_rows(body, extra=[heading]))
        self.assertEqual([(c.text, c.colspan) for c in block.cells[4]], [("", 1), ("", 1), ("Invented units at 2015 prices", 2)])
        self.assertEqual(self.rows(block)[5:], [list(reversed(row)) for row in SIX[3:]])

    def test_a_label_that_runs_into_a_column_with_a_number_stays_whole_in_its_own(self):
        label = TextLine("קרמיקה ופיסול בחומר", XS[-1] - 8, TOP - STEP * 4 - 16, size=10)
        body = [*SIX[:3], ["31", "32", "", ""], *SIX[3:]]
        number = TextLine("33", XS[2] + 6, TOP - STEP * 4 - 16, size=10, rtl=False)
        block = self.read(open_rows(body, extra=[label, number]))
        self.assertEqual(self.rows(block)[4], ["קרמיקה ופיסול בחומר", "33", "32", "31"])

    def test_a_label_that_runs_into_a_merged_body_does_not_join_the_figures(self):
        # No drawn columns in the body: only the label's column is ruled off, and the label runs past its line.
        low = TOP - 40
        bottom = low - 14 * len(SIX) - 14
        rules = [(XS[0], y, XS[-1], y) for y in (TOP, low, bottom)]
        rules += [(x, TOP, x, bottom) for x in (XS[0], XS[3], XS[-1])] + [(x, TOP, x, low) for x in XS[1:3]]
        lines = [TextLine(t, XS[c] + 6, TOP - 20, size=10, rtl=False) for c, t in enumerate(("2021", "2022", "2023"))]
        lines.append(TextLine("ענף", XS[-1] - 8, TOP - 20, size=10))
        rows = [[*row] for row in SIX]
        rows[2][3] = "קרמיקה ופיסול בחומר ובאבן מקומית"
        for k, row in enumerate(rows):
            lines += [TextLine(t, XS[c + 1] - 8 if c == 3 else XS[c] + 6, low - 12 - 14 * k, size=10, rtl=c == 3) for c, t in enumerate(row)]
        block = self.read(make_pdf([PdfPage(lines=lines, rules=rules)]))
        self.assertEqual(self.rows(block)[1:], [list(reversed(row)) for row in rows])

    def test_a_label_printed_over_a_figure_is_taken_apart(self):
        def drawn(text, x, index):
            return [Atom(ch, x + 5 * k, 0, x + 5 * k + 5, 10, 10, index + k) for k, ch in enumerate(text)]

        def words(*parts, xs=()):
            word = sorted((a for part in parts for a in part), key=lambda a: a.x0)
            return ["".join(a.text for a in w) for w in _overprinted([word], list(xs))]

        self.assertEqual(words(drawn("clay", 0, 1), drawn("3.4", 12, 6)), ["clay", "3.4"])
        # Side by side with no overlap it is one word, unless a column line stands between the two.
        self.assertEqual(words(drawn("clay", 0, 1), drawn("34", 20, 5)), ["clay34"])
        self.assertEqual(words(drawn("clay", 0, 1), drawn("34", 20, 5), xs=[20]), ["clay", "34"])

    def test_a_header_heading_with_a_line_under_it_is_one_cell_over_its_columns(self):
        # The line under the heading spans two columns only, and a row of the body has its own columns: read row by row.
        low = TOP - 60
        bottom = low - 14 * len(SIX) - 14
        rules = [(XS[0], y, XS[-1], y) for y in (TOP, low, bottom)] + [(XS[1], TOP - 24, XS[3], TOP - 24)]
        rules += [(x, TOP, x, bottom) for x in (XS[0], XS[1], XS[3], XS[-1])] + [(XS[2], TOP - 24, XS[2], bottom)]
        lines = [TextLine("Invented sector of crafts", XS[1] + 30, TOP - 16, size=10, rtl=False), TextLine("2021", XS[0] + 30, TOP - 50, size=10, rtl=False)]
        lines += [TextLine(t, XS[c] + 30, TOP - 50, size=10, rtl=False) for c, t in ((1, "2022"), (2, "2023"))] + [TextLine("ענף", XS[-1] - 8, TOP - 50, size=10)]
        for k, row in enumerate(SIX):
            lines += [TextLine(t, XS[c + 1] - 8 if c == 3 else XS[c] + 30, low - 12 - 14 * k, size=10, rtl=c == 3) for c, t in enumerate(row)]
        block = self.read(make_pdf([PdfPage(lines=lines, rules=rules)]))
        text = " ".join(c.text for row in block.cells for c in row)
        self.assertIn("Invented sector of crafts", text)
        self.assertIn(("Invented sector of crafts", 2), [(c.text, c.colspan) for c in block.cells[0]])

    def test_a_short_body_is_left_as_it_is(self):
        block = self.read(open_rows(SIX[:3]))
        self.assertNotIn("table_rows_unruled", block.flags)


if __name__ == "__main__":
    unittest.main()
