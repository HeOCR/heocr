"""Statistics tables that draw column lines in the header only and row lines beside the labels only: the body closes as one
merged cell, and its numbers belong to the grid's cells (invented text and numbers)."""

import unittest

import heocr
from heocr.pdf.lines import Atom
from heocr.pdf.tables import _overprinted, _phrases_whole, _words_whole
from tests.synth.pdf import _advance, PdfPage, TextLine, make_pdf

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

    def test_texts_of_neighbouring_columns_stay_apart_however_close_they_stand(self):
        # A row of units: each text fills its own column, and the gaps over the column lines are as narrow as a space.
        texts, gap = ("thousand NIS", "percent rise", "index points"), 3
        xs = [40, 130]
        for text in texts:
            xs.append(xs[-1] + sum(map(_advance, text)) / 100 + gap)
        units = [["", *texts, ""]]
        body = [[str(10 * k + c) for c in range(4)] + ["ענף"] for k in range(1, 8)]
        rules = [(40, y, xs[-1] + 80, y) for y in (TOP, TOP - 20, TOP - 170)] + [(x, TOP, x, TOP - 170) for x in [*xs, xs[-1] + 80]]
        lines = [TextLine(t, x + 6, TOP - 14, size=10, rtl=False) for t, x in zip(("2015", "2016", "2017", "2018", "Name"), xs)]
        for k, row in enumerate([*body[:3], *units, *body[3:]]):
            lines += [TextLine(t, xs[c] + (gap / 2 if row in units else 6), TOP - 32 - 16 * k, size=10, rtl=False) for c, t in enumerate(row) if t]
        block = self.read(make_pdf([PdfPage(lines=lines, rules=rules)]))
        self.assertEqual([c.text for c in block.cells[4]], ["", *reversed(texts), ""])

    def test_two_phrases_that_enter_one_column_from_both_sides_keep_a_cell_each(self):
        xs = [40, 130, 170, 280, 320, 440]
        body = [[str(10 * k + c) for c in range(4)] + ["ענף"] for k in range(1, 8)]
        rules = [(40, y, 440, y) for y in (TOP, TOP - 20, TOP - 170)] + [(x, TOP, x, TOP - 170) for x in xs]
        lines = [TextLine(t, x + 6, TOP - 14, size=10, rtl=False) for t, x in zip(("2015", "2016", "2017", "2018", "Name"), xs)]
        for k, row in enumerate([*body[:3], [""] * 5, *body[3:]]):
            lines += [TextLine(t, xs[c] + 6, TOP - 32 - 16 * k, size=10, rtl=False) for c, t in enumerate(row) if t]
        lines += [TextLine(t, x, TOP - 32 - 16 * 3, size=10, rtl=False) for t, x in (("extraordinary", 134), ("manufacturing", 251))]
        block = self.read(make_pdf([PdfPage(lines=lines, rules=rules)]))
        self.assertEqual([c.text for c in block.cells[4] if c.text], ["manufacturing", "extraordinary"])

    def test_a_label_kept_whole_stays_so_when_the_band_below_is_left_to_the_row_pass(self):
        xs = [40, 130, 220, 310, 400, 520]
        middle, low = TOP - 152, TOP - 268
        rules = [(40, y, 520, y) for y in (TOP, TOP - 20, middle, low)] + [(x, TOP, x, low) for x in xs]
        lines = [TextLine(t, x + 6, TOP - 14, size=10, rtl=False) for t, x in zip(("2015", "2016", "2017", "2018", "Name"), xs)]
        for k in range(8):
            figures = {c: str(10 * k + c + 10) for c in range(4) if k != 3 or c in (0, 3)}
            lines += [TextLine(t, xs[c] + 6, TOP - 32 - 16 * k, size=10, rtl=False) for c, t in figures.items()]
            lines.append(TextLine("מוצרי מתכת חשמל ומכונות כלליות" if k == 3 else "ענף", 514, TOP - 32 - 16 * k, size=10))
        for k, text in enumerate(("remark one", "see below", "as before", "no change", "new rule", "old rule", "last one")):
            y = middle - 12 - 16 * k
            lines += [TextLine(str(300 + k), 46, y, size=10, rtl=False), TextLine(text, 226, y, size=10, rtl=False), TextLine("קדרות", 514, y, size=10)]
        block = self.read(make_pdf([PdfPage(lines=lines, rules=rules)]))
        self.assertEqual(self.rows(block)[4], ["מוצרי מתכת חשמל ומכונות כלליות", "43", "", "", "40"])

    def test_two_headings_with_a_line_under_each_are_two_cells(self):
        # The lines under the headings leave a gap between them, and the header band is read row by row.
        xs, low = [40, 130, 220, 310, 400, 520], TOP - 44
        bottom = low - 14 * 7 - 6
        rules = [(40, y, 520, y) for y in (TOP, low, bottom)] + [(44, TOP - 15, 216, TOP - 15), (224, TOP - 15, 396, TOP - 15)]
        rules += [(x, TOP if x in (40, 520) else TOP - 15, x, bottom) for x in xs]
        lines = [TextLine(t, x, TOP - 11, size=10, rtl=False) for t, x in (("Group one", 90), ("Group two", 270))]
        lines += [TextLine(t, x + 20, low + 6, size=10, rtl=False) for t, x in zip(("2015", "2016", "2017", "2018", "Name"), xs)]
        for k in range(1, 8):
            lines += [TextLine(str(10 * k + c), xs[c] + 20, low + 2 - 14 * k, size=10, rtl=False) for c in range(4)] + [TextLine("ענף", 514, low + 2 - 14 * k, size=10)]
        block = self.read(make_pdf([PdfPage(lines=lines, rules=rules)]))
        self.assertEqual([(c.text, c.colspan) for c in block.cells[0][1:]], [("Group two", 2), ("Group one", 2)])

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

    def test_a_letter_next_to_a_column_line_stays_in_its_cell(self):
        text = "Whole labels"
        for over in (1.5, 2, 2.5):  # points the label runs over the line: the middle of its first letter is within a point of it
            low, xs = TOP - 20, [40, 130, 220, 310, 400, 520]
            rules = [(40, y, 520, y) for y in (TOP, low, low - 116)] + [(x, TOP, x, low - 116) for x in xs]
            lines = [TextLine(t, x + 6, TOP - 14, size=10, rtl=False) for t, x in zip(("2015", "2016", "2017", "2018", "Name"), xs)]
            for k in range(7):
                figures = {c: str(10 * k + c + 10) for c in range(4) if k != 3 or c in (0, 3)}
                lines += [TextLine(t, xs[c] + 6, low - 12 - 16 * k, size=10, rtl=False) for c, t in figures.items()]
                lines.append(TextLine(text if k == 3 else "ענף", 400 - over if k == 3 else 514, low - 12 - 16 * k, size=10, rtl=k != 3))
            doc = heocr.extract(make_pdf([PdfPage(lines=lines, rules=rules)]), ocr=False)
            self.assertEqual([b.kind for b in doc.blocks], ["table"])
            self.assertEqual([c.text for c in doc.blocks[0].cells[4]], [text, "43", "", "", "40"])

    def test_header_years_closer_than_a_space_keep_their_columns(self):
        xs, low = [40, 61, 82, 103, 124, 204], TOP - 20
        rules = [(40, y, 204, y) for y in (TOP, low, low - 116)] + [(x, TOP, x, low - 116) for x in xs]
        lines = [TextLine(str(2015 + c), xs[c] + 0.5, TOP - 14, size=10, rtl=False) for c in range(4)] + [TextLine("ענף", 198, TOP - 14, size=10)]
        for k in range(7):
            lines += [TextLine(str(10 * k + c + 10), xs[c] + 5, low - 12 - 16 * k, size=10, rtl=False) for c in range(4)] + [TextLine("ענף", 198, low - 12 - 16 * k, size=10)]
        block = self.read(make_pdf([PdfPage(lines=lines, rules=rules)]))
        self.assertEqual([c.text for c in block.cells[0]], ["ענף", "2018", "2017", "2016", "2015"])

    def test_a_date_of_the_header_that_runs_over_a_column_line_stays_whole(self):
        def drawn(text, x):
            return [Atom(ch, x + 5 * k, 0, x + 5 * k + 5, 10, 10, k) for k, ch in enumerate(text)]

        date = drawn("31.5.2003", 70)
        places = _words_whole(date, [[0, 0, 100, 20], [100, 0, 200, 20]])
        self.assertEqual({places[id(a)][0] for a in date}, {50})

    def test_touching_texts_in_hebrew_and_arabic_are_two_cells(self):
        def drawn(text, x):
            return [Atom(ch, x + 5 * k, 0, x + 5 * k + 5, 10, 10, int(x) + k) for k, ch in enumerate(text)]

        def cells(*texts):  # one word on each side of the column line at 100, a space apart
            words = [drawn(texts[0], 98 - 5 * len(texts[0])), drawn(texts[1], 101)]
            row = [{"box": [x, 0, x + 100, 20], "colspan": 1, "rowspan": 1, "placeholder": False, "col": c} for c, x in enumerate((0, 100))]
            return len(_phrases_whole([0, 100, 200], row, [words], {}))

        self.assertEqual(cells("شمال", "צפון"), 2)
        self.assertEqual(cells("כפרי", "צפון"), 1)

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

    def test_text_of_a_merged_cell_that_another_phrase_takes_columns_from_stays_whole(self):
        low = TOP - 40
        rows = [*SIX[:3], [""] * 4, *SIX[3:]]
        bottom = low - 14 * len(rows) - 14
        rules = [(XS[0], y, XS[-1], y) for y in (TOP, low, bottom)]
        rules += [(x, TOP, x, bottom) for x in (XS[0], XS[3], XS[-1])] + [(x, TOP, x, low) for x in XS[1:3]]
        lines = [TextLine(t, XS[c] + 6, TOP - 20, size=10, rtl=False) for c, t in enumerate(("2021", "2022", "2023"))]
        lines.append(TextLine("ענף", XS[-1] - 8, TOP - 20, size=10))
        for k, row in enumerate(rows):
            lines += [TextLine(t, XS[c + 1] - 8 if c == 3 else XS[c] + 6, low - 12 - 14 * k, size=10, rtl=c == 3) for c, t in enumerate(row) if t]
        y = low - 12 - 14 * 3
        lines += [TextLine("Invented thousands of units", XS[0] + 40, y, size=10, rtl=False), TextLine("אלפי יחידות שהומצאו", XS[3] + 50, y, size=10)]
        block = self.read(make_pdf([PdfPage(lines=lines, rules=rules)]))
        self.assertEqual([c.text for c in block.cells[4] if c.text], ["אלפי יחידות שהומצאו", "Invented thousands of units"])

    def test_a_figure_beside_text_that_has_its_cell_already_stays_whole(self):
        # Once the text around it has its cells, a line between two of them runs through the figure.
        xs, at, line = [0.0, 45.0, 90.0, 110.0, 140.0, 185.0, 275.0], 0, []
        for text, x in (("ab", 22.8), ("2015", 35.6), ("abcdef", 59.1), ("abcdefghi", 91.9), ("ab", 139.7), ("abcde", 169.7), ("abcdefghi", 197.5)):
            line.append([Atom(t, x + 5 * k, 0.0, x + 5 * k + 5, 10.0, 10.0, at + k) for k, t in enumerate(text)])
            at += len(text) + 1
        cells = [{"box": [xs[c], 0.0, xs[c + 2], 10.0], "colspan": 2, "rowspan": 1, "placeholder": False, "col": c, "unruled": True} for c in (0, 2, 4)]
        points = {}
        cells = _phrases_whole(xs, cells, [line], points)
        for word in line:
            places = [points.get(id(a), (a.cx, a.cy))[0] for a in word]
            self.assertEqual(len({next(k for k, c in enumerate(cells) if c["box"][0] <= x < c["box"][2]) for x in places}), 1, "".join(a.text for a in word))

    def test_a_phrase_over_the_column_lines_of_a_small_table_does_not_undo_it(self):
        # Two columns that the body does not rule: the phrase stands over their line, whole in one cell.
        xs, low, bottom = [40.0, 120.0, 200.0, 260.0, 305.0], 680, 554
        rules = [(xs[0], y, xs[-1], y) for y in (720, low, bottom)]
        rules += [(x, 720, x, bottom if x != 120.0 else low) for x in xs]
        lines = [TextLine(str(2015 + c), xs[c] + 5, 700, size=10, rtl=False) for c in range(4)]
        for k in range(8):
            if k != 3:
                lines += [TextLine(str(10 * (k + 1) + c), xs[c] + 5, low - 12 - 14 * k, size=10, rtl=False) for c in range(4)]
        y = low - 12 - 14 * 3
        lines += [TextLine("thousands estimate", 48, y, size=10, rtl=False), TextLine("מוצרים אומדן 1,250", 281, y, size=10)]
        block = self.read(make_pdf([PdfPage(lines=lines, rules=rules)]))
        self.assertEqual(len(block.cells), 9)
        self.assertEqual([c.text for c in block.cells[4] if c.text], ["מוצרים אומדן 1,250", "thousands estimate"])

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

    def test_short_number_rows_each_have_a_label_and_aligned_figures(self):
        body = [BODY[0], BODY[2], BODY[3], SIX[4]]
        for count in (2, 3, 4):
            for drop in ((), (1, 2)):
                with self.subTest(count=count, drop=drop):
                    doc = heocr.extract(open_rows(body[:count], drop=drop), ocr=False)
                    block, = [b for b in doc.blocks if b.kind == "table"]
                    self.assertEqual(self.rows(block), [list(reversed(r)) for r in [HEAD, *body[:count]]])
                    self.assertIn("table_short_number_rows", block.flags)
                    self.assertIn("table_short_number_rows", doc.pages[0].flags)
                    self.assertEqual(doc.pages[0].signals["table_short_number_rows"], 1)
                    self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_short_rows_need_separate_labels_and_figures(self):
        for body in ([BODY[0], [*BODY[2][:-1], ""]], [BODY[0], ["note", "23", "18", "רקמה"]],
                     [BODY[0], ["7:15", "8:15", "9:15", "בוקר"]]):
            with self.subTest(body=body):
                block = self.read(open_rows(body))
                self.assertEqual(len(block.cells), 2)
                self.assertNotIn("table_short_number_rows", block.flags)

    def test_short_rows_need_headings_and_stable_column_alignment(self):
        data = [BODY[0], BODY[2]]
        missing = open_rows(data, head=["", *HEAD[1:]])
        shifted = TextLine("19", XS[0] + 72, TOP - 2 * STEP - 16, size=10, rtl=False)
        uneven = open_rows([data[0], ["", *data[1][1:]]], extra=[shifted])
        for pdf in (missing, uneven):
            block = self.read(pdf)
            self.assertEqual(len(block.cells), 2)
            self.assertNotIn("table_short_number_rows", block.flags)

    def test_short_body_with_a_gap_in_the_figures_stays_whole(self):
        block = self.read(open_rows(SIX[:3]))
        self.assertNotIn("table_rows_unruled", block.flags)


if __name__ == "__main__":
    unittest.main()
