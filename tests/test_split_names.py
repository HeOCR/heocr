"""Column names that a number table's grid cut into words or into lines, on invented sheets. No OCR executable or weights."""
import unittest
from dataclasses import replace

from PIL import ImageDraw

from heocr.pdf import numeric_headers
from heocr.pdf.split_names import join
from tests.test_boxed_headers import sheet, text

# Columns: names of the rows 0-120, figures 120-220, 220-320, 320-420, 420-520. A figure is 14 pixels high.
NAMES = ([(60, "Place"), (170, "New"), (270, "Old"), (370, "Rent"), (470, "Price")], 140)
CUT = ([(195, "Homes"), (241, "sold")], 100)  # over two columns


def rows(table):
    return [[text(c) for c in row] for row in table.rows]


def under(page, left, right, y):
    ImageDraw.Draw(page).line((left, y, right, y), fill=0, width=2)
    return page


class Sheets(unittest.TestCase):
    def joined(self, *header, rtl=False, rule=None):
        table, page, _ = sheet(list(header), boxes=False, rtl=rtl)
        if rule:
            under(page, *rule)
        return table, join(table, page)

    def same(self, *header, **kwargs):
        self.assertIsNone(self.joined(*header, **kwargs)[1])


class SplitNamesTest(Sheets):
    def test_a_name_cut_into_words_gets_one_cell_over_its_columns(self):
        for rtl in (False, True):
            with self.subTest(rtl=rtl):
                table, out = self.joined(([*CUT[0], (445, "Paid")], 100), NAMES, rtl=rtl)
                order = -1 if rtl else 1
                self.assertEqual(rows(out)[0][::order], ["", "Homes sold", "", "Paid"])
                at = rows(out)[0].index("Homes sold")
                self.assertEqual(out.spans, {(0, at): 2})
                self.assertEqual(out.cell_boxes[0][at], [120, 92, 320, 122])
                self.assertIs(out.rows[1], table.rows[1])
                self.assertEqual(rows(table)[0][::order], ["", "Homes", "sold", "", "Paid"])  # the table given stays as it was

    def test_the_header_step_joins_names(self):
        table, page, _ = sheet([([*CUT[0], (445, "Paid")], 100), NAMES], boxes=False)
        self.assertIn("Homes sold", rows(numeric_headers.recover(table, page, False, lambda: False))[0])
        self.assertIsNone(numeric_headers.recover(table, page, False, lambda: True))

    def test_words_that_are_no_phrase_stay_apart(self):
        for name, line in {"far apart": [(195, "Homes"), (246, "sold")], "a sign between": [(195, "Homes"), (241, "sold|")],
                           "two languages": [(195, "Homes"), (241, "בתים")], "two numbers": [(195, "20100"), (241, "2020")]}.items():
            with self.subTest(name):
                self.same(([*line, (445, "Paid")], 100), NAMES)

    def test_names_of_two_columns_never_share_a_cell(self):
        # Each stands in the middle of its own column, close to the next one.
        self.same(([(170, "Restaurants"), (270, "Enterprises"), (445, "Paid")], 100), NAMES)
        # The lowest row holds the columns' own names.
        self.same(([(60, "Place"), (195, "Homes"), (241, "sold"), (370, "Rent"), (470, "Price")], 140))

    def test_a_row_with_missing_figures_holds_no_names(self):
        # Most of its figures are dashes, so the body seems to start only below it.
        row = [(195, "April"), (236, "1975")]
        for signs, whole in {("--", "\u2014"): False, ("-", "\u05be"): False, ("--", "Price"): True, ("Rent-", "--"): True}.items():
            with self.subTest(signs=signs):
                _, out = self.joined(([*row, (370, signs[0]), (470, signs[1])], 80), ([(370, "New"), (470, "Old")], 110), NAMES)
                self.assertEqual(out is not None and "April 1975" in rows(out)[0], whole)

    def test_a_cell_that_holds_another_name_is_left_alone(self):
        self.same(([*CUT[0], (300, "to"), (445, "Paid")], 100), NAMES)

    def test_a_line_over_the_middle_of_the_table_covers_it(self):
        _, out = self.joined(([(200, "Homes"), (245, "sold"), (295, "lately")], 100), NAMES)
        self.assertEqual((rows(out)[0], out.spans), (["Homes sold lately"], {(0, 0): 5}))

    def test_a_line_at_the_edge_covers_the_columns_of_figures(self):
        _, out = self.joined(([(400, "Prices"), (445, "paid")], 100), NAMES)
        self.assertEqual((rows(out)[0], out.spans), (["", "Prices paid"], {(0, 1): 4}))

    def test_the_line_printed_under_a_name_shows_its_columns(self):
        header = ([(400, "Prices"), (445, "paid")], 100), NAMES
        _, out = self.joined(*header, rule=(225, 515, 120))
        self.assertEqual((rows(out)[0], out.spans), (["", "", "Prices paid"], {(0, 2): 3}))
        # One under the whole table says nothing about the name, nor does one that ends under it.
        for rule in ((2, 518, 120), (225, 420, 120), (400, 515, 120)):
            self.assertEqual(self.joined(*header, rule=rule)[1].spans, {(0, 1): 4})

    def test_a_part_of_a_name_covers_only_its_words(self):
        # Half a pair of brackets.
        self.assertEqual(self.joined(([(400, "Prices"), (445, "paid)")], 100), NAMES)[1].spans, {(0, 3): 2})
        # Below a row of several names it is one more line of one of them.
        _, out = self.joined(([(60, "Size"), (270, "Kind"), (445, "Paid")], 60), ([(400, "Prices"), (445, "paid")], 100), NAMES)
        self.assertEqual(out.spans, {(1, 3): 2})

    def test_a_column_without_figures_parts_the_figures(self):
        table, page, _ = sheet([([(400, "Prices"), (445, "paid")], 100), NAMES], boxes=False)
        for row in table.rows[2:]:
            row[2].clear()
        self.assertEqual(join(table, page).spans, {(0, 3): 2})

    def test_a_row_with_a_tall_cell_stays_as_it_is(self):
        table, page, _ = sheet([([*CUT[0], (445, "Paid")], 100), NAMES], boxes=False)
        self.assertIsNone(join(replace(table, rowspans={(0, 0): 2}), page))


TWO = ([(220, "Households"), (445, "Paid")], 90), ([(220, "built"), (380, "by"), (470, "to")], 114)


class NamesInLinesTest(Sheets):
    def test_a_group_name_in_two_lines_gets_one_cell(self):
        for rtl in (False, True):
            with self.subTest(rtl=rtl):
                _, out = self.joined(*TWO, NAMES, rtl=rtl)
                order = -1 if rtl else 1
                self.assertEqual(rows(out)[0][::order], ["", "Households/built", "", "Paid"])
                self.assertEqual(rows(out)[1][::order], ["", "", "", "by", "to"])
                at = rows(out)[0].index("Households/built")
                self.assertEqual(out.spans, {(0, at): 2})
                self.assertEqual(out.cell_boxes[0][at], [120, 82, 320, 136])

    def test_a_row_left_empty_goes(self):
        _, out = self.joined(([(220, "Households"), (445, "Paid")], 70), ([(220, "built")], 94), ([(220, "lately")], 118), ([(195, "Kinds"), (241, "here"), (470, "All")], 142),
                             ([(60, "Place"), (170, "New"), (270, "Old"), (370, "Rent"), (470, "Price")], 160), rule=(130, 310, 137))
        self.assertEqual([r[1] for r in rows(out)[:3]], ["Households/built/lately", "Kinds here", "New"])
        self.assertEqual(out.spans, {(0, 1): 2, (1, 1): 2})
        self.assertEqual((len(out.rows), len(out.cell_boxes)), (9, 9))

    def test_a_long_name_of_one_column_is_no_group_name(self):
        # Nothing, or one name only, stands below its two lines.
        for lowest in ([(60, "Place"), (370, "Rent"), (470, "Price")], [(60, "Place"), (170, "New"), (370, "Rent"), (470, "Price")],
                       [(60, "Place"), (195, "Homes"), (241, "sold"), (370, "Rent"), (470, "Price")]):
            self.same(*TWO, (lowest, 140))

    def test_lines_that_do_not_go_on_stay_in_their_rows(self):
        first = [(220, "Households"), (445, "Paid")]
        rest = [(380, "by"), (470, "to")]
        self.same((first, 86), ([(220, "built"), *rest], 114), NAMES)  # too far below
        self.same((first, 90), ([(220, "נבנו"), *rest], 114), NAMES)  # the other language
        self.same((first, 90), ([(228, "built"), *rest], 114), NAMES)  # not under its middle
        self.same(([(188, "Telecommunication"), (445, "Paid")], 90), ([(188, "built"), *rest], 114), NAMES)  # beside the middle of the columns
        self.same(*TWO, NAMES, rule=(130, 310, 109))  # a line between them
        self.same((first, 90), ([(220, "built"), (300, "or"), *rest], 114), NAMES)  # another name beside the second line
        self.same(([(220, "Households"), (300, "or"), (445, "Paid")], 90), TWO[1], NAMES)  # and beside the first

    def test_each_column_of_a_group_has_a_name(self):
        lines = ([(270, "Internationalconferences")], 90), ([(270, "held"), (470, "to")], 114)
        self.assertEqual(self.joined(*lines, NAMES)[1].spans, {(0, 1): 3})
        self.same(*lines, ([(60, "Place"), (170, "New"), (370, "Rent"), (470, "Price")], 140))

    def over_two_columns(self, *header, r, at=1):
        """The sheet with the cells of two columns in row ``r`` as one."""
        table, page, _ = sheet([*header, NAMES], boxes=False)
        a, b = table.cell_boxes[r][at : at + 2]
        table.rows[r][at : at + 2] = [table.rows[r][at] + table.rows[r][at + 1]]
        table.cell_boxes[r][at : at + 2] = [[*a[:2], *b[2:]]]
        return replace(table, spans={(r, at): 2}), page

    def test_two_names_in_a_cell_are_no_line_of_a_name(self):
        pair = [(170, "Used"), (270, "Sold")]
        self.assertIsNone(join(*self.over_two_columns(TWO[0], ([*pair, (470, "to")], 114), r=1)))
        self.assertIsNone(join(*self.over_two_columns(([*pair, (445, "Paid")], 90), TWO[1], r=0)))
        self.assertEqual(rows(join(*self.over_two_columns(*TWO, r=1)))[0], ["", "Households/built", "", "Paid"])

    def test_a_cell_that_reaches_past_the_name_is_not_cut(self):
        self.assertIsNone(join(*self.over_two_columns(*TWO, r=0, at=2)))

    def test_a_name_goes_on_into_the_lowest_row_never(self):
        self.same(([(220, "Households"), (445, "Paid")], 116), ([(60, "Place"), (220, "built"), (370, "Rent"), (470, "Price")], 140))

    def test_a_table_with_tall_cells_keeps_its_rows(self):
        table, page, _ = sheet([*TWO, NAMES], boxes=False)
        self.assertIsNone(join(replace(table, rowspans={(0, 0): 2}), page))


if __name__ == "__main__":
    unittest.main()
