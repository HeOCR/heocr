"""D4d: XLSX workbooks, each sheet a table block. Synthetic workbooks only."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import heocr
from heocr import xlsx
from tests.synth.pptx import chart_space
from tests.synth.xlsx import Sheet, Workbook, c, row


def extract(book: Workbook | bytes, **kwargs) -> heocr.Document:
    doc = heocr.extract(book.build() if isinstance(book, Workbook) else book, **kwargs)
    assert heocr.validate(doc.to_dict()) == [], heocr.validate(doc.to_dict())
    return doc


def grid(block):
    return [[cell.text for cell in r] for r in block.cells]


def tables(doc):
    return [b for b in doc.blocks if b.kind == "table"]


# Styles: 0 General, 1 #,##0.00, 2 0%, 3 short date (14), 4 custom ₪ amount, 5 custom Hebrew long date, 6 a condition (unknown), 7 time.
STYLED = Workbook(
    strings=["שם", "סכום", "תאריך", "אחוז"],
    num_fmts={164: '#,##0 "₪"', 165: "[$-40D]d mmmm yyyy", 166: "[>100]0;0"},
    xfs=[0, 4, 9, 14, 164, 165, 166, 20],
)


class SheetTest(unittest.TestCase):
    def test_a_sheet_is_a_heading_and_a_table(self) -> None:
        book = Workbook(strings=["שם", "כמות", "עט", "מחברת"], sheets=[
            Sheet("מלאי", rows=[row(1, [c("A1", 0, t="s"), c("B1", 1, t="s")]), row(2, [c("A2", 2, t="s"), c("B2", 5)]), row(3, [c("A3", 3, t="s"), c("B3", 12)])]),
        ])
        doc = extract(book)
        self.assertEqual(doc.format, "xlsx")
        self.assertEqual([(b.kind, b.text) for b in doc.blocks if b.kind == "heading"], [("heading", "מלאי")])
        self.assertIn("sheet_name", doc.blocks[0].flags)
        table = tables(doc)[0]
        self.assertEqual(grid(table), [["שם", "כמות"], ["עט", "5"], ["מחברת", "12"]])
        self.assertEqual(table.direction, "rtl")
        self.assertEqual({b.source for b in doc.blocks}, {"office_xml"})
        self.assertEqual({b.tool for b in doc.blocks}, {"heocr.xlsx"})
        self.assertEqual(doc.unread, [])

    def test_sheets_in_order_and_direction_per_sheet(self) -> None:
        book = Workbook(sheets=[Sheet("Summary", rows=[row(1, [c("A1", inline="Total")])], rtl=False), Sheet("פירוט", rows=[row(1, [c("A1", inline="שורה")])])])
        doc = extract(book)
        self.assertEqual([b.text for b in doc.blocks if b.kind == "heading"], ["Summary", "פירוט"])
        self.assertEqual([t.direction for t in tables(doc)], ["ltr", "rtl"])

    def test_the_grid_holds_only_rows_and_columns_with_a_value(self) -> None:
        book = Workbook(sheets=[Sheet("א", rows=[row(3, [c("C3", 1), c("E3", 2)]), row(5, [c("D5", 3)]), row(7, [c("F7", 4)])])])
        table = tables(extract(book))[0]
        self.assertEqual(grid(table), [["1", "", "2", ""], ["", "3", "", ""], ["", "", "", "4"]])
        self.assertEqual(set(table.flags), {"empty_rows_left_out"})

    def test_a_stray_value_far_away_costs_one_row_or_column(self) -> None:
        rows = [row(r, [c(f"A{r}", inline=f"שורה {r}"), c(f"B{r}", r)]) for r in range(1, 1001)]
        far_right = Workbook(sheets=[Sheet("א", rows=[rows[0][:-6] + c("XFD1", inline="הערה ישנה") + "</row>"] + rows[1:])])
        doc = extract(far_right)
        table = tables(doc)[0]
        self.assertEqual((len(table.cells), len(table.cells[0])), (1000, 3))
        self.assertEqual(table.cells[999][0].text, "שורה 1000")
        self.assertEqual(doc.unread, [])
        self.assertIn("empty_columns_left_out", table.flags)
        far_down = Workbook(sheets=[Sheet("א", rows=rows[:10] + [row(1048576, [c("A1048576", inline="תחתית")])])])
        table = tables(extract(far_down))[0]
        self.assertEqual(len(table.cells), 11)
        self.assertEqual(table.cells[-1][0].text, "תחתית")

    def test_strict_namespace_and_cells_without_references(self) -> None:
        book = Workbook(strict=True, sheets=[Sheet("א", rows=['<row><c><v>1</v></c><c><v>2</v></c></row><row><c><v>3</v></c></row>'])])
        self.assertEqual(grid(tables(extract(book))[0]), [["1", "2"], ["3", ""]])

    def test_an_empty_workbook_and_a_broken_one(self) -> None:
        empty = extract(Workbook(sheets=[Sheet("ריק")]))
        self.assertIn("no_text", empty.flags)
        self.assertEqual(tables(empty), [])
        doc = heocr.extract(Workbook(sheets=[Sheet("א", rows=["<row"])]).build())
        self.assertEqual([u.reason for u in doc.unread], ["xlsx_unreadable"])
        self.assertIn("not_read", doc.flags)


class ValueTest(unittest.TestCase):
    def test_strings_formulas_booleans_and_errors(self) -> None:
        rich = ('<si><r><t>טקסט </t></r><r><rPr><b/></rPr><t>מודגש</t></r><rPh><t>פונטי</t></rPh></si>',)
        book = Workbook(strings=["רגיל", rich, "x_x000D_y"], sheets=[Sheet("א", rows=[row(1, [
            c("A1", 0, t="s"), c("B1", 1, t="s"), c("C1", inline="בתוך התא"), c("D1", 2, t="s"),
        ]), row(2, [
            c("A2", 30, f="SUM(B3:B4)"), c("B2", "מחושב", t="str", f="A1&\"\""), c("C2", f="NOW()"), c("D2", 1, t="b"), c("E2", "#DIV/0!", t="e", f="1/0"),
        ])])])
        table = tables(extract(book))[0]
        self.assertEqual(grid(table), [["רגיל", "טקסט מודגש", "בתוך התא", "x\ry", ""], ["30", "מחושב", "", "TRUE", "#DIV/0!"]])
        flags = {cell.text: cell.flags for cell in table.cells[1]}
        self.assertEqual(table.cells[1][2].flags, ["formula_not_cached"])
        self.assertEqual(flags["#DIV/0!"], ["formula_error"])

    def test_numbers_and_dates_as_their_format_shows_them(self) -> None:
        book = Workbook(**{**STYLED.__dict__, "sheets": [Sheet("א", rows=[row(1, [
            c("A1", "1234.5"), c("B1", "1234.567", s=1), c("C1", "0.155", s=2), c("D1", "46342", s=3),
            c("E1", "8500000", s=4), c("F1", "46342", s=5), c("G1", "0.75", s=7), c("H1", "0.30000000000000004"),
        ])])]})
        doc = extract(book)
        self.assertEqual(grid(tables(doc)[0]), [["1234.5", "1,234.57", "16%", "16/11/2026", "8,500,000 ₪", "16 נובמבר 2026", "18:00", "0.3"]])
        self.assertIn("date_format_locale_assumed", doc.flags)

    def test_an_unknown_format_keeps_the_raw_value_and_says_so(self) -> None:
        book = Workbook(**{**STYLED.__dict__, "sheets": [Sheet("א", rows=[row(1, [c("A1", "1.25", s=6)])])]})
        cell = tables(extract(book))[0].cells[0][0]
        self.assertEqual((cell.text, cell.flags), ("1.25", ["number_format_unknown"]))

    def test_text_cells_use_the_text_section_of_their_format(self) -> None:
        book = Workbook(strings=["סוד", "אבג"], num_fmts={164: ";;;", 165: '0;-0;0;"פריט: "@', 166: '"שם: "@'}, xfs=[0, 164, 165, 166],
                        sheets=[Sheet("א", rows=[row(1, [
                            c("A1", 0, t="s", s=1), c("B1", 1, t="s", s=2), c("C1", 1, t="s", s=3), c("D1", inline="דלת", s=2),
                            c("E1", "גימל", t="str", f='"גימל"', s=3), c("F1", 5, s=2), c("G1", 1, t="s"), c("H1", 1, t="s", s=1),
                        ])])])
        doc = extract(book)
        # ";;;" hides a cell in Excel, but has no "@": the text is kept, never dropped.
        self.assertEqual(grid(tables(doc)[0]), [["סוד", "פריט: אבג", "שם: אבג", "פריט: דלת", "שם: גימל", "5", "אבג", "אבג"]])

    def test_builtin_accounting_formats_without_a_currency_symbol(self) -> None:
        book = Workbook(xfs=[0, 41, 43], sheets=[Sheet("א", rows=[row(1, [
            c("A1", "1234.5", s=1), c("B1", "-1234.5", s=1), c("C1", "1234.5", s=2), c("D1", "-1234.5", s=2),
        ])])])
        self.assertEqual(grid(tables(extract(book))[0]), [[" 1,235 ", " (1,235)", " 1,234.50 ", " (1,234.50)"]])

    def test_the_1904_date_system(self) -> None:
        book = Workbook(date1904=True, xfs=[0, 14], sheets=[Sheet("א", rows=[row(1, [c("A1", "44880", s=1)])])])
        self.assertEqual(grid(tables(extract(book))[0]), [["16/11/2026"]])


class FormatTest(unittest.TestCase):
    def test_codes(self) -> None:
        cases = [
            (1234.5, "General", "1234.5"), (1.5e-7, "General", "1.5E-07"), (2.5, "0", "3"), (-1234, "#,##0 ;(#,##0)", "(1,234)"),
            (-5, "0.00", "-5.00"), (0, '0;-0;"-"', "-"), (0.5, "#.00", ".50"), (5, "000", "005"), (3, '0 "ימים"', "3 ימים"),
            (8500000, "[$₪-40D] #,##0.00", "₪ 8,500,000.00"), (1234.5, "#,##0.00_);[Red](#,##0.00)", "1,234.50 "),
            (46342, "yyyy-mm-dd", "2026-11-16"), (46342.75, "dd/mm/yyyy h:mm", "16/11/2026 18:00"), (46342, "d-mmm-yy", "16-Nov-26"),
            (0.5, "h:mm AM/PM", "12:00 PM"), (61, "dd/mm/yyyy", "01/03/1900"), (46342, "dddd", "Monday"),
            # accounting: "* " fills and "_-" pads, the zero section is a dash
            (1234.5, '_-* #,##0.00_-;-* #,##0.00_-;_-* "-"??_-;_-@_-', " 1,234.50 "), (-1234.5, '_-* #,##0.00_-;-* #,##0.00_-;_-* "-"??_-;_-@_-', "-1,234.50 "),
            (0, '_-* #,##0.00_-;-* #,##0.00_-;_-* "-"??_-;_-@_-', " - "), (5, "+0;-0;0", "+5"), (-5, "+0;-0;0", "-5"), (-0.256, "0.0%", "-25.6%"),
            # thousands scaling, scientific, fractions, elapsed time
            (1234.5, "#,##0.0,", "1.2"), (1234567, '#,##0,,"M"', "1M"), (12345678, "#,##0,", "12,346"),
            (1234567, "0.00E+00", "1.23E+06"), (0.000123, "0.00E+00", "1.23E-04"), (999999, "0.0E+0", "1.0E+6"), (0, "0.0E+0", "0.0E+0"),
            (0.5, "# ?/?", "1/2"), (1.5, "# ?/?", "1 1/2"), (2, "# ?/?", "2"), (3.14159, "# ??/??", "3 14/99"), (1.25, "# ?/8", "1 2/8"), (0.25, "?/?", "1/4"),
            (1.5, "[h]:mm", "36:00"), (0.0105, "[m]:ss", "15:07"), (0.5, "h:mm", "12:00"),
            # a literal after General; "#" places keep the decimal point; a colour before elapsed time
            (5, 'General" יח\'"', "5 יח'"), (-5, 'General" יח\'"', "-5 יח'"), (5, '"סך: "General', "סך: 5"),
            (12, "0.##", "12."), (1234, "#,##0.##", "1,234."), (12.5, "0.##", "12.5"), (0.5, "#.##", ".5"),
            (1.5, "[Red][h]:mm", "36:00"), (1.5, "[$-40D][h]:mm", "36:00"),
        ]
        for value, code, expected in cases:
            with self.subTest(code=code, value=value):
                self.assertEqual(xlsx.format_number(value, code), expected)

    def test_fractional_seconds_are_shown_not_rounded_away(self) -> None:
        # 2031-09-24 11:47:53.527 as an Excel serial (days since 1899-12-30).
        serial = 48115 + (11 * 3600 + 47 * 60 + 53.527) / 86400
        self.assertEqual(xlsx.format_number(serial, "yyyy-mm-dd hh:mm:ss.000"), "2031-09-24 11:47:53.527")
        self.assertEqual(xlsx.format_number(serial, "hh:mm:ss.00"), "11:47:53.53")
        self.assertEqual(xlsx.format_number(serial, "hh:mm:ss"), "11:47:54")

    def test_codes_beyond_the_renderer(self) -> None:
        for value, code in ((5, "[>100]0;0"), (0.5, "dd/mm/yyyy"), (60, "dd/mm/yyyy"), (1.5, "##0.0E+0"), (0.3, "# ?/?? ?")):
            with self.subTest(code=code):
                with self.assertRaises(xlsx._Unknown):
                    xlsx.format_number(value, code)


class SplitTablesTest(unittest.TestCase):
    def book(self, merges=()):
        return Workbook(sheets=[Sheet("א", merges=list(merges), rows=[
            row(1, [c("A1", inline="שם"), c("B1", inline="סכום")]), row(2, [c("A2", inline="א"), c("B2", 1)]),
            row(5, [c("A5", inline="תאריך"), c("B5", inline="ערך"), c("C5", inline="הערה")]), row(6, [c("A6", inline="ב"), c("B6", 2), c("C6", 3)]),
            row(9, [c("D9", inline="סוף")]),
        ])])

    def test_default_is_one_table(self) -> None:
        found = tables(extract(self.book()))
        self.assertEqual(len(found), 1)
        self.assertEqual(len(found[0].cells), 5)

    def test_split_at_empty_rows(self) -> None:
        found = tables(extract(self.book(), xlsx_split_tables=True))
        self.assertEqual([grid(t) for t in found], [[["שם", "סכום"], ["א", "1"]], [["תאריך", "ערך", "הערה"], ["ב", "2", "3"]], [["סוף"]]])
        self.assertTrue(all("split_at_empty_rows" in t.flags for t in found))

    def test_a_merge_across_a_gap_keeps_its_rows_together(self) -> None:
        found = tables(extract(self.book(["A2:A5"]), xlsx_split_tables=True))
        self.assertEqual(len(found), 2)
        self.assertEqual(len(found[0].cells), 4)

    def test_off_by_default_is_byte_identical(self) -> None:
        self.assertEqual(extract(self.book()).to_json(), extract(self.book(), xlsx_split_tables=False).to_json())

    def test_a_sheet_without_a_gap_is_unchanged(self) -> None:
        book = Workbook(sheets=[Sheet("א", rows=[row(1, [c("A1", 1)]), row(2, [c("A2", 2)])])])
        self.assertEqual(extract(book).to_json(), extract(book, xlsx_split_tables=True).to_json())


class MergeAndHiddenTest(unittest.TestCase):
    def test_merged_cells_are_spans(self) -> None:
        book = Workbook(sheets=[Sheet("א", merges=["A1:C1", "A2:A3", "B2:C3"], rows=[
            row(1, [c("A1", inline="כותרת")]), row(2, [c("A2", inline="קבוצה"), c("B2", inline="גוש")]), row(3, [c("A3", inline="נסתר בתוך מיזוג")]), row(4, [c("A4", 1), c("B4", 2), c("C4", 3)]),
        ])])
        cells = [[(x.text, x.colspan, x.rowspan, x.flags) for x in r] for r in tables(extract(book))[0].cells]
        self.assertEqual(cells, [
            [("כותרת", 3, 1, [])],
            [("קבוצה", 1, 2, []), ("גוש", 2, 2, [])],
            [("", 1, 1, ["merged_above", "merged_cell_has_text"]), ("", 2, 1, ["merged_above"])],
            [("1", 1, 1, []), ("2", 1, 1, []), ("3", 1, 1, [])],
        ])

    def test_opt_in_keeps_empty_axes_inside_a_native_merge(self) -> None:
        book = Workbook(sheets=[Sheet("מדגם", merges=["B3:E5"], rows=[
            row(1, [c("A1", inline="פתיחה")]),
            row(3, [c("B3", inline="תא מאוחד")]),
            row(11, [c("J11", inline="נספח")]),
        ])])
        before = tables(extract(book))[0]
        after = tables(extract(book, xlsx_merge_spans=True))[0]
        self.assertEqual((before.cells[1][1].rowspan, before.cells[1][1].colspan), (1, 1))
        self.assertEqual((after.cells[1][1].rowspan, after.cells[1][1].colspan), (3, 4))
        self.assertEqual(len(after.cells), 5)
        self.assertEqual([sum(c.colspan for c in row) for row in after.cells], [6] * 5)
        self.assertEqual([row[1].flags for row in after.cells[2:4]], [["merged_above"]] * 2)
        self.assertEqual(after.cells[-1][-1].text, "נספח")
        self.assertEqual(after.flags, ["empty_rows_left_out", "empty_columns_left_out"])

    def test_merge_span_opt_in_leaves_unchanged_controls_byte_identical(self) -> None:
        control_rows = [row(2, [c("B2", inline="גוון")]), row(3, [c("C3", inline="סימון")])]
        for merges in ([], ["A1:B1"], ["B2:C2"], ["B2:D4", "C3:E5"], ["B2:XFD1048576"]):
            with self.subTest(merges=merges):
                # Compare against the same archive. Rebuilding can change ZIP timestamps and the document hash.
                source = Workbook(sheets=[Sheet("מדגם", rows=control_rows, merges=merges)]).build()
                before = extract(source)
                after = extract(source, xlsx_merge_spans=True)
                self.assertEqual((after.to_json(), after.markdown, after.text),
                                 (before.to_json(), before.markdown, before.text))

    def test_merge_span_opt_in_keeps_the_sheet_and_merge_budgets(self) -> None:
        source = Workbook(sheets=[Sheet("מדגם", merges=["B2:D4"], rows=[
            row(2, [c("B2", inline="גוון")]), row(8, [c("F8", inline="סיכום")]),
        ])]).build()
        for limit, cap in (("MAX_SHEET_CELLS", 15), ("MAX_MERGE_POSITIONS", 8), ("MAX_SPAN", 2)):
            with self.subTest(limit=limit), mock.patch.object(xlsx, limit, cap):
                self.assertEqual(extract(source, xlsx_merge_spans=True).to_json(), extract(source).to_json())

    def test_hidden_sheets_rows_and_columns_are_read_and_flagged(self) -> None:
        book = Workbook(sheets=[
            Sheet("גלוי", hidden_cols=[(2, 2)], rows=[row(1, [c("A1", 1), c("B1", 2), c("C1", 3)]), row(2, [c("A2", 4), c("B2", 5), c("C2", 6)], hidden=True)]),
            Sheet("סמוי", state="hidden", rows=[row(1, [c("A1", inline="סוד")])]),
            Sheet("סמוי מאוד", state="veryHidden", rows=[row(1, [c("A1", inline="סוד עמוק")])]),
        ])
        doc = extract(book)
        first, second, third = tables(doc)
        self.assertEqual(grid(first), [["1", "2", "3"], ["4", "5", "6"]])
        self.assertEqual(first.cells[0][1].flags, ["hidden_column"])
        self.assertEqual(first.cells[1][0].flags, ["hidden_row"])
        self.assertEqual(first.cells[1][1].flags, ["hidden_row", "hidden_column"])
        self.assertEqual(set(first.flags), {"hidden_rows_read", "hidden_columns_read"})
        self.assertEqual([grid(second), grid(third)], [[["סוד"]], [["סוד עמוק"]]])
        self.assertTrue(all("hidden_sheet" in t.flags for t in (second, third)))
        self.assertIn("hidden_sheets_read", doc.flags)


class AroundTheGridTest(unittest.TestCase):
    def test_comments_headers_footers_drawings_and_chart_sheets(self) -> None:
        book = Workbook(chart_sheets=["גרף"], sheets=[Sheet(
            "א", rows=[row(1, [c("A1", 1)])], comments={"A1": "לבדוק את הסכום"}, drawing=True,
            header="&L&\"Arial,Bold\"משרד האוצר&C&14מכרז 5/2026&R&D", footer="&Cעמוד &P מתוך &N",
        )])
        doc = extract(book)
        comments = [b for b in doc.blocks if b.role == "comment"]
        self.assertEqual([(b.text, b.note_id) for b in comments], [("לבדוק את הסכום", "א!A1")])
        self.assertEqual([b.text for b in doc.blocks if b.role == "header"], ["משרד האוצר  מכרז 5/2026"])
        self.assertEqual([b.text for b in doc.blocks if b.role == "footer"], ["עמוד  מתוך"])
        # A font colour (&K with RGB hex or a theme colour and tint) is a code, not text.
        coloured = Workbook(sheets=[Sheet("א", rows=[row(1, [c("A1", 1)])], header="&L&KFF0000סודי&R&K01+000דוח &KFFFFFF1234")])
        self.assertEqual([b.text for b in extract(coloured).blocks if b.role == "header"], ["סודי  דוח 1234"])
        self.assertEqual(sorted(u.reason for u in doc.unread), ["chart_not_read", "xlsx_drawing_not_read"])
        body, _, rest = doc.text.partition("--- Comments ---")
        self.assertNotIn("לבדוק", body)

    def test_a_sheet_beyond_the_cell_limit_is_cut_and_says_so(self) -> None:
        rows = [row(r, [c(f"A{r}", r), c(f"B{r}", r)]) for r in range(1, 21)]
        with mock.patch.object(xlsx, "MAX_SHEET_CELLS", 10):
            doc = extract(Workbook(sheets=[Sheet("א", rows=rows)]))
        self.assertEqual(len(tables(doc)[0].cells), 5)  # collection stops at the cap: no more is held in memory
        self.assertEqual([u.reason for u in doc.unread], ["sheet_truncated"])
        self.assertIn("30 cells from row 6 not read", doc.unread[0].detail)

    def test_hostile_merges_stay_bounded(self) -> None:
        import time

        identical = Workbook(sheets=[Sheet("א", rows=[row(1, [c("A1", inline="א")])], merges=["A1:XFD1048576"] * 2000)])
        start = time.monotonic()
        doc = extract(identical)
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(grid(tables(doc)[0]), [["א"]])
        cells = [c(f"{col}{r}", inline="x") for r in range(1, 101) for col in "ABCDEFGHIJ"]
        overlapping = [f"{a}{r}:{b}{r + 2}" for r in range(1, 99) for a, b in zip("ABCDEFGH", "CDEFGHIJ")] * 13  # 10,192 merges
        book = Workbook(sheets=[Sheet("א", rows=[row(r, cells[(r - 1) * 10 : r * 10]) for r in range(1, 101)], merges=overlapping)])
        start = time.monotonic()
        doc = extract(book)
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(sum(len(r) for r in tables(doc)[0].cells) > 0, True)
        self.assertIn("merges_not_applied", [u.reason for u in doc.unread])

    def test_merges_beyond_the_position_budget_are_read_unmerged(self) -> None:
        rows = [row(r, [c(f"A{r}", r), c(f"B{r}", r)]) for r in range(1, 21)]
        with mock.patch.object(xlsx, "MAX_MERGE_POSITIONS", 11):
            doc = extract(Workbook(sheets=[Sheet("א", rows=rows[:6], merges=["A1:B2", "A3:B6"])]))
        table = tables(doc)[0]
        self.assertEqual((table.cells[0][0].colspan, table.cells[0][0].rowspan), (2, 2))
        self.assertEqual(table.cells[2][0].rowspan, 1)  # 4 + 8 positions > 11: the second merge is over the budget
        self.assertEqual([u.reason for u in doc.unread], ["merges_not_applied"])


@unittest.skipUnless(os.environ.get("HEOCR_TEST_SOFFICE") and shutil.which("soffice"), "opt-in; needs LibreOffice")
class LibreOfficeXlsxTest(unittest.TestCase):
    """A synthetic workbook saved again by real LibreOffice reads back the same."""

    def test_libreoffice_roundtrip(self) -> None:
        book = Workbook(**{**STYLED.__dict__, "sheets": [Sheet("נתונים", merges=["A1:B1"], rows=[
            row(1, [c("A1", inline="כותרת ממוזגת")]), row(2, [c("A2", 0, t="s"), c("B2", 1, t="s")]),
            row(3, [c("A3", inline="עט"), c("B3", "1234.567", s=1)]), row(4, [c("A4", inline="תאריך"), c("B4", "46342", s=3)]),
        ])]})
        expected = grid(tables(extract(book))[0])
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "in" / "book.xlsx"
            source.parent.mkdir()
            source.write_bytes(book.build())
            subprocess.run(["soffice", f"-env:UserInstallation=file://{tmp}/profile", "--headless", "--convert-to", "xlsx", "--outdir", tmp, str(source)], check=True, capture_output=True, timeout=180)
            doc = heocr.extract(Path(tmp) / "book.xlsx")
        self.assertEqual(grid(tables(doc)[0]), expected)
        self.assertEqual(tables(doc)[0].direction, "rtl")


if __name__ == "__main__":
    unittest.main()


def _box(row_, col, *paragraphs: str) -> str:
    body = "".join(f"<a:p><a:r><a:t>{p}</a:t></a:r></a:p>" for p in paragraphs)
    return (f"<xdr:twoCellAnchor><xdr:from><xdr:col>{col}</xdr:col><xdr:row>{row_}</xdr:row></xdr:from>"
            f"<xdr:to><xdr:col>{col + 2}</xdr:col><xdr:row>{row_ + 2}</xdr:row></xdr:to>"
            f"<xdr:sp><xdr:txBody><a:bodyPr/>{body}</xdr:txBody></xdr:sp></xdr:twoCellAnchor>")


class DrawingTextTest(unittest.TestCase):
    def test_text_boxes_are_read_in_sheet_order_and_pictures_stay_unread(self) -> None:
        picture = "<xdr:twoCellAnchor><xdr:from><xdr:col>0</xdr:col><xdr:row>0</xdr:row></xdr:from><xdr:pic/></xdr:twoCellAnchor>"
        group = ('<xdr:twoCellAnchor><xdr:from><xdr:col>1</xdr:col><xdr:row>5</xdr:row></xdr:from><xdr:grpSp>'
                 '<xdr:sp><xdr:txBody><a:p><a:r><a:t>בתוך קבוצה</a:t></a:r></a:p></xdr:txBody></xdr:sp></xdr:grpSp></xdr:twoCellAnchor>')
        doc = extract(Workbook(sheets=[Sheet(
            "א", rows=[row(1, [c("A1", 1)])], drawing=True,
            drawing_xml=_box(20, 1, "הערה תחתונה") + picture + _box(2, 3, "כותרת עליונה", "שורה שנייה") + group,
        )]))
        boxes = [b for b in doc.blocks if "from_drawing" in b.flags]
        self.assertEqual([b.text for b in boxes], ["כותרת עליונה\nשורה שנייה", "בתוך קבוצה", "הערה תחתונה"])
        self.assertTrue(all(b.role == "textbox" and b.direction == "rtl" for b in boxes))
        self.assertEqual([u.reason for u in doc.unread], ["xlsx_drawing_not_read"])
        self.assertIn("1 drawings", doc.unread[0].detail)

    def test_anchors_inside_alternate_content_are_read_or_recorded(self) -> None:
        # Excel wraps whole anchors in mc:AlternateContent for newer features: form controls (a14), chartex charts (cx1).
        wrap = ('<mc:AlternateContent xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">'
                '<mc:Choice Requires="{}">{}</mc:Choice><mc:Fallback/></mc:AlternateContent>').format
        chartex = ('<xdr:twoCellAnchor><xdr:from><xdr:col>4</xdr:col><xdr:row>8</xdr:row></xdr:from><xdr:graphicFrame macro="">'
                   '<a:graphic><a:graphicData><cx:chart xmlns:cx="http://schemas.microsoft.com/office/drawing/2014/chartex" r:id="rIdX"/>'
                   '</a:graphicData></a:graphic></xdr:graphicFrame></xdr:twoCellAnchor>')
        doc = extract(Workbook(sheets=[Sheet(
            "א", rows=[row(1, [c("A1", 1)])], drawing=True, drawing_xml=wrap("a14", _box(2, 1, "תווית בדויה")) + wrap("cx1", chartex),
        )]))
        self.assertEqual([b.text for b in doc.blocks if "from_drawing" in b.flags], ["תווית בדויה"])
        self.assertEqual([u.reason for u in doc.unread], ["xlsx_drawing_not_read"])
        self.assertIn("1 drawings", doc.unread[0].detail)

    def test_only_text_boxes_leave_nothing_unread(self) -> None:
        doc = extract(Workbook(sheets=[Sheet("א", rows=[row(1, [c("A1", 1)])], drawing=True, drawing_xml=_box(2, 1, "תיבה"))]))
        self.assertEqual(doc.unread, [])

    def test_a_sheet_whose_only_text_is_a_text_box_is_not_flagged_without_text(self) -> None:
        doc = extract(Workbook(sheets=[Sheet("א", drawing=True, drawing_xml=_box(2, 1, "הודעה בדויה"))]))
        self.assertEqual([b.text for b in doc.blocks if "from_drawing" in b.flags], ["הודעה בדויה"])
        self.assertNotIn("no_text", doc.flags)

    def test_chart_titles_are_read_and_the_chart_data_stays_with_the_cells(self) -> None:
        chart = ('<xdr:twoCellAnchor><xdr:from><xdr:col>4</xdr:col><xdr:row>1</xdr:row></xdr:from><xdr:graphicFrame macro="">'
                 '<a:graphic><a:graphicData><c:chart r:id="rIdG"/></a:graphicData></a:graphic></xdr:graphicFrame></xdr:twoCellAnchor>')
        doc = extract(Workbook(sheets=[Sheet(
            "א", rows=[row(1, [c("A1", 1)])], drawing=True, drawing_xml=chart,
            chart_xml=chart_space("הכנסות לפי רבעון", ["א", "ב"], {"סכום": ["1", "2"]}, axis="רבעון"),
        )]))
        charts = [b for b in doc.blocks if "from_chart" in b.flags]
        self.assertEqual([b.text for b in charts], ["הכנסות לפי רבעון", "רבעון"])
        self.assertEqual(doc.unread, [])

    def test_a_chart_sheet_gives_its_titles_and_its_own_table(self) -> None:
        doc = extract(Workbook(chart_sheets=["גרף"], chart_sheet_charts={"גרף": chart_space("מגמה שנתית", ["2024", "2025"], {"סכום": ["7", "9"]})}))
        self.assertEqual([b.text for b in doc.blocks if b.kind == "heading"], ["גרף"])
        self.assertEqual([b.text for b in doc.blocks if "from_chart" in b.flags and b.kind == "text"], ["מגמה שנתית"])
        table = next(b for b in doc.blocks if "from_chart" in b.flags and b.kind == "table")
        self.assertEqual(grid(table), [["", "סכום"], ["2024", "7"], ["2025", "9"]])
        self.assertEqual(doc.unread, [])

    def test_the_drawing_text_of_hidden_sheets_is_flagged_hidden(self) -> None:
        chart = chart_space("גרף מוסתר בדוי", ["2024"], {"סכום": ["7"]})
        doc = extract(Workbook(
            sheets=[Sheet("נסתר", state="hidden", rows=[row(1, [c("A1", 1)])], drawing=True, drawing_xml=_box(2, 1, "תיבה בדויה"))],
            chart_sheets=["גרף"], chart_sheet_charts={"גרף": chart}, chart_sheet_states={"גרף": "hidden"},
        ))
        drawn = [b for b in doc.blocks if {"from_drawing", "from_chart"} & set(b.flags)]
        self.assertEqual(len(drawn), 3)  # the text box, the chart title and the chart's table
        self.assertEqual([b.text for b in doc.blocks if b.kind == "heading"], ["נסתר", "גרף"])
        self.assertTrue(all("hidden_sheet" in b.flags for b in drawn + [b for b in doc.blocks if b.kind == "heading"]))
        self.assertIn("hidden_sheets_read", doc.flags)
