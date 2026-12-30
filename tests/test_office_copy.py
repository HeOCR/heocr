"""Copy views of invented Office files."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import heocr
from heocr.cli import main
from tests.synth.docx import Docx, table
from tests.synth.xlsx import Sheet, Workbook, c, row
from tests.test_xlsx import _box


class ExcelVisibilityTest(unittest.TestCase):
    def book(self):
        return Workbook(sheets=[
            Sheet("Visible!", hidden_cols=[(2, 2), (2, 3)], rows=[
                row(1, [c("A1", inline="keep"), c("B1", inline="private-column"), c("D1", 42)]),
                row(2, [c("A2", inline="private-row"), c("B2", inline="intersection")], hidden=True),
            ], comments={"A1": "public", "C9": "private-blank", "A2": "private-note"}),
            Sheet("private-sheet", state="veryHidden", rows=[row(1, [c("A1", inline="private-cell")])],
                  comments={"A1": "private-comment"}, header="private-top", footer="private-bottom",
                  drawing=True, drawing_xml=_box(1, 1, "private-shape")),
            Sheet("Last", rows=[row(1, [c("A1", inline="after")])]),
        ], chart_sheets=["private-chart"], chart_sheet_states={"private-chart": "hidden"}).build()

    def test_both_views_report_visibility_and_only_filter_on_request(self):
        book = self.book()
        default = heocr.extract(book)
        filtered = heocr.extract(book, xlsx_visible_only=True)
        for view in (default.text, default.markdown):
            self.assertIn("private-sheet (גיליון מוסתר / Hidden sheet)", view)
            self.assertIn("private-chart (גיליון מוסתר / Hidden sheet)", view)
            self.assertEqual(view.count("Hidden rows 1, עמודות מוסתרות / Hidden columns 1"), 1)
            for token in ("private-column", "private-row", "intersection", "private-cell", "private-top",
                          "private-bottom", "private-shape", "private-blank", "private-comment"):
                self.assertIn(token, view)
        for view in (filtered.text, filtered.markdown):
            self.assertNotIn("private-", view)
            self.assertNotIn("intersection", view)
            self.assertIn("keep | 42", view)
            self.assertIn("after", view)
            self.assertIn("public", view)
            self.assertIn("Omitted — שורות מוסתרות / Hidden rows 1, עמודות מוסתרות / Hidden columns 1, ערכים / Values 3", view)
            self.assertIn("Hidden sheets omitted 2, ערכים / Values 1", view)
            self.assertIn("Hidden comments omitted 3", view)
        self.assertEqual(default.to_json(), filtered.to_json())
        self.assertEqual(default.tables_csv(), filtered.tables_csv())
        self.assertIn("private-cell", filtered.to_json())

    def test_merge_covered_axes_and_hidden_anchor(self):
        book = Workbook(sheets=[Sheet("Sheet", rows=[
            row(1, [c("A1", inline="left"), c("D1", inline="right")]),
            row(2, [], hidden=True),
            row(3, [c("A3", inline="start"), c("B3", inline="secret"), c("D3", inline="end")]),
        ], merges=["A1:C2", "B3:C3"], hidden_cols=[(2, 2)])]).build()
        doc = heocr.extract(book, xlsx_merge_spans=True, xlsx_visible_only=True)
        for view in (doc.text, doc.markdown):
            self.assertIn("Hidden rows 1, עמודות מוסתרות / Hidden columns 1", view)
            self.assertIn("left |  | right", view)
            self.assertIn("start |  | end", view)
            self.assertNotIn("secret", view)

    def test_all_hidden_table_does_not_hide_the_next_table(self):
        book = Workbook(sheets=[Sheet("Sheet", rows=[
            row(1, [c("B1", inline="secret")], hidden=True), row(4, [c("D4", inline="shown")]),
        ])]).build()
        doc = heocr.extract(book, xlsx_split_tables=True, xlsx_visible_only=True)
        for view in (doc.text, doc.markdown):
            self.assertIn("shown", view)
            self.assertNotIn("secret", view)
            self.assertEqual(view.count("Omitted"), 1)

    def test_cli_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "book.xlsx"
            path.write_bytes(self.book())
            dest = path.with_suffix(".md")
            with redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(main([str(path), "--xlsx-visible-only", "-f", "markdown", "-o", str(dest)]), 0)
            self.assertIn("chart_not_read", errors.getvalue())
            self.assertNotIn("private-", errors.getvalue())
            text = dest.read_text(encoding="utf-8")
            self.assertNotIn("private-", text)
            self.assertIn("Hidden sheets omitted", text)


class ExcelCommentTest(unittest.TestCase):
    def test_comments_keep_their_sheet_and_cell_in_both_views(self):
        book = Workbook(sheets=[
            Sheet("א", rows=[row(1, [c("A1", 1)])], comments={"A1": "בדיקה"}),
            Sheet("two`s", rows=[row(1, [c("A1", 2)])], comments={"A1": "again", "C9": "empty"}),
        ])
        doc = heocr.extract(book.build())
        self.assertIn("[א!A1] בדיקה", doc.text)
        body, comments = doc.markdown.split("**Comments**")
        self.assertNotIn("!A1", body)
        self.assertIn("`[א!A1]` בדיקה", comments)
        self.assertIn("``[two`s!A1]`` again", comments)
        self.assertIn("``[two`s!C9]`` empty", comments)
        self.assertEqual(1, comments.count("בדיקה"))


class PlainColumnsTest(unittest.TestCase):
    def test_word_spans_only_add_fields_before_a_later_value(self):
        doc = heocr.extract(Docx(body=[table([
            [("title", {"span": 5})],
            [("first", {"span": 2}), "", ("last", {"span": 2})],
            [("end", {"span": 4}), ""],
        ])]).build())
        self.assertEqual(doc.text.splitlines(), ["title", "first |  |  | last", "end | "])

    def test_excel_vertical_continuation_keeps_the_full_width(self):
        doc = heocr.extract(Workbook(sheets=[Sheet("Sheet", merges=["A1:B2"], rows=[
            row(1, [c("A1", inline="wide"), c("C1", 12)]),
            row(2, [c("C2", 23)]),
            row(3, [c("A3", 1), c("B3", 2), c("C3", 3)]),
        ])]).build())
        self.assertEqual(doc.text.splitlines()[1:], ["wide |  | 12", " |  | 23", "1 | 2 | 3"])
