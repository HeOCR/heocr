import io
import unittest
import zipfile

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf

XS = (100, 225, 350, 475)
HEADER = ("כמות", "קטגוריה", "פריט")


def fragment(y, rows, extra=(), header=HEADER):
    ys = [y - 30 * i for i in range(len(rows) + 2)]
    rules = [(XS[c], y, XS[c + 1], y) for y in ys for c in range(3)]
    rules += [(x, a, x, b) for x in XS for a, b in zip(ys, ys[1:])]
    lines = [TextLine(text, XS[c + 1] - 8, ys[r] - 20)
             for r, row in enumerate([header, *rows]) for c, text in enumerate(row)]
    return PdfPage(lines=lines + list(extra), rules=rules)


def form_part(y, rows, extra=(), xs=XS):
    """A question / answer / comment table with no header row, its top rule at ``y`` (from the bottom)."""
    ys = [y - 30 * i for i in range(len(rows) + 1)]
    rules = [(xs[c], y, xs[c + 1], y) for y in ys for c in range(3)]
    rules += [(x, a, x, b) for x in xs for a, b in zip(ys, ys[1:])]
    lines = [TextLine(text, xs[c + 1] - 8, ys[r] - 20) for r, row in enumerate(rows) for c, text in enumerate(row) if text]
    return PdfPage(lines=lines + list(extra), rules=rules)


# Left to right: comment, answer, question (RTL: the question is the rightmost cell).
FIRST = [("", "כן", "קיים ציוד תקין"), ("נדרש מעקב", "לא", "האם בוצעה בדיקה"), ("", "12", "פריטים שנבדקו"), ("", "", "פירוט הבדיקה")]
SECOND = [("נבדק במחסן", "0", "פריטים חסרים"), ("", "כן", "נדרש ציוד נוסף")]


def sample():
    return make_pdf([
        fragment(150, [("2", "אור", "סגול"), ("9", "צל", "ירוק")]),
        fragment(803, [("4", "צל", "צהוב"), ("7", "אור", "אדום")]),
    ])


class TableContinuationsTest(unittest.TestCase):
    def test_api_preserves_physical_tables_and_joins_both_exports(self):
        data = sample()
        base = heocr.extract(data, ocr=False)
        joined = heocr.extract(data, ocr=False, join_tables=True)
        self.assertEqual(len(base.tables_csv()), 2)
        self.assertEqual(joined.text, base.text)
        blocks = [b for b in joined.blocks if b.kind == "table"]
        self.assertEqual([b.checks["table_continuation"]["part"] for b in blocks], [0, 1])
        (csv,) = joined.tables_csv()
        self.assertEqual(csv.splitlines(), ["פריט,קטגוריה,כמות", "סגול,אור,2", "ירוק,צל,9", "צהוב,צל,4", "אדום,אור,7"])
        self.assertEqual(heocr.validate(joined.to_dict()), [])
        with zipfile.ZipFile(io.BytesIO(joined.to_xlsx())) as file:
            self.assertNotIn("xl/worksheets/sheet2.xml", file.namelist())
            self.assertEqual(file.read("xl/worksheets/sheet1.xml").decode().count("קטגוריה"), 1)

    def test_headings_between_fragments_or_conflicting_headers_abstain(self):
        first = fragment(150, [("2", "אור", "סגול"), ("9", "צל", "ירוק")])
        variants = (
            fragment(710, [("4", "צל", "צהוב")], extra=[TextLine("טבלה אחרת", 450, 767)]),
            fragment(803, [("4", "צל", "צהוב")], header=("מחיר", "קטגוריה", "פריט")),
        )
        for next_page in variants:
            with self.subTest():
                doc = heocr.extract(make_pdf([first, next_page]), ocr=False, join_tables=True)
                self.assertTrue(all("table_continuation" not in b.flags for b in doc.blocks))
                self.assertEqual(len(doc.tables_csv()), 2)


class HeaderlessContinuationTest(unittest.TestCase):
    """A form table that runs on to the next page without repeating a header (an outside retest's inspection forms)."""

    def joined(self, *pages):
        return heocr.extract(make_pdf(list(pages)), ocr=False, join_tables=True)

    def links(self, doc):
        return [(b.checks or {}).get("table_continuation") for b in doc.blocks if b.kind == "table"]

    def test_the_same_columns_at_the_page_edges_join_without_a_header(self):
        doc = self.joined(form_part(150, FIRST), form_part(803, SECOND))
        self.assertEqual(self.links(doc), [
            {"group": "table-p1", "part": 0, "repeated_header_rows": 0},
            {"group": "table-p1", "part": 1, "repeated_header_rows": 0, "basis": "columns"},
        ])
        (csv,) = doc.tables_csv()
        rows = csv.splitlines()
        self.assertEqual(len(rows), 6)  # no row dropped as a header
        self.assertEqual(rows[3], "פירוט הבדיקה,,")  # the row with no answer stays, its answer empty
        self.assertEqual(rows[4], "פריטים חסרים,0,נבדק במחסן")  # a printed 0 stays a value
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_heading_below_the_table_on_the_next_page_does_not_stop_the_join(self):
        doc = self.joined(form_part(150, FIRST), form_part(803, SECOND, extra=[TextLine("בדיקה תקופתית", 470, 700)]))
        self.assertEqual(self.links(doc)[1]["basis"], "columns")

    def test_parts_that_are_not_one_table_abstain(self):
        variants = {
            "a heading above the next part": form_part(760, SECOND, extra=[TextLine("נושא חדש", 470, 800)]),
            "other columns": form_part(803, SECOND, xs=(100, 260, 350, 475)),
            "a first row that is a header of its own": form_part(803, [("הערה", "תשובה", "שאלה"), *SECOND]),
        }
        for name, next_page in variants.items():
            with self.subTest(name):
                doc = self.joined(form_part(150, FIRST), next_page)
                self.assertEqual(self.links(doc), [None, None])
                self.assertEqual(len(doc.tables_csv()), 2)

    def test_a_repeated_header_is_still_joined_by_its_header(self):
        doc = heocr.extract(sample(), ocr=False, join_tables=True)
        self.assertEqual([link["repeated_header_rows"] for link in self.links(doc)], [0, 1])
        self.assertEqual(self.links(doc)[1]["basis"], "header")
