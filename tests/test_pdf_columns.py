"""D3c: unruled tables, running text in columns, short side-by-side rows, and rows that continue a ruled table."""

import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, lines_block, make_pdf

WORDS = ["מכרז", "הצעה", "ספק", "שירות", "חוזה", "תנאי", "מסמך", "ועדה", "משרד", "מועד"]


def sentence(tag: str, n: int, chars: int = 32) -> str:
    """A line of about ``chars`` characters that starts with a recognisable tag."""
    words = [tag, str(n)]
    k = n
    while len(" ".join(words)) < chars:
        words.append(WORDS[k % len(WORDS)])
        k += 3
    return " ".join(words)[:chars].rstrip()


def extract(lines, rules=()):
    return heocr.extract(make_pdf([PdfPage(lines=list(lines), rules=list(rules))]), ocr=False)


def tables_of(doc):
    return [b for b in doc.blocks if b.kind == "table"]


FULL = 76  # characters of a full-width line (about 456 pt): it crosses every gutter


class UnruledTableTest(unittest.TestCase):
    def test_aligned_short_entries_are_an_unruled_table(self) -> None:
        rows = [["שם", "תפקיד", "טלפון"], ["ספק א", "מנהל", "5550"], ["ספק ב", "עובד", "5551"], ["ספק ג", "יועץ", "5552"]]
        lines = lines_block([sentence("פתיחה", 1, FULL)], top=760)
        for r, row in enumerate(rows):
            for c, text in enumerate(row):  # logical order: the first cell is the rightmost
                lines.append(TextLine(text, 545 - c * 150, 700 - r * 24))
        lines += lines_block([sentence("סיום", 2, FULL)], top=560)
        doc = extract(lines)
        (table,) = tables_of(doc)
        self.assertIn("unruled_table", table.flags)
        self.assertEqual([[c.text for c in row] for row in table.cells], rows)
        page = doc.pages[0]
        self.assertNotIn("reading_order_unresolved_columns", page.flags)
        self.assertIn("unruled_tables", page.flags)
        cov = page.coverage
        self.assertEqual(cov["chars_in_tables"] + cov["chars_in_lines"], cov["chars_read"])
        self.assertNotIn("coverage_mismatch", page.flags)
        kinds = [b.kind for b in doc.blocks]
        self.assertEqual(kinds, ["text", "table", "text"])
        self.assertEqual(heocr.validate(doc.to_dict()), [])


class CompactBorderlessTableTest(unittest.TestCase):
    rows = [
        ("מספר פרח", "תיאור", "מחיר"),
        ("8.2", "צבע ורוד", "29"),
        ("7.1", "פרח כתום", "71"),
        ("3.6", "זר סגול", "48"),
        ("1.6", "עלה חום", "16"),
    ]

    @staticmethod
    def lines(rows, spacing):
        return [TextLine(text, 538 - col * spacing, 670 - row * 21, size=11)
                for row, values in enumerate(rows) for col, text in enumerate(values)]

    def test_recovers_compact_and_wide_rtl_grids(self):
        for spacing in (60, 85):
            with self.subTest(spacing=spacing):
                doc = extract(self.lines(self.rows, spacing))
                table, = tables_of(doc)
                self.assertEqual([[c.text for c in row] for row in table.cells], [list(r) for r in self.rows])
                self.assertEqual(table.direction, "rtl")
                self.assertFalse(doc.pages[0].coverage["selection_safe"])
                self.assertEqual(doc.pages[0].coverage["chars_total"], doc.pages[0].coverage["chars_read"])
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_tight_rows_need_two_numeric_lanes(self):
        rows = [self.rows[0], *[(number, desc, color) for (number, desc, _), color
                              in zip(self.rows[1:], ("אדום", "צהוב", "שחור", "כחול"))]]
        doc = extract(self.lines(rows, 60))
        self.assertEqual(tables_of(doc), [])
        for row in rows:
            for text in row:
                self.assertIn(text, doc.text)


class ColumnFlowTest(unittest.TestCase):
    def test_two_columns_of_running_text_read_right_column_first(self) -> None:
        lines = lines_block([sentence("כותרת", 0, FULL)], top=780)
        for n in range(8):
            y = 740 - n * 16
            lines.append(TextLine(sentence("ימין", n), 545, y))
            lines.append(TextLine(sentence("שמאל", n), 285, y))
        lines += lines_block([sentence("סוף", 9, FULL)], top=580)
        doc = extract(lines)
        text = doc.text
        right = [text.index(sentence("ימין", n)) for n in range(8)]
        left = [text.index(sentence("שמאל", n)) for n in range(8)]
        self.assertEqual(right, sorted(right))
        self.assertEqual(left, sorted(left))
        self.assertLess(right[-1], left[0])  # the whole right column comes first
        self.assertLess(text.index(sentence("כותרת", 0, FULL)), right[0])
        self.assertLess(left[-1], text.index(sentence("סוף", 9, FULL)))
        page = doc.pages[0]
        self.assertNotIn("reading_order_unresolved_columns", page.flags)
        self.assertIn("reading_order_column_major_unverified", page.flags)
        self.assertFalse(page.coverage["selection_safe"])
        self.assertEqual(tables_of(doc), [])


class SideBySideRowsTest(unittest.TestCase):
    def test_one_signature_row_between_paragraphs_is_read_row_by_row(self) -> None:
        lines = lines_block([sentence("לפני", 1, FULL)], top=700)
        lines += [TextLine("חתימה: ________", 545, 660), TextLine("תאריך: ________", 200, 660)]
        lines += lines_block([sentence("אחרי", 2, FULL)], top=620)
        doc = extract(lines)
        text = doc.text
        self.assertLess(text.index("חתימה"), text.index("תאריך"))
        page = doc.pages[0]
        self.assertNotIn("reading_order_unresolved_columns", page.flags)
        self.assertIn("reading_order_row_major_unverified", page.flags)
        self.assertEqual(tables_of(doc), [])

    def test_a_neighbouring_line_inside_one_band_leaves_the_rows_unresolved(self) -> None:
        # The short line under the right piece could continue it, or follow both: not decided.
        lines = lines_block([sentence("לפני", 1, FULL)], top=700)
        lines += [TextLine("פריט ראשון", 545, 660), TextLine("פריט שני", 200, 660)]
        lines += [TextLine("המשך הפריט", 545, 644)]
        lines += lines_block([sentence("אחרי", 2, FULL)], top=600)
        doc = extract(lines)
        self.assertIn("reading_order_unresolved_columns", doc.pages[0].flags)
        self.assertIn("המשך הפריט", doc.text)

    def test_a_heading_above_a_signature_block_does_not_hold_it_back(self) -> None:
        # The most common case on dev: a heading (or a paragraph's last line) just above a row of
        # signature labels and a row of blanks. It is not lined up with any label, and it sits
        # further from the rows than they are from each other: it cannot be a column's line.
        lines = lines_block([sentence("לפני", 1, FULL)], top=720)
        lines += [TextLine("חתימת המציע:", 330, 684)]
        labels = [("תאריך", 545), ("שם החותם", 380), ("חתימה וחותמת", 200)]
        lines += [TextLine(text, x, 660) for text, x in labels]
        lines += [TextLine("ריק", 530, 646), TextLine("ריק", 365, 646)]
        lines += lines_block([sentence("אחרי", 2, FULL)], top=600)
        doc = extract(lines)
        page = doc.pages[0]
        self.assertNotIn("reading_order_unresolved_columns", page.flags)
        text = doc.text
        self.assertLess(text.index("חתימת המציע"), text.index("תאריך"))
        self.assertLess(text.index("תאריך"), text.index("שם החותם"))

    def test_a_line_lined_up_with_a_band_but_far_off_does_not_hold_it_back(self) -> None:
        lines = lines_block([sentence("לפני", 1, FULL)], top=720)
        lines += [TextLine("פריט ראשון", 545, 660), TextLine("פריט שני", 200, 660)]
        lines += [TextLine("המשך הפריט", 545, 660 - 26)]  # lined up, but twice as far as a line spacing (still within NEAR)
        lines += lines_block([sentence("אחרי", 2, FULL)], top=600)
        doc = extract(lines)
        self.assertNotIn("reading_order_unresolved_columns", doc.pages[0].flags)

    def test_prose_beside_a_list_is_not_a_table(self) -> None:
        # Running text in the right band, a bulleted list in the left: columns of text, not
        # records. Their order is not known, so the run stays flagged and is never selection-safe.
        prose = [sentence("פסקה", n, 40) + "," for n in range(1, 9)]
        items = [f"• פריט {n}" for n in range(1, 9)]
        lines = lines_block([sentence("לפני", 1, FULL)], top=760)
        for n, (text, item) in enumerate(zip(prose, items)):
            lines += [TextLine(text, 545, 720 - n * 16), TextLine(item, 230, 720 - n * 16)]
        lines += lines_block([sentence("אחרי", 2, FULL)], top=560)
        doc = extract(lines)
        self.assertEqual(tables_of(doc), [])
        page = doc.pages[0]
        self.assertIn("reading_order_unresolved_columns", page.flags)
        self.assertFalse(page.coverage["selection_safe"])
        for text in prose + items:
            self.assertIn(text, doc.text)

    def test_long_entries_beside_page_numbers_stay_a_table(self) -> None:
        # A table of contents: long entries, but the other band holds one number per row.
        entries = [sentence("נספח", n, 40) for n in range(1, 7)]
        lines = lines_block([sentence("לפני", 1, FULL)], top=760)
        for n, text in enumerate(entries):
            lines += [TextLine(text, 545, 720 - n * 16), TextLine(str(90 + n), 120, 720 - n * 16)]
        lines += lines_block([sentence("אחרי", 2, FULL)], top=600)
        (table,) = tables_of(extract(lines))
        self.assertEqual([row[1].text for row in table.cells], [str(90 + n) for n in range(6)])

    def test_a_row_across_the_columns_does_not_unsettle_the_rows_around_it(self) -> None:
        # Four-column rows, then a row whose long piece crosses the inner columns, then four-column
        # rows again. Before, the run took the long row in, kept one gutter, and the four-piece rows
        # had two pieces in a band: unresolved. Now the long row ends the run.
        header = [("ציון", 545), ("0.63", 440), ("0.52", 334), ("27%", 236)]
        lines = lines_block([sentence("לפני", 1, FULL)], top=760)
        for r in range(3):
            lines += [TextLine(text, x, 720 - r * 16) for text, x in header]
        lines += [TextLine("סיווג", 545, 672), TextLine("שורה ארוכה שחוצה את העמודות הפנימיות", 460, 672)]
        for r in range(3):
            lines += [TextLine(text, x, 656 - r * 16) for text, x in header]
        lines += lines_block([sentence("אחרי", 2, FULL)], top=580)
        doc = extract(lines)
        self.assertNotIn("reading_order_unresolved_columns", doc.pages[0].flags)
        self.assertEqual(len(tables_of(doc)), 2)
        self.assertFalse(doc.pages[0].coverage["selection_safe"])  # unruled tables are inferred, never selection-safe
        self.assertIn("שורה ארוכה שחוצה את העמודות הפנימיות", doc.text)

    def test_labels_scattered_over_a_chart_are_not_a_table(self) -> None:
        lines = lines_block([sentence("לפני", 1, FULL)], top=760)
        spots = [(545, 720, "שנות ניסיון"), (330, 720, "ניסיון בליווי"), (200, 704, "36%"), (500, 688, "39%"), (330, 672, "32%"), (120, 656, "13%")]
        lines += [TextLine(text, x, y) for x, y, text in spots]
        lines += lines_block([sentence("אחרי", 2, FULL)], top=600)
        doc = extract(lines)
        self.assertEqual(tables_of(doc), [])
        for _, _, text in spots:
            self.assertIn(text, doc.text)

    def test_labels_in_the_margin_keep_their_paragraphs(self) -> None:
        # A hanging-indent list: "1." at the right, its paragraph indented beside it.
        def para(n: int, k: int) -> str:
            return " ".join(["סעיף" + "אבג"[n - 1] + "אבג"[k]] + [WORDS[(n + k + j) % len(WORDS)] for j in range(8)])

        lines = []
        y = 740
        for n in range(1, 4):
            lines.append(TextLine(f"{n}.", 545, y))
            for k in range(3):
                lines.append(TextLine(para(n, k), 490, y))
                y -= 16
            y -= 8
        doc = extract(lines)
        self.assertEqual(tables_of(doc), [])
        text = doc.text
        for n in range(1, 4):
            self.assertLess(text.index(f"{n}."), text.index(para(n, 0)))
            self.assertLess(text.index(para(n, 0)), text.index(para(n, 2)))
            if n < 3:
                self.assertLess(text.index(para(n, 2)), text.index(f"{n + 1}."))
        page = doc.pages[0]
        self.assertNotIn("reading_order_unresolved_columns", page.flags)
        self.assertIn("reading_order_row_major_unverified", page.flags)


XS = [100.0, 215.0, 330.0, 445.0, 545.0]


def ruled_rows(top: float, count: int, height: float = 30.0):
    ys = [top - k * height for k in range(count + 1)]
    rules = [(XS[0], y, XS[-1], y) for y in ys] + [(x, ys[0], x, ys[-1]) for x in XS]
    return rules, ys


class RuledTableContinuedTest(unittest.TestCase):
    def test_a_row_without_borders_joins_the_ruled_tables_around_it(self) -> None:
        upper, ys1 = ruled_rows(700, 2)
        lower, ys2 = ruled_rows(612, 2)
        visual = [["סכום", "תאריך", "תפקיד", "שם"]]  # one row per entry, in logical order below
        logical = [["שם", "תפקיד", "תאריך", "סכום"], ["ספק א", "מנהל", "1.1", "100"], ["ספק ב", "עובד", "2.1", "200"], ["ספק ג", "יועץ", "3.1", "300"], ["ספק ד", "רכז", "4.1", "400"]]
        del visual
        baselines = [ys1[0] - 20, ys1[1] - 20, ys1[2] - 16, ys2[0] - 20, ys2[1] - 20]
        lines = lines_block([sentence("לפני", 1, FULL)], top=760)
        for row, y in zip(logical, baselines):
            for c, text in enumerate(row):  # the first cell is the rightmost column
                lines.append(TextLine(text, XS[4 - c] - 8, y))
        lines += lines_block([sentence("אחרי", 2, FULL)], top=520)
        doc = extract(lines, upper + lower)
        (table,) = tables_of(doc)
        self.assertIn("ruled_table", table.flags)
        self.assertIn("table_rows_unruled", table.flags)
        self.assertEqual([[c.text for c in row] for row in table.cells], logical)
        page = doc.pages[0]
        self.assertNotIn("reading_order_unresolved_columns", page.flags)
        cov = page.coverage
        self.assertEqual(cov["chars_in_tables"] + cov["chars_in_lines"], cov["chars_read"])
        self.assertEqual(cov["chars_read"], cov["chars_total"])
        self.assertNotIn("coverage_mismatch", page.flags)

    def test_a_continuing_row_may_span_columns(self) -> None:
        upper, ys1 = ruled_rows(700, 2)
        lower, ys2 = ruled_rows(612, 1)
        lines = [TextLine(t, XS[4 - c] - 8, ys1[r] - 20) for r, row in enumerate([["שם", "תפקיד", "תאריך", "סכום"], ["ספק א", "מנהל", "1.1", "100"]]) for c, t in enumerate(row)]
        lines += [TextLine("ספק ב", XS[4] - 8, ys1[2] - 16), TextLine("הערה ארוכה על פני שני טורים", XS[3] - 8, ys1[2] - 16), TextLine("200", XS[1] - 8, ys1[2] - 16)]
        lines += [TextLine(t, XS[4 - c] - 8, ys2[0] - 20) for c, t in enumerate(["ספק ג", "יועץ", "3.1", "300"])]
        doc = extract(lines, upper + lower)
        (table,) = tables_of(doc)
        shape = [[(c.text, c.colspan) for c in row] for row in table.cells]
        self.assertEqual(shape[2], [("ספק ב", 1), ("הערה ארוכה על פני שני טורים", 2), ("200", 1)])
        self.assertTrue(all(sum(c.colspan for c in row) == 4 for row in table.cells))
        self.assertEqual(len(table.cells), 4)


    def test_a_line_that_starts_a_little_over_its_left_rule_stays_in_its_column(self) -> None:
        """Right-aligned text that fills its cell may start a point or two left of the rule, as a line may end a point or
        two past one: it is that cell's, not a cell spanning the column beside it."""
        from heocr.pdf.columns import _Row, _fits, _ruled_rows
        from heocr.pdf.lines import Atom, BuiltLine
        from heocr.pdf.tables import CellRepairs

        def line(x0, x1, text, y=100.0):
            w = (x1 - x0) / len(text)
            return BuiltLine(text, [x0, y, x1, y + 10], "rtl", [Atom(ch, x0 + i * w, y, x0 + (i + 1) * w, y + 10, 10, i) for i, ch in enumerate(text)])

        xs = [0.0, 100.0, 200.0, 300.0]
        for start in (198.0, 200.0, 203.0):
            with self.subTest(start=start):
                self.assertEqual(_fits(_Row([line(10, 90, "אבג"), line(start, 290, "דהו")]), xs), [(0, 0), (2, 2)])
        self.assertEqual(_fits(_Row([line(10, 102, "אבג")]), xs), [(0, 0)])  # past the rule on the right, as before
        self.assertEqual(_fits(_Row([line(10, 190, "אבג")]), xs), [(0, 1)])  # a cell over two columns
        cells = _ruled_rows([_Row([line(10, 90, "אבג"), line(99, 190, "דהו")])], xs[:3], True, 10.0, CellRepairs())
        self.assertEqual([c.colspan for c in cells[0]], [1, 1])  # two cells, not one over both columns

if __name__ == "__main__":
    unittest.main()
