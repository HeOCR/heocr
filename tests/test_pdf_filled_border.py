"""Tables whose outer border is a filled shape, as browsers draw rounded and mixed borders (invented text)."""

import unittest

import heocr
from heocr.pdf.tables import Rule, _filled_border
from tests.synth.pdf import PdfPage, TextLine, make_pdf

ROWS = [("פריט", "כמות", "מחיר"), ("עיפרון מומצא", "12", "3.50"), ("סרגל מומצא", "7", "4.90"), ("מחק מומצא", "30", "2.10")]
X0, X1, TOP, STEP = 100.0, 500.0, 700.0, 30.0
BOTTOM = TOP - STEP * len(ROWS)
INNER = [(X0, TOP - i * STEP, X1, TOP - i * STEP) for i in range(1, len(ROWS))] + [(x, TOP, x, BOTTOM) for x in (250.0, 350.0)]


def rounded(x0, y0, x1, y1, r=10.0):
    """A closed rounded box, as drawing operators."""
    k = r * 0.45
    return (f"{x0 + r} {y0} m {x1 - r} {y0} l {x1 - k} {y0} {x1} {y0 + k} {x1} {y0 + r} c {x1} {y1 - r} l {x1} {y1 - k} {x1 - k} {y1} {x1 - r} {y1} c "
            f"{x0 + r} {y1} l {x0 + k} {y1} {x0} {y1 - k} {x0} {y1 - r} c {x0} {y0 + r} l {x0} {y0 + k} {x0 + k} {y0} {x0 + r} {y0} c h ")


RING = "0.4 g " + rounded(X0 - 1, BOTTOM - 1, X1 + 1, TOP + 1) + rounded(X0, BOTTOM, X1, TOP) + "f* 0 g"
BOX_ON_BOX = "0.4 g " + rounded(X0 - 1, BOTTOM - 1, X1 + 1, TOP + 1) + "f 1 g " + rounded(X0, BOTTOM, X1, TOP) + "f 0 g"


def words(rows=ROWS):
    return [TextLine(text, x, TOP - i * STEP - 20) for i, row in enumerate(rows) for text, x in zip(row, (490, 340, 240))]


class FilledBorder(unittest.TestCase):
    def tables(self, **page):
        doc = heocr.extract(make_pdf([PdfPage(lines=page.pop("lines", words()), **page)]), ocr=False)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return [[tuple(cell.text for cell in row) for row in b.cells] for b in doc.blocks if b.kind == "table" and "ruled_table" in b.flags]

    def test_first_and_last_row_are_kept(self):
        for name, shape in (("ring", RING), ("a box on a box", BOX_ON_BOX)):
            with self.subTest(name):
                self.assertEqual(self.tables(rules=INNER, vector_paths=[shape]), [ROWS])

    def test_same_table_as_with_drawn_lines(self):
        drawn = INNER + [(X0, TOP, X1, TOP), (X0, BOTTOM, X1, BOTTOM), (X0, TOP, X0, BOTTOM), (X1, TOP, X1, BOTTOM)]
        self.assertEqual(self.tables(rules=drawn), self.tables(rules=INNER, vector_paths=[RING]))

    def test_one_row_beside_a_table_with_the_same_columns(self):
        top, bottom, text = 500.0, 470.0, ("מחדד מומצא", "5", "1.20")
        ring = "0.4 g " + rounded(X0 - 1, bottom - 1, X1 + 1, top + 1) + rounded(X0, bottom, X1, top) + "f* 0 g"
        columns = [(x, top, x, bottom) for x in (250.0, 350.0)]
        lines = words() + [TextLine(t, x, top - 20) for t, x in zip(text, (490, 340, 240))]
        self.assertEqual(self.tables(lines=lines, rules=INNER + columns, vector_paths=[RING, ring]), [ROWS, [text]])
        # Alone on its page nothing shows that the shape is a border.
        self.assertEqual(self.tables(lines=lines[-3:], rules=columns, vector_paths=[ring]), [])


def question_page(rows, *, top=720, frame=True, heading=None, gap=0):
    bottom = top - 34 * len(rows)
    path = "0.4 g " + rounded(59, bottom - 1, 541, top + 1)
    path += rounded(60, bottom, 540, top) + "f* 0 g" if frame else "f 0 g"
    rules = [(x, top, x, bottom + gap) for x in (200, 380)]
    rules.extend((60, top - 34 * i, 540, top - 34 * i) for i in range(1, len(rows)))
    lines = [TextLine(t, x, top - 22 - 34 * i, size=11)
             for i, row in enumerate(rows) for t, x in zip(row, (530, 370, 190)) if t]
    if heading:
        lines.insert(0, TextLine(heading, 510, top + 25))
    return PdfPage(lines=lines, rules=rules, vector_paths=[path])


class IsolatedQuestion(unittest.TestCase):
    question = ("האם המדף יציב?", "כן", "נבדק היום")

    def read(self, *pages):
        doc = heocr.extract(make_pdf(pages), join_tables=True)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return [b for b in doc.blocks if b.kind == "table"]

    def test_one_question_in_a_ring(self):
        table, = self.read(question_page([self.question]))
        self.assertEqual([[c.text for c in row] for row in table.cells], [list(self.question)])

    def test_stroked_corners_do_not_cut_off_the_outer_cells(self):
        page = question_page([self.question])
        page.vector_paths = [rounded(60, 686, 540, 720, r=13) + "S"]
        table, = self.read(page)
        self.assertEqual([[c.text for c in row] for row in table.cells], [list(self.question)])

    def test_frame_painted_one_side_at_a_time(self):
        page = question_page([self.question])
        # A browser clips the fill separately to paint each side in a different colour.
        page.vector_paths = [f"q {clip} re W n 0.4 g " + rounded(60, 686, 540, 720) + "f Q"
                             for clip in ("60 686 480 3", "60 717 480 3", "60 686 3 34", "537 686 3 34")]
        table, = self.read(page)
        self.assertEqual([[c.text for c in row] for row in table.cells], [list(self.question)])
        page.vector_paths.pop()
        self.assertFalse(self.read(page))

    def test_callouts_and_short_separators_stay_text(self):
        self.assertFalse(self.read(question_page([self.question], frame=False)))
        self.assertFalse(self.read(question_page([self.question], gap=10)))
        self.assertFalse(self.read(question_page([("האם המדף יציב?", "", "")])))
        self.assertFalse(self.read(question_page([("כותרת", "פרק", "עמוד")])))

    def test_last_question_on_the_next_page(self):
        first = question_page([("שאלה", "תשובה", "הערות"), ("האם המדף חדש?", "כן", "נמצא במחסן")], top=120)
        for boundary in (None, "פרק חדש", "זהו הסבר קצר על אופן הבדיקה."):
            with self.subTest(boundary=boundary):
                a, b = self.read(first, question_page([self.question], top=760, heading=boundary))
                self.assertEqual("table_continuation" in b.flags, boundary is None)
                self.assertEqual("table_continuation" in a.flags, boundary is None)
                self.assertEqual([c.text for c in b.cells[0]], list(self.question))


class NoBorder(unittest.TestCase):
    """Filled shapes that close nothing."""

    rows = [Rule(130, 100, 500), Rule(160, 100, 500)]
    columns = [Rule(250, 100, 190), Rule(350, 100, 190)]

    def border(self, shade, rows=None, columns=None):
        return _filled_border([shade], self.rows if rows is None else rows, self.columns if columns is None else columns)

    def test_the_grid_fills_it(self):
        ends, sides = self.border((99, 99, 501, 191))
        self.assertEqual([(r.pos, r.start, r.end) for r in ends], [(100, 100, 500), (190, 100, 500)])
        self.assertEqual([(r.pos, r.start, r.end) for r in sides], [(100, 100, 190), (500, 100, 190)])

    def test_card_with_room_around_the_grid(self):
        self.assertEqual(self.border((80, 80, 520, 210)), ([], []))

    def test_plot_area_with_grid_lines_only(self):
        self.assertEqual(self.border((99, 99, 501, 191), columns=[]), ([], []))
        self.assertEqual(self.border((99, 99, 501, 191), columns=[Rule(100, 100, 190)]), ([], []))  # the axis, on its side

    def test_column_lines_without_a_row_line_across(self):
        self.assertEqual(self.border((99, 99, 501, 191), rows=[Rule(130, 100, 350)]), ([], []))

    def test_column_lines_that_stop_short_of_an_end(self):
        self.assertEqual(self.border((99, 69, 501, 191)), ([], []))
        self.assertEqual(self.border((99, 99, 501, 700)), ([], []))  # a menu bar on top of a page-size background

    def test_row_lines_that_stop_short_of_both_sides(self):
        ends, sides = self.border((94, 99, 506, 191))
        self.assertEqual([(r.pos, r.start, r.end) for r in ends], [(100, 100, 500), (190, 100, 500)])
        self.assertEqual([r.pos for r in sides], [100, 500])
        self.assertEqual(self.border((94, 99, 501, 191)), ([], []))  # short of one side only

    def test_background_behind_two_tables(self):
        rows = [Rule(130, 100, 500), Rule(160, 100, 500)]
        self.assertEqual(self.border((99, 99, 501, 301), rows=rows, columns=[Rule(250, 100, 190), Rule(250, 215, 300)]), ([], []))

    def test_merged_row_between_two_row_lines(self):
        ends, _ = self.border((99, 99, 501, 191), columns=[Rule(250, 100, 130), Rule(250, 160, 190)])
        self.assertEqual([r.pos for r in ends], [100, 190])

    def one_row(self, shade=(99, 299, 501, 331), rows=(), columns=((250, 300, 330), (350, 300, 330))):
        ends, _ = _filled_border([(99, 99, 501, 191), shade], self.rows + [Rule(*r) for r in rows], self.columns + [Rule(*c) for c in columns])
        return sorted(r.pos for r in ends if r.pos > 200)

    def test_one_row_needs_the_columns_of_another_table(self):
        self.assertEqual(self.one_row(), [300, 330])
        self.assertEqual(self.one_row(columns=[(250, 300, 330)]), [])
        self.assertEqual(self.one_row(columns=[(250, 300, 330), (380, 300, 330)]), [])
        self.assertEqual(self.one_row(shade=(99, 299, 541, 331)), [])  # a wider shape

    def test_one_row_has_whole_column_lines_and_no_line_across(self):
        self.assertEqual(self.one_row(columns=[(250, 300, 330), (350, 300, 315)]), [])
        self.assertEqual(self.one_row(columns=[(250, 200, 330), (350, 200, 330)]), [])
        self.assertEqual(self.one_row(rows=[(315, 260, 340)]), [])


if __name__ == "__main__":
    unittest.main()
