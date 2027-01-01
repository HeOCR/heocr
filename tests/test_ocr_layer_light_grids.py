"""Light grids on a page whose text layer is someone's OCR, where nothing darker on the page confirms them.

A shaded banner or a photo takes such a page over the dark share up to which faint rulings are searched, so its light
tables came out as loose lines. The layer's text filling the cells in rows and columns is what tells a table from the
grid lines of a chart, ruled paper or page artwork. All texts are invented."""

import unittest
from unittest import mock

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf
from tests.test_faint_rulings import FAINT
from tests.test_ocr_tables import px

XS = [60, 200, 380, 540]  # points from the left
TOP, ROW = 300, 40
WORDS = ["שולחן", "כיסא", "מנורה", "ארון", "מדף", "שטיח", "וילון", "ספסל", "כרית", "אגרטל", "מראה", "שעון"]
FULL = [[WORDS[(3 * r + c) % len(WORDS)] for c in range(3)] for r in range(4)]


def page(rows, *, banner=True, xs=XS, shift=0.0, shade=None, over=()):
    """``rows[r][c]``, c from the left, None for an empty cell: a light grid, and the layer's text at each cell's right side."""
    from PIL import Image, ImageDraw

    image = Image.new("L", (px(595), px(842)), 255)
    draw = ImageDraw.Draw(image)
    if banner:  # a sixth of the page
        draw.rectangle([0, 0, image.width, image.height // 6], fill=150)
    bottom = TOP + ROW * len(rows)
    for r in range(len(rows) + 1):
        draw.line([px(xs[0]), px(TOP + r * ROW), px(xs[-1]), px(TOP + r * ROW)], fill=FAINT, width=1)
    for x in xs:
        draw.line([px(x), px(TOP), px(x), px(bottom)], fill=FAINT, width=1)
    if shade:  # a text box, without the lines
        draw.rectangle([px(xs[0]), px(TOP), px(xs[-1]), px(bottom)], fill=shade)
    lines = [TextLine("רשימת הציוד במחסן המרכזי לשנה הבאה", 540, 842 - 200, size=12)]
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            if text is not None:
                right = xs[c + 1] - 10 + shift
                lines.append(TextLine(text, right, 842 - (TOP + r * ROW + 25), size=10))
                draw.rectangle([px(right - 25), px(TOP + r * ROW + 17), px(right), px(TOP + r * ROW + 25)], fill=60)
    return make_pdf([PdfPage(lines=lines + list(over), invisible=True, rasters=[(0, 0, 595, 842, image)])])


def two_grids(small, *, xs=XS, top=180, row=28, crossing=False, banner=False, large=FULL):
    """The light grid of ``page`` with a smaller one above it, whose rows are lower than a ruling's least length and whose
    column lines stop at its row line."""
    from PIL import Image, ImageDraw

    image = Image.new("L", (px(595), px(842)), 255)
    draw = ImageDraw.Draw(image)
    if banner:
        draw.rectangle([0, 0, image.width, image.height // 6], fill=150)
    lines = []
    for rows, x_lines, y0, high in ((small, xs, top, row), (large, XS, TOP, ROW)):
        if not rows:
            continue
        for r in range(len(rows) + 1):
            draw.line([px(x_lines[0]), px(y0 + r * high), px(x_lines[-1]), px(y0 + r * high)], fill=FAINT, width=1)
        for i, x in enumerate(x_lines):
            for r in range(len(rows)):
                gap = 1 if y0 == top and 0 < i < len(x_lines) - 1 else 0  # a point of paper around the row line
                draw.line([px(x), px(y0 + r * high + gap), px(x), px(y0 + (r + 1) * high - gap)], fill=FAINT, width=1)
        for r, texts in enumerate(rows):
            for c, text in enumerate(texts):
                if text is not None:
                    right = x_lines[c + 1] - 10 + (25 if crossing and y0 == top else 0)
                    base = y0 + r * high + high * .6
                    lines.append(TextLine(text, right, 842 - base, size=10))
                    draw.rectangle([px(right - 25), px(base - 8), px(right), px(base)], fill=60)
    return make_pdf([PdfPage(lines=lines, invisible=True, rasters=[(0, 0, 595, 842, image)])])


def read(pdf):
    doc = heocr.extract(pdf, ocr=False)
    assert "text_layer_is_ocr" in doc.pages[0].flags
    assert heocr.validate(doc.to_dict()) == []
    return doc, [b for b in doc.blocks if b.kind == "table"]


class LightGridTest(unittest.TestCase):
    def assert_cells(self, table, rows):
        self.assertEqual([[c.text for c in row] for row in table.cells], [[t or "" for t in reversed(row)] for row in rows])

    def test_a_light_grid_whose_cells_hold_text_is_a_table(self) -> None:
        doc, tables = read(page(FULL))
        self.assertEqual(len(tables), 1)
        self.assert_cells(tables[0], FULL)
        self.assertIn("table_light_grid", tables[0].flags)
        self.assertIn("ocr_layer_image_tables", doc.pages[0].flags)
        self.assertNotIn("table_grid_unresolved", doc.pages[0].flags)

    def test_a_blank_remarks_column_is_still_a_table(self) -> None:
        rows = [[None if r else "הערות", *row[1:]] for r, row in enumerate(FULL)]
        _, tables = read(page(rows))
        self.assertEqual(len(tables), 1)
        self.assert_cells(tables[0], rows)
        self.assertEqual(tables[0].cells[2][2].flags, ["empty_no_ink"])

    def test_an_empty_grid_is_no_table_and_no_warning(self) -> None:
        # A chart's grid lines, or squared paper, with two labels inside.
        rows = [[None] * 3 for _ in range(4)]
        rows[1][1] = rows[2][2] = "שיא"
        doc, tables = read(page(rows))
        self.assertEqual(tables, [])
        self.assertNotIn("table_grid_unresolved", doc.pages[0].flags)

    def test_a_grid_whose_lines_cross_the_text_is_not_used_but_warned_of(self) -> None:
        # The columns of text may still be found as an unruled table; the grid is not its cells.
        doc, tables = read(page(FULL, shift=22))
        self.assertFalse(any("table_light_grid" in t.flags for t in tables))
        self.assertIn("table_grid_unresolved", doc.pages[0].flags)
        for word in WORDS[:9]:
            self.assertIn(word, doc.markdown)

    def test_a_grid_that_would_cut_a_word_is_left_out(self) -> None:
        # A web page's floating header, printed over the table on each page: its address runs across a column line.
        address = TextLine("www.example-invented-address.org/page", XS[1] - 60, 842 - (TOP + ROW + 10), size=10, rtl=False)
        doc, tables = read(page(FULL, over=[address]))
        self.assertFalse(any("table_light_grid" in t.flags for t in tables))
        self.assertIn("table_grid_unresolved", doc.pages[0].flags)
        self.assertIn("www.example-invented-address.org/page", doc.text)

    def test_a_grid_with_a_missed_column_line_is_left_out(self) -> None:
        # The line between two columns under a merged heading was too short to be found: two texts in each cell of one column.
        beside = [TextLine(word, XS[2] - 90, 842 - (TOP + ROW * r + 25), size=10) for r, word in enumerate(WORDS[:3], 1)]
        doc, tables = read(page(FULL, over=beside))
        self.assertFalse(any("table_light_grid" in t.flags for t in tables))
        self.assertIn("table_grid_unresolved", doc.pages[0].flags)

    def test_a_shaded_box_with_lines_in_it_is_no_light_grid(self) -> None:
        # Noise breaks a scanned box's shade into lines, which close a grid; ``_drawn`` stands for them.
        for shade, table in ((None, True), (235, False)):
            with self.subTest(shade=shade), mock.patch("heocr.pdf.ocrlayertables._tables_at", side_effect=self._drawn):
                doc, tables = read(page(FULL, shade=shade, banner=table))
                self.assertEqual(any("table_light_grid" in t.flags for t in tables), table)
                self.assertEqual("table_grid_unresolved" in doc.pages[0].flags, not table)

    @staticmethod
    def _drawn(gray, scale, level, rules=None):
        """The grid as drawn, whatever its shade."""
        from heocr.pdf.tables import Rule, find_tables

        bottom = TOP + ROW * len(FULL)
        return find_tables([Rule(TOP + ROW * r, XS[0], XS[-1]) for r in range(len(FULL) + 1)], [Rule(x, TOP, bottom) for x in XS])

    def test_ruled_paper_with_a_margin_line_is_no_table(self) -> None:
        rows = [[None, text] for text in WORDS[:6]]
        _, tables = read(page([[row[1], row[0]] for row in rows], xs=[60, 480, 540]))
        self.assertEqual(tables, [])

    def test_a_grid_the_faint_search_already_finds_is_found_once(self) -> None:
        _, tables = read(page(FULL, banner=False))
        self.assertEqual(len(tables), 1)
        self.assertNotIn("table_light_grid", tables[0].flags)

    def test_isolated_short_question_grid(self):
        for note in ("נבדק היום", None):
            with self.subTest(note=note):
                small = [[note, "כן", "האם המדף יציב?"], [None, "לא", "האם הארון חדש?"]]
                _, tables = read(two_grids(small, large=None))
                self.assertEqual(len(tables), 1)
                self.assert_cells(tables[0], small)
                self.assertIn("table_light_grid", tables[0].flags)
                self.assertNotIn("table_faint_sibling", tables[0].flags)

    def test_isolated_short_grid_needs_separate_answers(self):
        small = [[None, "תשובה", "האם המדף יציב?"], [None, "תשובה", "האם הארון חדש?"]]
        for pdf in (two_grids(small, large=None, crossing=True),
                    two_grids([[None, None, row[-1]] for row in small], large=None)):
            _, tables = read(pdf)
            self.assertEqual(tables, [])

    def test_a_small_light_grid_with_the_columns_of_another_is_a_table(self) -> None:
        small = [[None, "כן", "שולחן"], [None, "25", "כיסא"]]
        for banner in (False, True):  # the larger grid is found as a faint one, or as a light one its text confirms
            doc, tables = read(two_grids(small, banner=banner))
            self.assertEqual(len(tables), 2)
            self.assert_cells(tables[0], small)
            self.assertIn("table_light_grid", tables[0].flags)
            self.assertIn("table_faint_sibling", tables[0].flags)
            self.assert_cells(tables[1], FULL)
            self.assertNotIn("table_faint_sibling", tables[1].flags)
            self.assertEqual("table_light_grid" in tables[1].flags, banner)
            self.assertNotIn("table_grid_unresolved", doc.pages[0].flags)

    def test_a_small_light_grid_with_other_columns_or_with_text_across_its_lines_is_not(self) -> None:
        small = [[None, "כן", "שולחן"], [None, "25", "כיסא"]]
        for pdf in (two_grids(small, xs=[60, 150, 300, 540]), two_grids(small, crossing=True),
                    two_grids([[None, None, "שולחן"], [None, None, "כיסא"]])):
            _, tables = read(pdf)
            self.assertEqual(len(tables), 1)
            self.assert_cells(tables[0], FULL)



if __name__ == "__main__":
    unittest.main()
