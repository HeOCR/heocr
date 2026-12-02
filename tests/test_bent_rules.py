"""Ruled tables on photos, found along rules that tilt and bend (``heocr.pdf.bent_rules``), and put in the page text's place."""

import math
import unittest
from types import SimpleNamespace

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf import photo_tables
from heocr.pdf.bent_rules import bent_grids

SIZE = (1200, 1600)


def curved(x, y):
    """A sheet seen at an angle, with a wave along its width."""
    return x + 0.03 * (y - 800), y + 0.04 * (x - 600) + 14 * math.sin(x / 220)


def sheet(rows, cols, *, ink=90, paper=215, box=(200, 300, 1000, 900), skip=(), bend=curved):
    image = Image.new("L", SIZE, paper)
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = box

    def rule(a, b):
        points = [bend(a[0] + (b[0] - a[0]) * t / 60, a[1] + (b[1] - a[1]) * t / 60) for t in range(61)]
        draw.line(points, fill=ink, width=3)

    for r in range(rows + 1):
        y = y0 + (y1 - y0) * r / rows
        rule((x0, y), (x1, y))
    for c in range(cols + 1):
        if c not in skip:
            x = x0 + (x1 - x0) * c / cols
            rule((x, y0), (x, y1))
    return image


class BentRules(unittest.TestCase):
    def shape(self, image):
        return [(len(g.grid.rows), len(g.grid.xs) - 1) for g in bent_grids(image)]

    def test_a_tilted_and_wavy_grid_is_found_with_its_rows_and_columns(self):
        self.assertEqual(self.shape(sheet(6, 4)), [(6, 4)])

    def test_faint_rules_on_a_shaded_sheet_are_found(self):
        self.assertEqual(self.shape(sheet(5, 3, ink=118, paper=135)), [(5, 3)])

    def test_outer_sides_that_are_not_drawn_are_closed_where_the_rules_end(self):
        self.assertEqual(self.shape(sheet(6, 4, skip=(0, 4))), [(6, 4)])

    def test_a_cell_box_leads_back_to_its_place_on_the_page(self):
        grid, = bent_grids(sheet(6, 4))
        cell = grid.grid.rows[2][1]["box"]
        left, top, right, bottom = grid.source_box(cell, 1.0)
        x, y = curved(500, 550)  # the middle of the third row's second cell
        self.assertAlmostEqual((left + right) / 2, x, delta=12)
        self.assertAlmostEqual((top + bottom) / 2, y, delta=12)

    def test_parallel_rules_and_a_single_box_are_not_tables(self):
        lines = Image.new("L", SIZE, 215)
        draw = ImageDraw.Draw(lines)
        for y in range(200, 1400, 60):
            draw.line([(150, y), (1050, y + 20)], fill=90, width=3)
        self.assertEqual(self.shape(lines), [])
        self.assertEqual(self.shape(sheet(1, 1)), [])


class InPlace(unittest.TestCase):
    outline = ((100, 100), (500, 100), (500, 300), (100, 300))

    def line(self, text, y, confidence=90.0):
        return OcrLine(text, [120, y, 480, y + 20], [confidence], words=[OcrWord(text, [120, y, 480, y + 20], confidence)])

    def put(self, sure):
        doc = SimpleNamespace(unread=[])
        block = SimpleNamespace(_sure_chars=sure)
        lines = [self.line("לפני", 50), self.line("תפוחים", 150), self.line("אגסים", 200, 30.0), self.line("אחרי", 400)]
        blocks, _, left, _, weighed = photo_tables.replace(doc, [(self.outline, None)], lines, [], lambda _: ([block], sure))
        return blocks, [line.text for line in left], weighed

    def test_a_table_takes_the_place_of_the_lines_inside_its_outline(self):
        blocks, left, weighed = self.put(10)
        self.assertEqual((len(blocks), left), (1, ["לפני", "אחרי"]))
        self.assertEqual(weighed, [[10, 6, True]])  # the unsure line does not count

    def test_the_page_text_stays_when_the_cells_read_less(self):
        blocks, left, _ = self.put(5)
        self.assertEqual((blocks, len(left)), ([], 4))

    def test_small_text_is_enlarged_and_large_text_is_not(self):
        for size, grows in ((12, True), (40, False)):
            crop = Image.new("L", (200, 80), 230)
            ImageDraw.Draw(crop).rectangle([20, 20, 180, 20 + size - 1], fill=30)
            self.assertEqual(photo_tables.text_height(crop), size)
            self.assertEqual(photo_tables.enlarged(crop, 35).width > crop.width, grows)


if __name__ == "__main__":
    unittest.main()
