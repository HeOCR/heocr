"""Printed lines left inside a scanned cell are no text (``heocr.pdf.cellrules``)."""

import unittest

try:
    from PIL import Image, ImageDraw
except ImportError:  # the ocr extra is not installed
    Image = None

SCALE = 300 / 72


@unittest.skipIf(Image is None, "Pillow is not installed")
class CellRules(unittest.TestCase):
    def cell(self, width_pt=60, height_pt=24, paper=235):
        image = Image.new("L", (round(width_pt * SCALE), round(height_pt * SCALE)), paper)
        return image, ImageDraw.Draw(image)

    def empty(self, image, at_side=False):
        from heocr.pdf.ocrtables import cell_has_only_lines

        return cell_has_only_lines(image, SCALE, at_side)

    def test_only_a_line_along_the_side_leaves_the_cell_blank(self):
        # A pen that strikes a cell out draws the same line as a divider.
        for x, blank in ((3, True), (120, False)):
            image, draw = self.cell()
            draw.line((x, 0, x, image.height), fill=30, width=3)
            self.assertTrue(self.empty(image), x)
            self.assertEqual(self.empty(image, at_side=True), blank, x)
        image, draw = self.cell()
        draw.line((0, 52, image.width, 47), fill=30, width=4)
        self.assertFalse(self.empty(image, at_side=True))
        draw.line((3, 0, 3, image.height), fill=30, width=3)
        self.assertFalse(self.empty(image, at_side=True))

    def test_a_divider_is_no_text(self):
        for colour in (30, 150):
            image, draw = self.cell()
            draw.line((120, 0, 120, image.height), fill=colour, width=3)
            self.assertTrue(self.empty(image), colour)

    def test_a_dotted_divider_is_no_text(self):
        image, draw = self.cell()
        for y in range(0, image.height, 9):
            draw.rectangle((120, y, 122, y + 4), fill=30)
        self.assertTrue(self.empty(image))

    def test_lines_both_ways_are_no_text(self):
        image, draw = self.cell(120, 40)
        draw.line((200, 0, 204, image.height), fill=30, width=3)
        draw.line((0, 80, image.width, 74), fill=30, width=3)
        self.assertTrue(self.empty(image))

    def test_a_rule_that_leans_out_at_the_side_is_no_text(self):
        image, draw = self.cell(20, 120)
        draw.line((6, 0, -2, 300), fill=30, width=3)
        self.assertTrue(self.empty(image, at_side=True))

    def test_other_ink_beside_a_line_keeps_the_cell(self):
        for colour in (30, 170):  # 170: too light for the ink test, darker than the paper
            image, draw = self.cell()
            draw.line((120, 0, 120, image.height), fill=30, width=3)
            draw.rectangle((40, 40, 70, 60), outline=colour, width=4)
            self.assertFalse(self.empty(image), colour)

    def test_a_one_in_a_tight_cell_is_kept(self):
        image, draw = self.cell(30, 8)
        draw.line((60, 1, 60, image.height - 2), fill=20, width=4)
        self.assertFalse(self.empty(image))

    def test_a_one_at_the_edge_of_a_tight_cell_with_a_rule_is_kept(self):
        image, draw = self.cell(60, 9)
        draw.line((1, 0, 1, image.height), fill=20, width=3)
        draw.line((image.width - 5, 0, image.width - 5, image.height), fill=20, width=4)
        self.assertFalse(self.empty(image))

    def test_a_tick_a_cross_and_a_slanted_stroke_are_kept(self):
        marks = {"tick": [(80, 50), (100, 75), (150, 20)], "stroke": [(60, 90), (190, 10)]}
        for name, points in marks.items():
            image, draw = self.cell()
            draw.line(points, fill=30, width=4)
            self.assertFalse(self.empty(image), name)
        image, draw = self.cell()
        draw.line((100, 20, 150, 80), fill=30, width=4)
        draw.line((150, 20, 100, 80), fill=30, width=4)
        self.assertFalse(self.empty(image), "cross")

    def test_a_blank_cell_holds_no_lines(self):
        self.assertFalse(self.empty(self.cell()[0]))


if __name__ == "__main__":
    unittest.main()
