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

    def test_a_clipped_character_midway_along_a_side_is_ink(self):
        image, draw = self.cell(20, 120)
        draw.line((1, 180, 1, 280), fill=30, width=4)
        for turn in range(4):
            with self.subTest(turn=turn):
                self.assertFalse(self.empty(image, at_side=True))
                self.assertFalse(self.empty(image))
            image = image.transpose(Image.Transpose.ROTATE_90)

    def test_a_broken_hairline_midway_along_the_edge_is_still_a_rule(self):
        image, draw = self.cell(20, 120)
        for y in range(180, 280, 5):
            draw.rectangle((0, y, 2, y + 1), fill=80)
        self.assertTrue(self.empty(image, at_side=True))
        self.assertTrue(self.empty(image))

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

    def test_wide_marks_are_measured_before_cell_ocr_at_the_scan_resolution(self):
        from heocr.pdf.cellrules import broad_mark

        for scale in (2, 4):
            with self.subTest(scale=scale):
                def made(*strokes):
                    image = Image.new("L", (40 * scale, 20 * scale), 245)
                    for stroke in strokes:
                        ImageDraw.Draw(image).line([(x * scale, y * scale) for x, y in stroke], fill=35, width=scale)
                    return broad_mark(image, scale)

                self.assertFalse(made())
                self.assertFalse(made([(18, 10), (22, 10)], [(20, 8), (20, 12)]))  # printed plus
                self.assertFalse(made([(10, 14), (10, 6), (14, 6)], [(17, 6), (21, 6), (21, 14)]))
                self.assertFalse(made([(16, 18), (23, 2)]))  # a tall slash
                self.assertTrue(made([(12, 10), (17, 15), (26, 4)]))
                self.assertTrue(made([(13, 4), (25, 16)], [(13, 16), (25, 4)]))

    def test_bold_print_in_a_narrow_cell_is_not_a_pen_mark(self):
        from heocr.pdf.cellrules import broad_mark

        for scale in (2, 4, 6):
            for width in (16, 42):
                with self.subTest(scale=scale, width=width):
                    image = Image.new("L", (width * scale, 16 * scale), 245)
                    draw = ImageDraw.Draw(image)
                    # A heavy printed plus. Its width alone used to trigger review.
                    x, y = width * scale // 2, 8 * scale
                    draw.rectangle((x - 4 * scale, y - scale, x + 4 * scale, y + scale), fill=35)
                    draw.rectangle((x - scale, y - 4 * scale, x + scale, y + 4 * scale), fill=35)
                    self.assertFalse(broad_mark(image, scale))
                    # A narrow stem can also pass the old length check when the reader is unsure.
                    image.paste(245, (0, 0, *image.size))
                    draw.rectangle((x - scale, y - 5 * scale, x + scale, y + 5 * scale), fill=35)
                    self.assertFalse(broad_mark(image, scale, uncertain=True))

    def test_an_open_cross_and_heavy_print_with_the_same_bounds(self):
        from heocr.pdf.cellrules import broad_mark

        for scale in (2, 4, 6):
            with self.subTest(scale=scale):
                image = Image.new("L", (20 * scale, 20 * scale), 245)
                draw = ImageDraw.Draw(image)
                lo, hi = 5 * scale, 15 * scale - 1
                draw.line((lo, lo, hi, hi), fill=35)
                draw.line((lo, hi, hi, lo), fill=35)
                self.assertTrue(broad_mark(image, scale))
                draw.rectangle((lo, lo, hi, hi), outline=35, width=2 * scale)
                self.assertFalse(broad_mark(image, scale, uncertain=True))

    def test_separate_bands_do_not_gain_the_white_space_between_them(self):
        from heocr.pdf.cellrules import broad_mark

        image = Image.new("L", (80, 96), 245)
        draw = ImageDraw.Draw(image)
        draw.rectangle((24, 8, 55, 31), fill=35)
        draw.rectangle((24, 64, 55, 87), fill=35)
        self.assertFalse(broad_mark(image, 4, uncertain=True))
        image.paste(245, (0, 0, *image.size))
        draw.line((18, 44, 62, 45), fill=35, width=5)
        self.assertTrue(broad_mark(image, 4))

    def test_a_turned_stroke_needs_an_uncertain_reading(self):
        from heocr.pdf.reader import _mark_like

        image, draw = self.cell()
        draw.line((100, 22, 100, 78), fill=30, width=7)
        for confidence in (None, 50, 93):
            self.assertFalse(_mark_like("|", image, SCALE, confidence))
        self.assertTrue(_mark_like("|", image, SCALE, 40))
        broken, draw = self.cell()
        for y in (12, 44, 76):
            draw.line((100, y, 100, y + 12), fill=30, width=7)
        self.assertFalse(_mark_like("|", broken, SCALE, 40))

    def test_a_blank_cell_holds_no_lines(self):
        self.assertFalse(self.empty(self.cell()[0]))


if __name__ == "__main__":
    unittest.main()
