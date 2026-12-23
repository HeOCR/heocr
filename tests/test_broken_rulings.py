"""Scanned grids with a rule that is broken: an outer rule left open over some columns, or light rules that lean."""

import unittest

from heocr.pdf.ocrtables import tables_in
from tests.test_ocr_tables import DPI, px

XS = [90, 150, 215, 255, 315, 365, 495, 530]
YS = [60, 160, 260, 360, 460, 560]


def page():
    from PIL import Image, ImageDraw

    image = Image.new("L", (px(595), px(842)), 255)
    return image, ImageDraw.Draw(image)


def grid(top_open=(), bottom_open=(), rows_open=()):
    image, draw = page()
    for y in YS:
        for col, (a, b) in enumerate(zip(XS, XS[1:])):
            if not (y == YS[0] and col in top_open or y == YS[-1] and col in bottom_open or col in rows_open):
                draw.line([px(a), px(y), px(b), px(y)], fill=0, width=2)
    for x in XS:
        draw.line([px(x), px(YS[0]), px(x), px(YS[-1])], fill=0, width=2)
    return image


class BrokenOuterRuleTest(unittest.TestCase):
    def shapes(self, image):
        return [[len(row) for row in table.rows] for table in tables_in(image, DPI / 72)]

    def test_cells_left_open_at_a_page_break_do_not_lose_the_table(self) -> None:
        whole = [[7] * 5]
        self.assertEqual(self.shapes(grid()), whole)
        self.assertEqual(self.shapes(grid(top_open=(3, 5))), whole)
        self.assertEqual(self.shapes(grid(bottom_open=(3, 5))), whole)

    def test_the_space_between_two_tables_is_not_a_column(self) -> None:
        # No row runs across the open column: two tables stand side by side there.
        for table in tables_in(grid(top_open=(4,), rows_open=(4,)), DPI / 72):
            left, _, right, _ = table.bbox
            self.assertFalse(left < XS[4] - 5 and right > XS[5] + 5)


class LeaningFaintRuleTest(unittest.TestCase):
    def test_a_light_grid_keeps_the_rows_beside_a_leaning_rule(self) -> None:
        image, draw = page()
        xs, ys, grey = [107, 255, 377, 548], [300, 335, 370, 405, 440, 475, 510], 222
        for y in ys:
            draw.line([px(xs[0]), px(y), px(xs[-1]), px(y)], fill=grey, width=1)
        for x in xs:  # upright in the lower half; above it, a step sideways in every row
            draw.line([px(x), px(ys[3]), px(x), px(ys[-1])], fill=grey, width=1)
            for step, y in enumerate(range(px(ys[0]), px(ys[3]), px(30))):
                shift = 1 + step % 2
                draw.line([px(x) - shift, y, px(x) - shift, min(y + px(30), px(ys[3]))], fill=grey, width=1)
        (table,) = tables_in(image, DPI / 72)
        self.assertEqual([len(row) for row in table.rows], [3] * 6)


if __name__ == "__main__":
    unittest.main()
