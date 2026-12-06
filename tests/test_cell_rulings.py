"""A ruling that crosses a cell's crop is not the cell's ink (an outside retest: on a scan, a learned grid's empty
comment cell came out as a run of ruling marks). ``cell_crop`` paints it out before the ink test and OCR."""

import unittest

from PIL import Image, ImageDraw

from heocr.pdf.ocrtables import cell_crop, cell_has_faint_ink, cell_has_ink, without_rulings
from tests.synth.inspection import EXPECTED

SCALE = 150 / 72


def page(*, ruling=0, text=False, fill=None):
    """A page with one cell, 100-300 x 100-140 pt, and a horizontal ruling at y = 118 pt (inside it: a box that is off)."""
    image = Image.new("L", (round(400 * SCALE), round(200 * SCALE)), 255)
    draw = ImageDraw.Draw(image)
    if fill is not None:
        draw.rectangle([round(100 * SCALE), round(100 * SCALE), round(300 * SCALE), round(140 * SCALE)], fill=fill)
    y = round(118 * SCALE)
    draw.line([0, y, image.width, y], fill=ruling, width=2)
    if text:
        for i in range(6):  # letters: short strokes with gaps
            x = round((130 + 25 * i) * SCALE)
            draw.rectangle([x, round(106 * SCALE), x + round(12 * SCALE), round(114 * SCALE)], fill=0)
    return image


BOX = [100, 100, 300, 140]


class CellRulingsTest(unittest.TestCase):
    def test_blank_scan_comment_with_displaced_ruling_at_300_dpi(self) -> None:
        # First comment cell in the invented retest scan. A crop four points outside
        # the correct grid edge includes the light 0.45-point ruling.
        self.assertEqual(EXPECTED["rtl-blank-scan.pdf"]["rows"][0][2], "")
        scale = 300 / 72
        image = Image.new("L", (round(225 * scale), round(65 * scale)), 255)
        x = round(40 * scale)
        ImageDraw.Draw(image).line((x, 0, x, image.height - 1), fill=222, width=2)
        crop = cell_crop(image, [36, 10, 220, 61], scale)
        self.assertEqual(crop.getextrema(), (255, 255))
        self.assertFalse(cell_has_faint_ink(crop))

    def test_a_ruling_across_an_empty_cell_is_not_ink(self) -> None:
        crop = cell_crop(page(), BOX, SCALE)
        self.assertFalse(cell_has_ink(crop))
        self.assertFalse(cell_has_faint_ink(crop))

    def test_a_light_ruling_is_painted_out_too(self) -> None:
        crop = cell_crop(page(ruling=222), BOX, SCALE)
        self.assertEqual(crop.getextrema(), (255, 255))

    def test_text_beside_a_ruling_keeps_its_ink(self) -> None:
        crop = cell_crop(page(text=True), BOX, SCALE)
        self.assertTrue(cell_has_ink(crop))
        self.assertEqual(crop.getextrema()[0], 0)

    def test_a_filled_cell_is_left_as_it_is(self) -> None:
        image = page(fill=40)
        crop = image.crop([round(v * SCALE) for v in (102, 102, 298, 138)])
        self.assertEqual(without_rulings(crop).tobytes(), crop.tobytes())

    def test_an_rgb_crop_keeps_its_mode(self) -> None:
        crop = cell_crop(page().convert("RGB"), BOX, SCALE)
        self.assertEqual(crop.mode, "RGB")
        self.assertFalse(cell_has_ink(crop.convert("L")))


if __name__ == "__main__":
    unittest.main()
