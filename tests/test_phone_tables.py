"""The opt-in phone plane recovers ruled regions with source-space boxes."""

from io import BytesIO
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr.ocr.tesseract import OcrLine, OcrResult
from heocr.pdf.perspective import _projection, _source_quad
from heocr.pdf.phone_tables import grids_from_phone
from heocr.pdf.table_regions import _propose


def photographed_form(*, ruled=True):
    image = Image.new("L", (800, 1000), 95)
    quad = ((165, 95), (635, 108), (787, 921), (13, 899))
    pixels = ImageDraw.Draw(image)
    pixels.polygon(quad, fill=229)
    projection = _projection(quad, 630, 860, 0)

    def draw(box):
        pixels.polygon(_source_quad(projection, box), fill=52)

    for top in (140, 337):
        if ruled:
            for y in (top, top + 39, top + 78):
                draw((74, y, 551, y + 3))
            for x in (74, 233, 392, 548):
                draw((x, top, x + 3, top + 81))
        for y in (top + 12, top + 51):
            for x in (99, 260, 418):
                draw((x, y, x + 42, y + 10))
    return image


class PhoneTablesTest(TestCase):
    def test_frame_filling_photo_finds_closed_grid_without_sheet_edges(self):
        image = Image.new("L", (800, 1000), 230)
        draw = ImageDraw.Draw(image)
        for y in (240, 320, 400, 480):
            draw.line((90, y, 710, y), fill=35, width=3)
        for x in (90, 300, 500, 710):
            draw.line((x, 240, x, 480), fill=35, width=3)
        self.assertEqual(grids_from_phone(image, geometry_only=True), [])
        proposals = _propose(image, 1, True)
        self.assertEqual(len(proposals), 1)
        for actual, expected in zip(proposals[0].source_box(proposals[0].grid.bbox, 1),
                                    (90, 240, 710, 480)):
            self.assertAlmostEqual(actual, expected, delta=3)
        draw.line((90, 240, 710, 240), fill=230, width=7)
        # The two still-closed rows may be proposed, but the open row may not.
        remaining = _propose(image, 1, True)
        self.assertTrue(all(len(grid.grid.rows) == 2 for grid in remaining))

    def test_frame_filling_perspective_grid(self):
        image = Image.new("L", (800, 1000), 220)
        draw = ImageDraw.Draw(image)
        transform = _projection(((90, 200), (710, 215), (690, 710), (105, 700)), 600, 500, 0)
        for y in (0, 100, 200, 300, 400, 500):
            draw.polygon(_source_quad(transform, (0, y, 600, y + 3)), fill=45)
        for x in (0, 200, 400, 597):
            draw.polygon(_source_quad(transform, (x, 0, x + 3, 500)), fill=45)
        proposals = _propose(image, 1, True)
        self.assertEqual(len(proposals), 1)
        self.assertEqual((len(proposals[0].grid.rows), len(proposals[0].grid.xs) - 1), (5, 3))

    def test_two_grids_project_back_to_their_source_positions(self):
        image = photographed_form()
        grids = grids_from_phone(image)
        self.assertEqual([(len(g.grid.rows), len(g.grid.xs) - 1) for g in grids], [(2, 3), (2, 3)])
        self.assertLess(grids[0].source_box(grids[0].grid.bbox, 1)[3],
                        grids[1].source_box(grids[1].grid.bbox, 1)[1])
        for g in grids:
            xs, ys = zip(*g.mask)
            self.assertTrue(0 < min(xs) < max(xs) < image.width)
            self.assertTrue(0 < min(ys) < max(ys) < image.height)
        geometry = grids_from_phone(image, geometry_only=True)
        self.assertEqual([g.grid for g in geometry], [g.grid for g in grids])
        self.assertTrue(all(g.image is None for g in geometry))
        self.assertEqual(grids_from_phone(photographed_form(ruled=False)), [])

    def extract(self, image, **options):
        source = BytesIO()
        image.save(source, "PNG")
        engine = Mock(psm=3, lang="heb", route=None, version="tesseract 5.5.3")
        engine.recognize.return_value = OcrResult([OcrLine("בדיקה", [10, 12, 34, 25], [91])])
        with patch("heocr.pdf.reader.engine_for", return_value=engine):
            return heocr.extract(source.getvalue(), check_numbers=False, **options)

    def test_profile_opt_in_reads_grids_and_keeps_non_phone_route_exact(self):
        image = photographed_form()
        base = self.extract(image, ocr_capture_type="phone")
        candidate = self.extract(image, ocr_capture_type="phone", ocr_phone_tables=True)
        self.assertNotIn("ocr_phone_tables_rectified", base.pages[0].flags)
        self.assertIn("ocr_phone_tables_rectified", candidate.pages[0].flags)
        self.assertEqual(len([b for b in candidate.blocks if b.kind == "table"]), 2)
        self.assertEqual(heocr.validate(candidate.to_dict()), [])
        scan = self.extract(image, ocr_capture_type="scanner")
        scan_opt_in = self.extract(image, ocr_capture_type="scanner", ocr_phone_tables=True)
        self.assertEqual(scan.to_dict(), scan_opt_in.to_dict())

    def test_rejected_cell_ocr_leaves_the_page_unmasked(self):
        with (patch("heocr.pdf.reader._validated_rectified_tables", return_value=None) as validate,
              patch("heocr.pdf.reader._without") as mask):
            doc = self.extract(photographed_form(), ocr_capture_type="phone", ocr_phone_tables=True)
        self.assertEqual(validate.call_count, 2)
        self.assertFalse(mask.called)
        self.assertNotIn("ocr_phone_tables_rectified", doc.pages[0].flags)
        self.assertTrue(doc.text.strip())

    def test_raster_region_option_uses_the_kept_reading(self):
        with patch("heocr.pdf.table_regions.reuse_page_text") as propose:
            base = self.extract(photographed_form(), ocr_capture_type="phone")
            propose.assert_not_called()
            trial = self.extract(photographed_form(), ocr_capture_type="phone", ocr_table_regions=True)
        propose.assert_called_once()
        self.assertEqual([b.to_dict(i) for i, b in enumerate(base.blocks)],
                         [b.to_dict(i) for i, b in enumerate(trial.blocks)])
