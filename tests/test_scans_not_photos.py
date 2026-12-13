"""``ocr_scans_not_photos``: an image a scanner wrote is read as a scan even where its paper is unevenly lit (drawn pages and a
scripted engine, no Tesseract). The drawn sheet is made-up "lines" of blocks on paper whose light falls off down the page, as a
crumpled sheet's does on the glass."""

import unittest
from io import BytesIO
from unittest import mock

from PIL import Image

import heocr
from heocr.ocr.regions import in_flat_tones, is_photo
from heocr.pdf import reader
from tests.test_ocr_empty_page import sheet

A4 = (595.3, 841.9)  # points
SCANNER = {"image_format": "jpeg", "dpi": 100.0}


def unevenly_lit(size=(827, 1169)):
    """An A4 sheet at 100 dpi whose paper goes from 250 at the top to 214 at the bottom."""
    page = sheet(250, 40).resize(size)
    shade = Image.linear_gradient("L").resize(size).point(lambda v: 255 - v * 36 // 255)
    return Image.composite(page, shade, page.point(lambda v: 255 if v < 128 else 0))


def jpeg(image, dpi=(100, 100)):
    body = BytesIO()
    image.save(body, "JPEG", quality=90, **({"dpi": dpi} if dpi else {}))
    return body.getvalue()


class TakenByCameraTests(unittest.TestCase):
    def test_the_drawn_sheet_looks_like_a_photo_by_its_light(self):
        image = unevenly_lit()
        self.assertTrue(is_photo(image))
        self.assertFalse(in_flat_tones(image))

    def test_by_default_a_scanners_unevenly_lit_sheet_is_a_photo(self):
        self.assertTrue(reader._taken_by_camera(unevenly_lit(), dict(SCANNER), [], *A4))

    def test_with_the_option_it_is_a_scan(self):
        self.assertFalse(reader._taken_by_camera(unevenly_lit(), dict(SCANNER), [], *A4, scans=True))

    def test_the_option_keeps_photos_that_do_not_say_they_were_scanned(self):
        image = unevenly_lit()
        self.assertTrue(reader._taken_by_camera(image, dict(SCANNER), ["dpi_assumed"], *A4, scans=True))
        self.assertTrue(reader._taken_by_camera(image, {"image_format": "jpeg", "dpi": 72.0}, [], *A4, scans=True))
        self.assertTrue(reader._taken_by_camera(image, dict(SCANNER), [], 640.0, 480.0, scans=True))  # no sheet's size


class OptionTests(unittest.TestCase):
    def read(self, body, **options):
        seen = []

        def as_found(doc, *args, **kwargs):
            seen.append(doc._photo)

        engine = mock.Mock(lang="heb", psm=3, version="tesseract invented", route=None)
        with mock.patch("heocr.pdf.reader.engine_for", return_value=engine), \
             mock.patch("heocr.pdf.reader.number_engine_for", return_value=None), \
             mock.patch("heocr.pdf.reader._ocr_page_as_found", side_effect=as_found):
            doc = heocr.extract(body, check_numbers=False, **options)
        return doc, seen

    def test_a_scanned_jpeg_is_read_as_a_scan_only_with_the_option(self):
        body = jpeg(unevenly_lit())
        doc, seen = self.read(body)
        self.assertEqual(seen, [True])
        self.assertNotIn("scans_not_photos", doc.options["ocr"])
        doc, seen = self.read(body, ocr_scans_not_photos=True)
        self.assertEqual(seen, [False])
        self.assertIs(doc.options["ocr"]["scans_not_photos"], True)

    def test_the_option_keeps_the_ordinary_reading_and_its_line_reader(self):
        doc, _ = self.read(jpeg(unevenly_lit()), ocr_scans_not_photos=True)
        self.assertTrue(reader._ordinary_reading(doc))

    def test_a_jpeg_naming_no_resolution_stays_a_photo(self):
        _, seen = self.read(jpeg(unevenly_lit(), dpi=None), ocr_scans_not_photos=True)
        self.assertEqual(seen, [True])

    def test_the_option_needs_ocr_and_a_fixed_profile_refuses_it(self):
        body = jpeg(unevenly_lit())
        with self.assertRaisesRegex(ValueError, "needs OCR"):
            heocr.extract(body, ocr=False, ocr_scans_not_photos=True)
        with self.assertRaisesRegex(ValueError, "fixes"):
            heocr.extract(body, profile="fast-mix-v3", ocr_capture_type="phone", ocr_scans_not_photos=True)

    def test_the_cli_passes_it(self):
        from heocr import cli

        with mock.patch("heocr.cli.extract", side_effect=SystemExit(0)) as extract, \
             mock.patch("heocr.cli._input_source", return_value=b""):
            with self.assertRaises(SystemExit):
                cli.main(["--ocr-scans-not-photos", "page.jpg"])
        self.assertIs(extract.call_args.kwargs["ocr_scans_not_photos"], True)


if __name__ == "__main__":
    unittest.main()
