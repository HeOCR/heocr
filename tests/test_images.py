"""D4b: image files read page by page through the OCR route."""

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import heocr
from tests.test_ocr_tables import LEVELS, TEXTS, scan
from tests.test_plain_reread import without_plain_reread

FAKE = [sys.executable, str(Path(__file__).parent / "synth" / "fake_tesseract.py")]


def page_image(ink: bool = True, size=(1240, 1754)):
    """A white A4 page at 150 dpi, with a grey block of "text" unless ``ink`` is False."""
    from PIL import Image, ImageDraw

    image = Image.new("L", size, 255)
    if ink:
        ImageDraw.Draw(image).rectangle([200, 200, 900, 260], fill=40)
    return image


def encoded(image, fmt: str, **kwargs) -> bytes:
    out = io.BytesIO()
    image.save(out, format=fmt, **kwargs)
    return out.getvalue()


class ImageInputTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tessdata = Path(self.tmp.name) / "tessdata"
        tessdata.mkdir()
        (tessdata / "heb.traineddata").write_bytes(b"fake heb model")
        patcher = mock.patch.dict(os.environ, {"FAKE_TESSDATA": str(tessdata)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("TESSDATA_PREFIX", None)

    def test_png_with_its_dpi_is_a_t5_page_read_by_ocr(self) -> None:
        doc = heocr.extract(encoded(page_image(), "PNG", dpi=(150, 150)), tesseract=FAKE)
        self.assertEqual(doc.format, "png")
        (page,) = doc.pages
        self.assertEqual((page.page_class, page.route), ("T5", "ocr"))
        self.assertEqual((page.width, page.height), (595.2, 841.92))  # 1240 x 1754 px at 150 dpi, in points
        self.assertNotIn("dpi_assumed", page.flags)
        self.assertEqual([b.text for b in doc.blocks], ["שלום עולם\nשורה", "פסקה"])
        self.assertEqual(doc.page_count, 1)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_missing_dpi_is_assumed_and_flagged(self) -> None:
        wide = page_image().crop((0, 0, 1240, 1240)).convert("RGB")  # square: no sheet of paper
        doc = heocr.extract(encoded(wide, "JPEG"), tesseract=FAKE)
        self.assertEqual(doc.format, "jpeg")
        self.assertIn("dpi_assumed", doc.pages[0].flags)
        self.assertNotIn("dpi_from_paper_size", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].signals["dpi"], 300.0)

    def test_a_sheet_of_paper_with_no_dpi_has_the_sheets_resolution(self) -> None:
        doc = heocr.extract(encoded(page_image().convert("RGB"), "JPEG"), tesseract=FAKE)  # 1240 x 1754: A4 at 150 dpi
        (page,) = doc.pages
        self.assertEqual(page.flags[:2], ["dpi_assumed", "dpi_from_paper_size"])  # still assumed: the file names none
        self.assertEqual(page.signals["dpi"], 150.0)
        self.assertEqual((page.width, page.height), (595.2, 841.92))

    def test_paper_dpi(self) -> None:
        from heocr.images import paper_dpi

        for size, dpi in (((1240, 1754), 150.0), ((1754, 1240), 150.0), ((2480, 3508), 300.0), ((1700, 2200), 200.0),
                          ((1768, 2500), 213.8), ((4960, 7016), 600.0),  # A4 at 150/300, Letter at 200, A4 at an odd scale
                          ((3024, 4032), None), ((2000, 3000), None), ((1080, 1920), None),  # 4:3, 3:2 and 16:9 photos
                          ((500, 707), None), ((10_000, 14_142), None), ((0, 10), None)):  # too coarse, too fine, empty
            with self.subTest(size=size):
                self.assertEqual(paper_dpi(*size), dpi)

    def test_a_blue_tick_needs_a_frame_and_companion_empty_boxes(self) -> None:
        from PIL import Image, ImageDraw

        for companions in (True, False):
            with self.subTest(companions=companions):
                image = Image.new("RGB", (1650, 2100), "white")
                draw = ImageDraw.Draw(image)
                starts = (200, 290, 380, 470) if companions else (200,)
                for x in starts:
                    draw.rectangle((x, 200, x + 35, 235), outline="black", width=2)
                draw.line([(207, 219), (215, 227), (228, 208)], fill=(15, 48, 118), width=3)
                draw.line([(480, 216), (490, 226), (505, 209)], fill="black", width=3)
                draw.rectangle((600, 300, 700, 320), fill="black")
                body = encoded(image, "PNG", dpi=(300, 300))
                doc = heocr.extract(body, tesseract=FAKE, ocr_model="heb", check_numbers=False, ocr_tick_boxes=False)
                checked = [block for block in doc.blocks if "ocr_checkbox" in block.flags]
                self.assertEqual(len(checked), int(companions))
                if checked:
                    self.assertEqual(checked[0].text, "☑")
                    self.assertEqual([round(v, 2) for v in checked[0].bbox], [48, 48, 56.64, 56.64])
                    self.assertEqual(checked[0].lines[0].bbox, checked[0].bbox)
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_small_low_dpi_scans_keep_their_point_geometry(self) -> None:
        from PIL import ImageDraw

        from heocr.ocr.tesseract import OcrLine, OcrResult, Tesseract

        image = page_image(size=(600, 800), ink=False)
        draw = ImageDraw.Draw(image)
        draw.rectangle((80, 120, 530, 134), fill=50)
        draw.rectangle((90, 122, 520, 132), fill=12)
        calls = []

        def recognize(_engine, raster, dpi, psm=None):
            calls.append((raster.size, dpi))
            factor = raster.width / image.width
            return OcrResult([OcrLine("העץ הצעיר", [v * factor for v in (80, 120, 530, 134)], [95])])

        for kind in ("PNG", "TIFF"):
            with self.subTest(kind=kind), mock.patch.object(Tesseract, "recognize", recognize):
                body = encoded(image, kind, dpi=(80, 80))
                calls.clear()
                doc = heocr.extract(body, tesseract=FAKE, ocr_model="heb", check_numbers=False)
                self.assertEqual(calls, [((1200, 1600), 160)])
                (page,) = doc.pages
                self.assertEqual((page.width, page.height), (540, 720))
                self.assertIn("image_ocr_upsampled", page.flags)
                self.assertEqual(page.signals["pixels"], [600, 800])
                self.assertEqual(page.signals["ocr_pixels"], [1200, 1600])
                self.assertEqual((page.signals["dpi"], page.signals["render_dpi"]), (80, 160))
                self.assertEqual([round(v, 1) for v in doc.blocks[0].lines[0].bbox], [72, 108, 477, 120.6])
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_upsampling_skips_unsupported_images_and_respects_the_pixel_cap(self) -> None:
        from PIL import ImageDraw

        scan = page_image(size=(600, 800), ink=False)
        pen = ImageDraw.Draw(scan)
        pen.rectangle((80, 120, 530, 135), fill=40)
        pen.rectangle((90, 123, 520, 131), fill=80)
        cases = [
            (encoded(scan, "PNG"), 40_000_000),  # no declared DPI
            (encoded(scan, "PNG", dpi=(150, 150)), 40_000_000),
            (encoded(scan, "JPEG", dpi=(80, 80)), 40_000_000),
            (encoded(scan.convert("1"), "PNG", dpi=(80, 80)), 40_000_000),
            (encoded(scan, "PNG", dpi=(80, 80)), 700_000),
        ]
        for i, (body, cap) in enumerate(cases):
            with self.subTest(case=i), mock.patch("heocr.images.MAX_RENDER_PIXELS", cap):
                doc = heocr.extract(body, tesseract=FAKE, ocr_model="heb", check_numbers=False)
                page, = doc.pages
                self.assertNotIn("image_ocr_upsampled", page.flags)
                self.assertNotIn("ocr_pixels", page.signals)

    def test_every_tiff_frame_is_a_page_and_a_blank_one_is_empty(self) -> None:
        frames = [page_image(), page_image(ink=False), page_image()]
        body = encoded(frames[0], "TIFF", save_all=True, append_images=frames[1:], dpi=(150, 150))
        doc = heocr.extract(body, tesseract=FAKE)
        self.assertEqual(doc.format, "tiff")
        self.assertEqual([p.page_class for p in doc.pages], ["T5", "empty", "T5"])
        self.assertEqual(doc.page_count, 3)
        self.assertEqual(sorted({b.page for b in doc.blocks}), [0, 2])
        self.assertEqual([(u.page, u.reason) for u in doc.unread], [(1, "ocr_skipped_no_ink")])

    def test_a_page_with_only_a_page_number_is_read(self) -> None:
        from PIL import ImageDraw

        page = page_image(ink=False)
        for x in (600, 622):
            ImageDraw.Draw(page).rectangle((x, 1640, x + 13, 1661), outline=0, width=3)
        doc = heocr.extract(encoded(page, "PNG", dpi=(150, 150)), tesseract=FAKE, ocr_model="heb")
        record, = doc.pages
        self.assertEqual((record.page_class, record.route, record.signals["few_text_marks"]), ("T5", "ocr", 2))
        self.assertTrue(doc.text)
        self.assertNotIn("ocr_skipped_no_ink", [u.reason for u in doc.unread])

    def test_a_page_of_pale_print_on_unevenly_lit_paper_is_read_with_its_light_evened(self) -> None:
        from PIL import Image, ImageDraw

        page = Image.linear_gradient("L").resize((1240, 1754)).point(lambda v: 200 + v * 30 // 255)  # grey paper, lighter below
        draw = ImageDraw.Draw(page)
        for row in range(8):
            for column in range(12):
                x, y = 200 + 70 * column, 300 + 60 * row
                draw.rectangle((x, y, x + 13, y + 21), outline=175, width=3)  # letters a little darker than the paper, as on the faded scans
        doc = heocr.extract(encoded(page, "PNG", dpi=(150, 150)), tesseract=FAKE, ocr_model="heb")
        record, = doc.pages
        self.assertEqual((record.page_class, record.route), ("T5", "ocr"))
        self.assertIn("ocr_faded_print_evened", record.flags)
        self.assertNotIn("ocr_skipped_no_ink", [u.reason for u in doc.unread])

    def test_a_pale_page_that_shows_no_table_is_read_again_evened_and_kept_only_with_a_table(self) -> None:
        from PIL import Image, ImageDraw

        from heocr.contract import Block, Page

        page = Image.linear_gradient("L").resize((1240, 1754)).point(lambda v: 215 + v * 30 // 255)
        draw = ImageDraw.Draw(page)
        for row in range(8):
            for column in range(12):
                x, y = 200 + 70 * column, 300 + 60 * row
                draw.rectangle((x, y, x + 13, y + 21), outline=162, width=3)  # pale, but some letters show as they are
        body = encoded(page, "PNG", dpi=(150, 150))

        def reading(table_when_evened):
            def read(doc, index, _page, width, height, page_class, signals, text, flags, *, rendered, **options):
                evened = "ocr_faded_print_evened" in flags
                doc.pages.append(Page(index, width, height, page_class, "ocr", signals, {}, list(flags)))
                doc.blocks.append(Block("table" if evened and table_when_evened else "paragraph", "evened" if evened else "as it is",
                                        page=index))
            return read

        for table_when_evened, expected in ((True, ["table"]), (False, ["paragraph"])):
            with self.subTest(table_when_evened=table_when_evened), mock.patch("heocr.pdf.reader._ocr_page", reading(table_when_evened)):
                doc = heocr.extract(body, tesseract=FAKE, ocr_model="heb")
                self.assertEqual([b.kind for b in doc.blocks], expected)
                self.assertEqual(len(doc.pages), 1)
                self.assertEqual("ocr_faded_print_evened" in doc.pages[0].flags, table_when_evened)
                self.assertEqual("few_text_marks" in doc.pages[0].signals, not table_when_evened)

    def test_grainy_or_unevenly_lit_blank_paper_is_no_pale_print(self) -> None:
        from PIL import Image

        from heocr.ocr.regions import faded_print

        for name, page in (
            ("graded light", Image.linear_gradient("L").resize((1240, 1754)).point(lambda v: 180 + v * 60 // 255)),
            ("grain", Image.effect_noise((1240, 1754), 12).point(lambda v: max(0, min(255, v + 80)))),
        ):
            with self.subTest(name):
                self.assertIsNone(faded_print(page))

    def test_what_is_on_a_blank_scan_is_no_text(self) -> None:
        from PIL import ImageDraw

        from heocr.ocr.regions import text_marks

        for name, drawing in (
            ("nothing", lambda d: None),
            ("dust", lambda d: [d.ellipse((90 * k, 110 * k, 90 * k + 3 + k % 9, 110 * k + 3 + k % 9), fill=60) for k in range(1, 13)]),
            ("a rule", lambda d: d.line((100, 800, 1100, 803), fill=0, width=2)),
            ("a hair", lambda d: d.arc((300, 300, 420, 380), 10, 160, fill=90)),
            ("the paper's edge", lambda d: d.rectangle((1232, 0, 1240, 1754), fill=80)),
        ):
            with self.subTest(name):
                page = page_image(ink=False)
                drawing(ImageDraw.Draw(page))
                self.assertEqual(text_marks(page), [])

    def test_a_sparse_image_has_a_diagnostic_without_running_ocr(self) -> None:
        from heocr.cli import main

        image = page_image(ink=False, size=(200, 200))
        image.putpixel((20, 20), 0)
        source = Path(self.tmp.name) / "sparse.png"
        source.write_bytes(encoded(image, "PNG"))
        with mock.patch("heocr.pdf.reader.engine_for") as find:
            doc = heocr.extract(source, tesseract=FAKE)
            self.assertEqual(doc.text, "")
            self.assertEqual(doc.pages[0].route, "none")
            self.assertEqual([u.reason for u in doc.unread], ["ocr_skipped_no_ink"])
            self.assertEqual(heocr.validate(doc.to_dict()), [])
            err = io.StringIO()
            with mock.patch("sys.stderr", err), mock.patch("sys.stdout", io.StringIO()):
                self.assertEqual(main([str(source)]), 0)
            self.assertIn("ocr_skipped_no_ink", err.getvalue())
            find.assert_not_called()

    def test_fax_compressed_tiff(self) -> None:
        bilevel = page_image().point(lambda v: 0 if v < 128 else 255).convert("1")
        try:
            body = encoded(bilevel, "TIFF", compression="group4", dpi=(200, 200))
        except (OSError, ValueError):
            self.skipTest("this Pillow has no libtiff group4 encoder")
        doc = heocr.extract(body, tesseract=FAKE)
        self.assertEqual(doc.pages[0].page_class, "T5")
        self.assertTrue(doc.blocks)

    def test_an_animated_gif_is_read_as_its_first_frame(self) -> None:
        frames = [page_image(size=(600, 800)).convert("P"), page_image(ink=False, size=(600, 800)).convert("P")]
        body = encoded(frames[0], "GIF", save_all=True, append_images=frames[1:])
        doc = heocr.extract(body, tesseract=FAKE)
        self.assertEqual(len(doc.pages), 1)
        self.assertIn("image_frames_skipped", doc.flags)

    def test_the_second_picture_inside_a_phone_photo_is_no_page(self) -> None:
        from PIL import Image

        photo = page_image().convert("RGB")
        body = encoded(photo, "MPO", save_all=True, append_images=[photo.resize((photo.width // 2, photo.height // 2))])
        with Image.open(io.BytesIO(body)) as image:
            self.assertEqual((image.format, image.n_frames), ("MPO", 2))
        doc = heocr.extract(body, tesseract=FAKE)
        self.assertEqual((doc.page_count, len(doc.pages)), (1, 1))
        self.assertEqual({b.page for b in doc.blocks}, {0})
        self.assertNotIn("image_frames_skipped", doc.flags)
        self.assertEqual(doc.unread, [])

    def test_exif_orientation_is_applied(self) -> None:
        from PIL import Image

        exif = Image.Exif()
        exif[0x0112] = 6  # rotate 90 degrees clockwise to view
        body = encoded(page_image().convert("RGB"), "JPEG", exif=exif.tobytes(), dpi=(150, 150))
        doc = heocr.extract(body, tesseract=FAKE)
        page = doc.pages[0]
        self.assertGreater(page.width, page.height)  # the portrait pixels are shown landscape

    def test_transparency_is_flattened_onto_white(self) -> None:
        from PIL import Image, ImageDraw

        image = Image.new("RGBA", (1240, 1754), (0, 0, 0, 0))  # transparent black: white when shown
        ImageDraw.Draw(image).rectangle([200, 200, 900, 260], fill=(0, 0, 0, 255))
        doc = heocr.extract(encoded(image, "PNG", dpi=(150, 150)), tesseract=FAKE)
        self.assertEqual(doc.pages[0].page_class, "T5")
        blank = Image.new("RGBA", (1240, 1754), (0, 0, 0, 0))
        doc = heocr.extract(encoded(blank, "PNG", dpi=(150, 150)), tesseract=FAKE)
        self.assertEqual(doc.pages[0].page_class, "empty")

    def test_a_ruled_table_in_an_image_is_read_cell_by_cell(self) -> None:
        cells = Path(self.tmp.name) / "cells.json"
        cells.write_text(json.dumps({str(k): v for k, v in TEXTS.items()}), encoding="utf-8")
        with mock.patch.dict(os.environ, {"FAKE_CELLS": str(cells)}):
            doc = heocr.extract(encoded(scan(LEVELS), "PNG", dpi=(150, 150)), tesseract=FAKE)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in table.cells][0], ["שם", "תפקיד", "סכום"])

    def test_a_huge_image_is_scaled_down_before_ocr(self) -> None:
        with mock.patch("heocr.images.MAX_RENDER_PIXELS", 500_000):
            doc = heocr.extract(encoded(page_image(), "PNG", dpi=(150, 150)), tesseract=FAKE)
        page = doc.pages[0]
        self.assertIn("image_downscaled", page.flags)
        self.assertEqual((page.width, page.height), (595.2, 841.92))  # the page keeps its size in points
        self.assertLess(page.signals["pixels"][0] * page.signals["pixels"][1], 500_001)

    def test_a_broken_image_is_unread(self) -> None:
        doc = heocr.extract(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, tesseract=FAKE)
        self.assertEqual([u.reason for u in doc.unread], ["image_unreadable"])
        self.assertIn("not_read", doc.flags)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_without_ocr_the_page_is_unread(self) -> None:
        doc = heocr.extract(encoded(page_image(), "PNG", dpi=(150, 150)), ocr=False)
        self.assertEqual([u.reason for u in doc.unread], ["ocr_route_unavailable"])
        self.assertEqual(doc.pages[0].route, "none")

    @without_plain_reread
    def test_colored_entry_requires_new_geometry_and_a_confirming_crop(self) -> None:
        from PIL import Image, ImageDraw

        from heocr.ocr.tesseract import OcrResult, Tesseract
        from tests.test_ocr_pixel import line

        image = Image.new("RGB", (1650, 2100), "white")
        pen = ImageDraw.Draw(image)
        positions = [(200, 400, 300, 416), (200, 500, 330, 516), (200, 600, 300, 616)]
        for rect in positions:
            pen.rectangle(rect, fill=(20, 53, 130))
        pen.rectangle((490, 300, 610, 375), fill="black")
        entries = [line(text, rect) for text, rect in zip(("6423", "דף כחול", "1972"), positions, strict=True)]
        calls = []

        def recognize(_engine, raster, dpi, psm=None):
            calls.append(psm)
            if psm == 11:
                return OcrResult(entries)
            if psm == 7:
                text = "6423" if calls.count(7) == 1 else "שורה אחרת"
                return OcrResult([line(text, (9, 9, raster.width - 9, raster.height - 9))])
            return OcrResult([entries[2]])

        with mock.patch.object(Tesseract, "recognize", recognize):
            doc = heocr.extract(encoded(image, "PNG", dpi=(300, 300)), tesseract=FAKE,
                                ocr_model="heb", check_numbers=False)
        self.assertEqual(calls, [None, 11, 7, 7])
        self.assertEqual([b.text for b in doc.blocks], ["1972", "6423"])
        self.assertEqual(doc.pages[0].coverage["ocr_form_entries_recovered"], 1)
        self.assertEqual(heocr.validate(doc.to_dict()), [])


class PageLimitTest(unittest.TestCase):
    """At most max_pages pages or frames are read; the rest are one unread entry, never silent."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tessdata = Path(self.tmp.name) / "tessdata"
        tessdata.mkdir()
        (tessdata / "heb.traineddata").write_bytes(b"fake heb model")
        patcher = mock.patch.dict(os.environ, {"FAKE_TESSDATA": str(tessdata)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("TESSDATA_PREFIX", None)

    def check(self, doc, total: int, limit: int) -> None:
        self.assertEqual(doc.page_count, total)
        self.assertEqual(len(doc.pages), limit)
        limits = [u for u in doc.unread if u.reason == "page_limit"]
        self.assertEqual(len(limits), 1)  # one entry for the whole range
        self.assertEqual(limits[0].detail, f"pages {limit + 1}-{total} of {total} not read (max_pages={limit})")
        self.assertIn("page_limit_reached", doc.flags)
        self.assertEqual(doc.options["max_pages"], limit)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    @without_plain_reread
    def test_tiff_frames_beyond_the_limit(self) -> None:
        frames = [page_image(size=(300, 400)) for _ in range(6)]
        body = encoded(frames[0], "TIFF", save_all=True, append_images=frames[1:], dpi=(150, 150))
        log = Path(self.tmp.name) / "calls.jsonl"
        with mock.patch.dict(os.environ, {"FAKE_LOG": str(log)}):
            doc = heocr.extract(body, tesseract=FAKE, max_pages=2)
        self.check(doc, 6, 2)
        ocr_calls = [line for line in log.read_text(encoding="utf-8").splitlines() if "--psm" in line]
        self.assertEqual(len(ocr_calls), 2)  # no OCR beyond the limit

    def test_pdf_pages_beyond_the_limit(self) -> None:
        from tests.synth.pdf import PdfPage, lines_block, make_pdf

        pages = [PdfPage(lines=lines_block([f"עמוד {n}"])) for n in range(1, 6)]
        doc = heocr.extract(make_pdf(pages), ocr=False, max_pages=3)
        self.check(doc, 5, 3)
        self.assertNotIn("עמוד 4", doc.text)

    def test_within_the_limit_nothing_is_flagged(self) -> None:
        doc = heocr.extract(encoded(page_image(), "PNG", dpi=(150, 150)), tesseract=FAKE, max_pages=1)
        self.assertNotIn("page_limit_reached", doc.flags)
        self.assertEqual(doc.options["max_pages"], 1)

    def test_the_default_and_bad_values(self) -> None:
        from heocr.contract import MAX_PAGES

        self.assertEqual(MAX_PAGES, 2000)
        doc = heocr.extract(encoded(page_image(), "PNG", dpi=(150, 150)), ocr=False)
        self.assertEqual(doc.options["max_pages"], 2000)
        for bad in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                heocr.extract(b"%PDF-1.4", max_pages=bad)


if __name__ == "__main__":
    unittest.main()
