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



def text_lines_page(size, height, count=14):
    """An invented page of `count` text-like lines (outlined glyph boxes) `height` px tall."""
    from PIL import Image, ImageDraw

    image = Image.new("L", size, 235)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 3, 3), fill=128)  # a third gray: a bilevel image is not measured
    width, page_height = size
    y = int(page_height * 0.1)
    for _ in range(count):
        x = int(width * 0.1)
        while x < width * 0.9:
            glyph = max(2, int(height * 0.6))
            draw.rectangle((x, y, x + glyph, y + height), outline=20, width=max(1, height // 6))
            x += glyph + max(2, height // 3)
        y += 2 * height
    return image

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
        doc = heocr.extract(encoded(page_image().convert("RGB"), "JPEG"), tesseract=FAKE)
        self.assertEqual(doc.format, "jpeg")
        self.assertIn("dpi_assumed", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].signals["dpi"], 300.0)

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
                doc = heocr.extract(body, tesseract=FAKE, ocr_model="heb", check_numbers=False)
                checked = [block for block in doc.blocks if "ocr_checkbox" in block.flags]
                self.assertEqual(len(checked), int(companions))
                if checked:
                    self.assertEqual(checked[0].text, "☑")
                    self.assertEqual([round(v, 2) for v in checked[0].bbox], [48, 48, 56.64, 56.64])
                    self.assertEqual(checked[0].lines[0].bbox, checked[0].bbox)
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_an_enlarged_scan_keeps_its_point_geometry(self) -> None:
        from heocr.ocr.tesseract import OcrLine, OcrResult, Tesseract

        image = text_lines_page((1200, 1600), 10)  # 12-px text bands: read 2.5 times enlarged
        calls = []

        def recognize(_engine, raster, dpi, psm=None):
            calls.append((raster.size, dpi))
            factor = raster.width / image.width
            return OcrResult([OcrLine("העץ הצעיר", [v * factor for v in (120, 160, 1080, 172)], [95])])

        for kind in ("PNG", "TIFF"):
            with self.subTest(kind=kind), mock.patch.object(Tesseract, "recognize", recognize):
                calls.clear()
                doc = heocr.extract(encoded(image, kind, dpi=(200, 200)), tesseract=FAKE, ocr_model="heb", check_numbers=False)
                self.assertEqual(calls[0], ((3000, 4000), 500))
                (page,) = doc.pages
                self.assertEqual((page.width, page.height), (432, 576))  # points come from the declared 200 dpi
                self.assertIn("image_ocr_upsampled", page.flags)
                self.assertEqual(page.signals["ocr_pixels"], [3000, 4000])
                self.assertEqual(page.signals["ocr_upscale"], 2.5)
                self.assertEqual([round(v, 1) for v in doc.blocks[0].lines[0].bbox], [43.2, 57.6, 388.8, 61.9])
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_small_text_is_read_enlarged_to_the_target_line_height(self) -> None:
        from heocr.images import MAX_UPSCALE, TEXT_BAND_TARGET_PX

        for drawn, declared in ((10, (300, 300)), (15, (300, 300)), (15, None), (40, (300, 300))):
            with self.subTest(height=drawn, dpi=declared):
                image = text_lines_page((1600, 2000), drawn)
                body = encoded(image, "PNG", dpi=declared) if declared else encoded(image, "PNG")
                doc = heocr.extract(body, tesseract=FAKE, ocr_model="heb", check_numbers=False)
                page, = doc.pages
                band = page.signals["text_band_px"]
                self.assertAlmostEqual(band, drawn + 2, delta=1.5)  # the outline adds a pixel above and below
                if band >= TEXT_BAND_TARGET_PX:
                    self.assertNotIn("image_ocr_upsampled", page.flags)
                    continue
                up = min(TEXT_BAND_TARGET_PX / band, MAX_UPSCALE)
                self.assertIn("image_ocr_upsampled", page.flags)
                self.assertEqual(page.signals["ocr_upscale"], round(up, 4))
                self.assertEqual(page.signals["ocr_pixels"], [round(1600 * up), round(2000 * up)])
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_an_enlarged_reading_that_lost_text_gives_way_to_the_page_in_its_own_size(self) -> None:
        from heocr.contract import Block, Page
        from heocr.images import TEXT_BAND_TARGET_PX

        items = ["תה עם נענע", "עוגת גבינה", "לחם קלוי"]
        body = encoded(text_lines_page((1600, 2000), 15), "PNG", dpi=(200, 200))
        # (text of the enlarged reading, its ink outside the lines, text in its own size) -> sizes read, the text that stays
        cases = [("lost prices", "\n".join(items), 0.03, "\n".join(f"{item} {n}" for item, n in zip(items, (9, 13, 28))), 2, "own"),
                 ("nothing outside", "\n".join(items), 0.0, "never read", 1, "enlarged"),
                 ("a spot of dirt", "\n".join(f"{item} 17" for item in items), 0.03, "\n".join(items), 2, "enlarged")]
        for name, enlarged, outside, own, readings, stays in cases:
            sizes = []

            def read(doc, index, page, width, height, page_class, signals, text, flags, rendered, **options):
                sizes.append(rendered[0].size)
                found = enlarged if len(sizes) == 1 else own
                doc.blocks.append(Block(kind="text", text=found, page=index, source="ocr", ocr={"status": "unverified", "mean_confidence": 95.0}))
                doc.pages.append(Page(index, width, height, page_class, "ocr", signals,
                                      {"ink_outside_ocr_share": outside if len(sizes) == 1 else 0.0, "status": "ocr"}, flags))

            with self.subTest(name), mock.patch("heocr.pdf.reader._ocr_page", side_effect=read):
                doc = heocr.extract(body, tesseract=FAKE, ocr_model="heb", check_numbers=False)
                page, = doc.pages
                block, = doc.blocks
                self.assertEqual(len(sizes), readings)
                self.assertGreater(sizes[0][0], 1600)
                self.assertEqual(sizes[1:], [(1600, 2000)] * (readings - 1))
                self.assertEqual(block.text, enlarged if stays == "enlarged" else own)
                self.assertEqual("image_ocr_upsampled" in page.flags, stays == "enlarged")
                self.assertEqual("ocr_upscale" in page.signals, stays == "enlarged")
                self.assertLess(page.signals["text_band_px"], TEXT_BAND_TARGET_PX)

    def test_an_image_file_turns_running_text_from_the_smaller_skew(self) -> None:
        from heocr.ocr.regions import SKEW_MIN_DEG
        from heocr.pdf.reader import DESKEW_TEXT_MIN_DEG

        self.assertLess(SKEW_MIN_DEG, DESKEW_TEXT_MIN_DEG)
        angle = (SKEW_MIN_DEG + DESKEW_TEXT_MIN_DEG) / 2  # turned for an image file, left for a PDF page
        with mock.patch("heocr.pdf.reader.skew_angle", return_value=angle):
            doc = heocr.extract(encoded(page_image(), "PNG", dpi=(300, 300)), tesseract=FAKE, ocr_model="heb", check_numbers=False)
        page, = doc.pages
        self.assertIn("deskewed", page.flags)
        self.assertEqual(page.signals["deskew_degrees"], angle)

    def test_upsampling_skips_unsupported_images_and_respects_the_pixel_cap(self) -> None:
        from PIL import ImageDraw

        scan = page_image(size=(600, 800), ink=False)
        pen = ImageDraw.Draw(scan)
        pen.rectangle((80, 120, 530, 135), fill=40)
        pen.rectangle((90, 123, 520, 131), fill=80)
        cases = [
            (encoded(scan, "PNG"), 40_000_000),  # no declared DPI
            (encoded(scan, "PNG", dpi=(300, 300)), 40_000_000),  # already at the normal resolution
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
