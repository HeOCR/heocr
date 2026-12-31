"""Invented scans and isolated marks in the optional Word view."""

import contextlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from defusedxml import ElementTree
from PIL import Image, ImageDraw

from heocr.cli import main
from heocr.contract import Block, Cell, Page, Unread
from heocr.docx.pictures import ScanPictures
from heocr.pdf import reader
from tests.test_docx_writer import W, _doc


def artwork(x=360, y=30, size=65):
    im = Image.new("RGB", (600, 800), "white")
    draw = ImageDraw.Draw(im)
    for d in range(0, size, 9):
        draw.line((x + d, y, x + d, y + size), fill="red", width=3)
        draw.line((x, y + d, x + size, y + d), fill="blue", width=3)
    return im


def paragraph(text, y, page=0):
    return Block(kind="text", source="ocr", page=page, text=text, bbox=[80, y, 551, y + 16],
                 ocr={"status": "unverified"})


def scan():
    return _doc(page_count=1, pages=[Page(0, 600, 800, "T5", "ocr")],
                blocks=[paragraph("מכתב מהגינה", 150), paragraph("הפרחים פורחים", 540)])


def collect(doc, im):
    pictures = doc._docx_pictures = ScanPictures()
    pictures.frame = im
    pictures.collect(doc.pages[-1], [b for b in doc.blocks if b.page == doc.pages[-1].index], doc.unread)
    pictures.frame = None


class ScanPictureTest(unittest.TestCase):
    def test_inline_picture_size_alternative_and_views(self):
        doc = scan()
        baseline = doc.to_json(), doc.text, doc.markdown
        plain = doc.to_docx()
        collect(doc, artwork(180, 260, 160))
        saved = doc.to_docx()
        self.assertEqual(baseline, (doc.to_json(), doc.text, doc.markdown))
        self.assertEqual(saved, doc.to_docx())
        with zipfile.ZipFile(io.BytesIO(plain)) as package:
            self.assertFalse(any(name.startswith("word/media/") for name in package.namelist()))
        with zipfile.ZipFile(io.BytesIO(saved)) as package:
            root = ElementTree.fromstring(package.read("word/document.xml"))
            ps = root.findall(f"{W}body/{W}p")
            self.assertEqual([p.find(f".//{W}drawing") is not None for p in ps], [False, True, False])
            self.assertEqual([t.text for t in root.iter(W + "t")], [b.text for b in doc.blocks])
            self.assertTrue(root.find(".//{*}docPr").get("descr"))
            self.assertAlmostEqual(int(root.find(".//{*}extent").get("cx")) / 12700, 165, delta=2)
            self.assertIn(b'image/png', package.read("[Content_Types].xml"))
            self.assertIn(b'Target="media/scan1.png"', package.read("word/_rels/document.xml.rels"))
            with Image.open(io.BytesIO(package.read("word/media/scan1.png"))) as crop:
                self.assertLess(crop.width, 180)
                self.assertTrue(any(rgb == (255, 0, 0) for count, rgb in crop.getcolors()))

    def test_isolated_pen_and_no_source_metadata(self):
        im = Image.new("RGB", (600, 800), "white")
        im.info["icc_profile"] = b"private"
        ImageDraw.Draw(im).line([(208, 440), (262, 435), (297, 435), (302, 440), (276, 451),
                                (246, 458), (220, 453), (207, 444), (208, 440), (282, 435), (295, 420)],
                               fill="black", width=2)
        doc = scan()
        collect(doc, im)
        with zipfile.ZipFile(io.BytesIO(doc.to_docx())) as package:
            with Image.open(io.BytesIO(package.read("word/media/scan1.png"))) as pic:
                self.assertNotIn("icc_profile", pic.info)

    def test_unknown_coordinates_or_turned_page(self):
        for flag in ("ocr_page_turned", "ocr_photo_straightened", None):
            doc = scan()
            if flag:
                doc.pages[0].flags.append(flag)
            else:
                doc.blocks[0].bbox = None
            plain = doc.to_docx()
            collect(doc, artwork())
            self.assertEqual(doc.to_docx(), plain)

    def test_no_crop_through_print_table_or_unread_warning(self):
        for block in (paragraph("כתוב", 65), Block("table", page=0, bbox=[200, 50, 515, 302], cells=[[Cell("פרח")]]), None):
            doc = scan()
            if block:
                doc.blocks.insert(0, block)
            else:
                doc.unread.append(Unread("line", "ocr_line_unread", 0, bbox=[333, 40, 435, 80]))
            ref = doc.to_docx()
            collect(doc, artwork())
            self.assertEqual(ref, doc.to_docx())

    def test_final_boxes_and_replaced_pages_are_checked_again(self):
        for replace in (True, False):
            doc = scan()
            collect(doc, artwork())
            self.assertTrue(doc._docx_pictures.pages)
            if replace:
                doc.pages[0] = Page(0, 600, 800, "T5", "ocr")
            else:
                doc.blocks.append(paragraph("טקסט נוסף", 44))
            saved = doc.to_docx()
            doc._docx_pictures = None
            self.assertEqual(doc.to_docx(), saved)

    def test_stain_page_and_missing_anchor(self):
        im = Image.new("L", (600, 800), 255)
        ImageDraw.Draw(im).ellipse((380, 40, 440, 100), fill=0)
        for image in (im, Image.new("L", im.size), artwork(0, 0, 590), artwork(220, 590, 170)):
            doc = scan()
            plain = doc.to_docx()
            collect(doc, image)
            self.assertEqual(doc.to_docx(), plain)

    def test_break_belongs_to_first_drawing(self):
        doc = scan()
        doc.pages.append(Page(1, 600, 800, "T5", "ocr"))
        doc.blocks.append(paragraph("על הדף הבא", 220, 1))
        collect(doc, artwork())
        with zipfile.ZipFile(io.BytesIO(doc.to_docx())) as package:
            root = ElementTree.fromstring(package.read("word/document.xml"))
        self.assertEqual(len(list(root.iter(W + "pageBreakBefore"))), 1)
        self.assertIsNotNone(root.findall(f"{W}body/{W}p")[-2].find(f".//{W}pageBreakBefore"))

    def test_uses_existing_frame_then_releases_it(self):
        doc = _doc()
        doc._docx_pictures = ScanPictures()

        def route(*args, **kwargs):
            doc.pages.extend(scan().pages)
            doc.blocks.extend(scan().blocks)

        with mock.patch.object(reader, "_ocr_page_routed", side_effect=route) as called, mock.patch.object(reader, "_render") as render:
            reader._ocr_page(doc, 0, None, 600, 800, "T5", {}, reader.PageText(), [], rendered=(artwork(), 1.0))
        called.assert_called_once()
        render.assert_not_called()
        self.assertTrue(doc._docx_pictures.pages)
        self.assertIsNone(doc._docx_pictures.frame)

    def test_cli_only_collects_for_word(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stderr(io.StringIO()):
            for filename, flags, wanted in (("out.docx", [], False), ("out.docx", ["--docx-pictures"], True),
                                            ("out.md", ["--docx-pictures"], False)):
                with mock.patch("heocr.cli.extract", return_value=scan()) as extract:
                    self.assertEqual(main(["page.pdf", *flags, "-o", str(Path(temp) / filename)]), 0)
                    self.assertEqual(extract.call_args.kwargs["docx_pictures"], wanted)
