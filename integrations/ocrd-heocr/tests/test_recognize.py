"""Offline tests. Only generated PAGE data, raster ink and invented strings."""

import os
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from heocr.contract import Block, Document, Line, Page, Unread
from heocr.models import MODELS, ModelError
from ocrd_models.ocrd_page import OcrdPage, parseEtree, to_xml
from ocrd_utils import bbox_from_points
from ocrd_validators import OcrdToolValidator, PageValidator, XsdPageValidator
from PIL import Image, ImageDraw

from ocrd_heocr.geometry import word_boxes
from ocrd_heocr.processor import HeOcrRecognize


def template(body=""):
    source = f"""<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15" pcGtsId="input">
      <Metadata><Creator>fixture</Creator><Created>2026-01-01T00:00:00</Created>
      <LastChange>2026-01-01T00:00:00</LastChange></Metadata>
      <Page imageFilename="made-up.png" imageWidth="400" imageHeight="200">{body}</Page>
    </PcGts>"""
    return OcrdPage(*parseEtree(BytesIO(source.encode()), silence=True))


def document(*blocks):
    return Document(
        "0" * 64,
        1,
        "png",
        "magic",
        pages=[Page(1, 200, 100, "T3", "ocr")],
        blocks=list(blocks),
    )


def region(lines=""):
    return template(f"""<TextRegion id="heocr_l_1">
        <Coords points="40,20 340,20 340,145 40,145"/>{lines}</TextRegion>""")


def mapping(dx=0, dy=0):
    return {"transform": np.array([[1, 0, -dx], [0, 1, -dy], [0, 0, 1]]), "DPI": 300}


class ProcessorTests(unittest.TestCase):
    def setUp(self):
        self.processor = HeOcrRecognize(workspace=None, parameter={})
        self.workspace = Mock()
        self.processor.workspace = self.workspace
        self.image = Image.new("L", (400, 200), 255)
        self.workspace.image_from_page.return_value = (self.image, mapping(), None)

    def recognize(self, source, doc):
        with patch("heocr.extract", return_value=doc) as extract:
            result = self.processor.process_page_pcgts(source, page_id="PHYS_1")
        data = to_xml(result.pcgts).encode()
        report = XsdPageValidator.validate(data)
        self.assertTrue(report.is_valid, report.to_xml())
        out = OcrdPage(*parseEtree(BytesIO(data), silence=True))
        report = PageValidator.validate(ocrd_page=out)
        self.assertTrue(report.is_valid, report.to_xml())
        return out.get_Page(), extract

    def test_default_namespace_preserves_prefixed_input_and_literal_text(self):
        from lxml import etree

        source = OcrdPage(*parseEtree(BytesIO(to_xml(template()).encode()), silence=True))
        text = "שלום pc:Page & <pc:Word>"
        doc = document(Block("text", lines=[Line(text, [5, 10, 185, 30])]))
        with patch("heocr.extract", return_value=doc):
            result = self.processor.process_page_pcgts(source, page_id="p")
        result.pcgts.set_pcGtsId("output")
        data = to_xml(result.pcgts).encode()
        self.assertTrue(XsdPageValidator.validate(data).is_valid)
        root = etree.fromstring(data)
        self.assertEqual(root.get("pcGtsId"), "output")
        self.assertEqual(root.nsmap[None], "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15")
        self.assertTrue(all(node.prefix is None for node in root.iter()))
        self.assertEqual(root.findtext(".//{*}TextLine/{*}TextEquiv/{*}Unicode"), text)

    def test_rtl_ink_boxes_and_reading_order(self):
        draw = ImageDraw.Draw(self.image)
        draw.rectangle((238, 24, 266, 54), fill=0)
        draw.rectangle((290, 26, 364, 55), fill=0)
        source = document(
            Block("text", lines=[Line("שלום עולם", [110, 10, 190, 30])]),
            Block("text", lines=[Line("שער שני", [5, 10, 85, 30])]),
        )
        page, extract = self.recognize(template(), source)
        self.assertEqual(extract.call_args.kwargs["ocr_psm"], 3)
        self.assertEqual(page.readingDirection, "right-to-left")
        refs = page.ReadingOrder.OrderedGroup.RegionRefIndexed
        self.assertEqual([r.regionRef for r in refs], [r.id for r in page.TextRegion])
        self.assertEqual([r.index for r in refs], [0, 1])
        line = page.TextRegion[0].TextLine[0]
        self.assertEqual(line.TextEquiv[0].Unicode, "שלום עולם")
        self.assertEqual(list(bbox_from_points(line.Coords.points)), [220, 20, 380, 60])
        # OCR-D derives the logical text by walking RTL word children backwards.
        right, left = reversed(line.Word)
        self.assertEqual(right.TextEquiv[0].Unicode, "שלום")
        self.assertEqual(
            list(bbox_from_points(right.Coords.points)), [290, 26, 365, 56]
        )
        self.assertEqual(list(bbox_from_points(left.Coords.points)), [238, 24, 267, 55])

    def test_existing_region_keeps_offset_and_avoids_id_collision(self):
        self.workspace.image_from_segment.return_value = (
            Image.new("L", (300, 125), 255),
            mapping(40, 20),
        )
        page, extract = self.recognize(
            region(),
            document(
                Block(
                    "text",
                    lines=[
                        Line("שָׁלוֹם 123 ABC", [20, 8, 180, 40]),
                        Line("A < B & C", [10, 48, 150, 80], "ltr"),
                    ],
                )
            ),
        )
        self.assertEqual(extract.call_args.kwargs["ocr_psm"], 6)
        r = page.TextRegion[0]
        self.assertEqual(r.id, "heocr_l_1")
        self.assertNotEqual(r.TextLine[0].id, r.id)
        self.assertEqual(
            list(bbox_from_points(r.TextLine[0].Coords.points)), [70, 30, 310, 70]
        )
        self.assertEqual(r.TextEquiv[0].Unicode, "שָׁלוֹם 123 ABC\nA < B & C")
        self.assertEqual(
            [w.TextEquiv[0].Unicode for w in r.TextLine[1].Word],
            ["A", "<", "B", "&", "C"],
        )

    def test_existing_line_and_baseline(self):
        source = region("""<TextLine id="original"><Coords points="80,40 300,40 300,90 80,90"/>
          <Baseline points="81,80 299,80"/></TextLine>""")
        self.workspace.image_from_segment.side_effect = [
            (Image.new("L", (300, 125)), mapping(40, 20)),
            (Image.new("L", (220, 50)), mapping(80, 40)),
        ]
        page, extract = self.recognize(
            source, document(Block("text", "אור יום", bbox=[0, 0, 200, 100]))
        )
        self.assertEqual(extract.call_args.kwargs["ocr_psm"], 7)
        line = page.TextRegion[0].TextLine[0]
        self.assertEqual(line.id, "original")
        self.assertEqual(line.Baseline.points, "81,80 299,80")
        self.assertEqual(len(line.Word), 2)
        self.assertEqual(line.TextEquiv[0].Unicode, "אור יום")

    def test_rotated_region_and_mixed_word_directions(self):
        # Original x=40..340, y=20..145. The crop has been turned 90 degrees.
        transform = {
            "transform": np.array([[0, 1, -20], [-1, 0, 340], [0, 0, 1]]),
            "DPI": 300,
        }
        self.workspace.image_from_segment.return_value = (
            Image.new("L", (125, 300), 255),
            transform,
        )
        page, _ = self.recognize(
            region(), document(Block("text", "מספר ABC 123", bbox=[0, 0, 200, 100]))
        )
        line = page.TextRegion[0].TextLine[0]
        self.assertEqual(list(bbox_from_points(line.Coords.points)), [40, 20, 340, 145])
        self.assertEqual(
            [w.readingDirection for w in reversed(line.Word)],
            ["right-to-left", "left-to-right", "left-to-right"],
        )
        self.assertEqual(line.TextEquiv[0].Unicode, "מספר ABC 123")

    def test_existing_text_is_protected(self):
        source = region("<TextEquiv><Unicode>שמור</Unicode></TextEquiv>")
        with self.assertRaisesRegex(ValueError, "overwrite"):
            self.processor.process_page_pcgts(source, page_id="p")
        self.workspace.image_from_segment.assert_not_called()

    def test_non_text_page_untouched(self):
        source = template(
            '<ImageRegion id="drawing"><Coords points="0,0 300,0 300,150 0,150"/></ImageRegion>'
        )
        page, extract = self.recognize(source, document())
        extract.assert_not_called()
        self.assertEqual(page.ImageRegion[0].id, "drawing")

    def test_blank_page_and_unread(self):
        page, _ = self.recognize(template(), document())
        self.assertIsNone(page.ReadingOrder)
        doc = document()
        doc.unread = [Unread("page", "ocr_failed")]
        with self.assertRaisesRegex(RuntimeError, "ocr_failed"):
            self.recognize(template(), doc)

    def test_restore_environment_on_error(self):
        def fail(data, **kw):
            self.assertEqual(os.getenv("HEOCR_NO_UPDATE_CHECK"), "1")
            self.assertEqual(os.getenv("HF_HUB_OFFLINE"), "1")
            self.assertIsNone(kw["vlm"])
            raise RuntimeError("recognition failed")

        with (
            patch.dict(os.environ, {"HEOCR_NO_UPDATE_CHECK": "0"}),
            patch("heocr.extract", fail),
        ):
            os.environ.pop("HF_HUB_OFFLINE", None)
            with self.assertRaises(RuntimeError):
                self.processor.process_page_pcgts(template(), page_id="p")
            self.assertEqual(os.getenv("HEOCR_NO_UPDATE_CHECK"), "0")
            self.assertIsNone(os.getenv("HF_HUB_OFFLINE"))

    def test_resmgr_matches_pinned_heocr_releases(self):
        report = OcrdToolValidator.validate(self.processor.metadata_rawdict)
        self.assertTrue(report.is_valid, report.to_xml())
        releases = {m.url: m for m in MODELS.values() if m.bundled}
        resources = self.processor.ocrd_tool["resources"]
        self.assertEqual(len(resources), 4)
        for entry in resources:
            m = releases[entry["url"]]
            self.assertEqual(entry["size"], m.size)
            self.assertEqual(entry["name"], m.public_id + ".traineddata")
            self.assertIn(m.sha256, entry["description"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / resources[0]["name"]
            path.write_bytes(b"incorrect release")
            with patch.object(
                self.processor, "resolve_resource", return_value=str(path)
            ):
                with self.assertRaises(ModelError):
                    self.processor.parameter = {"model": path.name}


class WordGeometryTests(unittest.TestCase):
    def test_bidirectional_runs_and_repeated_words(self):
        image = Image.new("L", (300, 42), 255)
        boxes = list(word_boxes("שלום ABC 123 שלום", (0, 0, 300, 42), image))
        self.assertEqual([word for word, _ in boxes], ["שלום", "ABC", "123", "שלום"])
        self.assertEqual(
            [i for i, _ in sorted(enumerate(boxes), key=lambda p: p[1][1][0])],
            [3, 1, 2, 0],
        )

    def test_impossibly_narrow_line_fails(self):
        with self.assertRaises(ValueError):
            list(word_boxes("אב גד", (0, 0, 1, 4), Image.new("L", (1, 4))))
