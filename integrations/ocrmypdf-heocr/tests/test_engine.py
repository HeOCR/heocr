"""Offline tests using invented text and raster geometry only."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

from heocr.contract import Block, Cell, Document, Line, Page
from ocrmypdf._plugin_manager import get_plugin_manager
from ocrmypdf.exceptions import BadArgsError, SubprocessOutputError
from ocrmypdf.hocrtransform.hocr_parser import HocrParser
from PIL import Image

from ocrmypdf_heocr import HeOcrEngine, get_ocr_engine
from ocrmypdf_heocr.layout import render


def document(*blocks):
    return Document(
        "0" * 64,
        1,
        "png",
        "magic",
        pages=[Page(1, 300, 450, "T3", "ocr")],
        blocks=list(blocks),
    )


def nodes(xml, kind):
    return ET.fromstring(xml).findall(f".//*[@class='{kind}']")


def box(node):
    return tuple(map(int, node.get("title").split(";")[0].split()[1:]))


class EngineTests(unittest.TestCase):
    def test_hook_precedence(self):
        manager = get_plugin_manager(plugins=["ocrmypdf_heocr"])
        options = SimpleNamespace(languages=["heb"], ocr_engine="auto")
        self.assertIsInstance(manager.get_ocr_engine(options=options), HeOcrEngine)
        options.ocr_engine = "tesseract"
        self.assertNotIsInstance(manager.get_ocr_engine(options=options), HeOcrEngine)

    def test_only_hebrew_automatic_engine(self):
        options = SimpleNamespace(languages=["heb"])
        self.assertIsInstance(get_ocr_engine(options), HeOcrEngine)
        for languages in (["eng"], ["heb", "eng"], []):
            self.assertIsNone(get_ocr_engine(SimpleNamespace(languages=languages)))
        options.ocr_engine = "tesseract"
        self.assertIsNone(get_ocr_engine(options))
        self.assertIsNone(get_ocr_engine(None))

    def test_rtl_and_embedded_ltr_run(self):
        words = ["שלום", "ABC", "123", "עולם"]
        block = Block("text", lines=[Line(" ".join(words), [10, 20, 290, 40])])
        xml, text = render(document(block), (600, 1350), (144, 216))
        self.assertEqual(text.split(), words)
        self.assertEqual(box(nodes(xml, "ocr_line")[0]), (20, 60, 580, 120))
        tokens = nodes(xml, "ocrx_word")
        self.assertEqual([t.text for t in tokens], words)
        self.assertEqual(
            [t.text for t in sorted(tokens, key=box)], ["עולם", "ABC", "123", "שלום"]
        )

    def test_table_and_multiline_fallback(self):
        table = Block(
            "table",
            bbox=[5, 0, 280, 80],
            cells=[[Cell("שם"), Cell("גיל")], [Cell("יעל"), Cell("32")]],
        )
        cell = Cell("אחד\nשניים", bbox=[15, 80, 250, 140])
        xml, text = render(
            document(table, Block("table", cells=[[cell]])), (300, 450), (72, 72)
        )
        self.assertEqual(text, "שם גיל\nיעל 32\nאחד\nשניים")
        self.assertEqual(
            [box(t) for t in nodes(xml, "ocr_line")],
            [
                (5, 0, 280, 40),
                (5, 40, 280, 80),
                (15, 80, 250, 110),
                (15, 110, 250, 140),
            ],
        )

    def test_bounds_and_unplaced_text(self):
        for bbox in (None, [7, 3, 7, 9], [301, 5, 390, 8]):
            with self.assertRaises(ValueError):
                render(document(Block("text", "שלום", bbox=bbox)), (300, 450), (72, 72))
        xml, _ = render(
            document(Block("text", "שלום", bbox=[-1, 0, 350, 12])), (300, 450), (72, 72)
        )
        self.assertEqual(box(nodes(xml, "ocr_line")[0]), (0, 0, 300, 12))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raster, self.hocr, self.sidecar = [
            Path(tmp.name) / name for name in ("in.png", "page.hocr", "page.txt")
        ]
        Image.new("L", (600, 900), 255).save(self.raster, dpi=(144, 144))

    def generate(self):
        HeOcrEngine.generate_hocr(self.raster, self.hocr, self.sidecar, None)

    def test_round_trip_through_ocrmypdf_parser(self):
        sentences = ["אחד <שניים> & שלוש", "עוד שורה"]
        doc = document(
            Block(
                "text",
                lines=[
                    Line(s, [10, 20 + i * 30, 250, 40 + i * 30])
                    for i, s in enumerate(sentences)
                ],
            )
        )
        doc.unread.append(SimpleNamespace(reason="ocr_short_for_ink"))

        def extract(path, **kwargs):
            self.assertEqual(path, self.raster)
            self.assertEqual(kwargs["ocr_lang"], "heb")
            self.assertIsNone(kwargs["vlm"])
            self.assertEqual(os.getenv("HF_HUB_OFFLINE"), "1")
            return doc

        with (
            patch("ocrmypdf_heocr.heocr.extract", extract),
            self.assertLogs("ocrmypdf_heocr", "WARNING"),
        ):
            self.generate()
        self.assertEqual(self.sidecar.read_text(encoding="utf8"), "\n".join(sentences))
        page = HocrParser(self.hocr).parse()
        self.assertEqual(len(page.children), 2)
        for p, expected in zip(page.children, sentences):
            line = p.children[0]
            self.assertEqual(line.direction, "rtl")
            self.assertEqual([w.text for w in line.children], expected.split())
        self.assertIn("scan_res 144 144", self.hocr.read_text(encoding="utf8"))

    def test_blank_is_not_failure(self):
        with patch("ocrmypdf_heocr.heocr.extract", return_value=document()):
            self.generate()
        self.assertFalse(HocrParser(self.hocr).parse().children)
        self.assertEqual(self.sidecar.read_bytes(), b"")

    def test_failure_does_not_become_blank(self):
        doc = document()
        doc.unread.append(SimpleNamespace(reason="ocr_failed"))
        with (
            patch("ocrmypdf_heocr.heocr.extract", return_value=doc),
            self.assertRaises(SubprocessOutputError),
        ):
            self.generate()
        self.assertFalse(self.hocr.exists())
        with self.assertRaises(BadArgsError):
            HeOcrEngine.generate_pdf(self.raster, None, None, None)

    def test_restore_offline_settings_on_exception(self):
        with (
            patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}),
            patch("ocrmypdf_heocr.heocr.extract", side_effect=RuntimeError),
        ):
            os.environ.pop("HEOCR_NO_UPDATE_CHECK", None)
            with self.assertRaises(RuntimeError):
                self.generate()
            self.assertEqual(os.getenv("HF_HUB_OFFLINE"), "0")
            self.assertIsNone(os.getenv("HEOCR_NO_UPDATE_CHECK"))
