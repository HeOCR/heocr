"""CPU-only fixtures. No external OCR executable, model downloads or files."""

import os
import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import (
    Cluster,
    ConfidenceReport,
    LayoutPrediction,
    Page,
)
from docling.datamodel.pipeline_options import LayoutPostprocessorOptions, OcrMode
from docling.exceptions import OcrLanguageNotSupportedError
from docling.models.factories import get_ocr_factory
from docling.utils.layout_postprocessor import LayoutPostprocessor
from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel, Size
from docling_core.types.doc.page import TextDirection
from heocr.contract import Block, Cell, Document, Line, Unread
from heocr.contract import Page as HePage
from PIL import Image

from docling_heocr import HeOcrModel, HeOcrOptions
from docling_heocr.engine import _cells


def engine(enabled=True, **options):
    return HeOcrModel(
        enabled=enabled,
        artifacts_path=None,
        options=HeOcrOptions(**options),
        accelerator_options=AcceleratorOptions(device="cpu"),
    )


def box(left=0, top=0, right=300, bottom=400):
    return BoundingBox(
        l=left, t=top, r=right, b=bottom, coord_origin=CoordOrigin.TOPLEFT
    )


def scan():
    page = Page(page_no=1, size=Size(width=300, height=400))
    page._backend = Mock()
    page._backend.is_valid.return_value = True
    page._backend.get_bitmap_rects.return_value = [box()]
    page._backend.get_page_image.return_value = Image.new("RGB", (900, 1200), "white")
    return page


def result():
    return SimpleNamespace(confidence=ConfidenceReport(), timings={})


def doc(*blocks):
    return Document(
        "0" * 64,
        1,
        "png",
        "magic",
        pages=[HePage(1, 300, 400, "T3", "ocr")],
        blocks=list(blocks),
    )


def text(*lines):
    return doc(Block("text", lines=list(lines), ocr={"mean_confidence": 82}))


class EngineTests(unittest.TestCase):
    def test_installed_entry_point_and_opt_in(self):
        self.assertNotIn(
            "heocr", get_ocr_factory(allow_external_plugins=False).registered_kind
        )
        factory = get_ocr_factory(allow_external_plugins=True)
        options = factory.create_options("heocr")
        self.assertIsInstance(options, HeOcrOptions)
        self.assertEqual(options.lang, ["heb"])
        self.assertIsInstance(
            factory.create_instance(
                options=options,
                enabled=True,
                artifacts_path=None,
                accelerator_options=AcceleratorOptions(),
            ),
            HeOcrModel,
        )

    def test_language_mapping(self):
        for lang in ["heb", "he", "iso:he", "iso:he-IL"]:
            self.assertEqual(engine(lang=[lang]).resolve_ocr_languages(), ["heb"])
        with self.assertRaises(OcrLanguageNotSupportedError):
            engine(lang=["eng"]).resolve_ocr_languages()

    def test_disabled_and_invalid_pages_are_passed_through(self):
        page = scan()
        self.assertEqual(list(engine(False)(result(), [page])), [page])
        page._backend.is_valid.assert_not_called()
        page._backend.is_valid.return_value = False
        self.assertEqual(list(engine()(result(), [page])), [page])
        page._backend.get_page_image.assert_not_called()

    def test_region_pixels_and_coordinates(self):
        page = scan()
        model = engine(scale=2, mode=OcrMode.LAYOUT_REGIONS)
        region = box(30, 50, 180, 150)
        page.predictions.layout = LayoutPrediction(
            clusters=[Cluster(id=0, label=DocItemLabel.TEXT, bbox=region)]
        )
        backend = page._backend
        backend.get_page_image.return_value = Image.new("L", (300, 200))

        def read(data, **kwargs):
            with Image.open(BytesIO(data)) as raster:
                self.assertEqual(raster.size, (300, 200))
                self.assertAlmostEqual(raster.info["dpi"][0], 144, places=1)
            self.assertIsNone(kwargs["vlm"])
            self.assertEqual(kwargs["ocr_lang"], "heb")
            self.assertEqual(os.getenv("HF_HUB_OFFLINE"), "1")
            self.assertEqual(os.getenv("HEOCR_NO_UPDATE_CHECK"), "1")
            return text(
                Line("סכום 42 ₪", [20, 40, 280, 120]),
                Line("A12", [30, 150, 270, 200], "ltr"),
            )

        res = result()
        # Keep the rectangle exact across the SciPy/OpenCV dilation backends.
        with (
            patch(
                "docling.models.base_ocr_model.BaseOcrModel.DEFAULT_DILATION_SIZE", 0
            ),
            patch("heocr.extract", read),
        ):
            list(model(res, [page]))
        backend.get_page_image.assert_called_once_with(scale=2, cropbox=region)
        first, second = page.cells
        self.assertEqual(first.text, "סכום 42 ₪")
        self.assertEqual(first.orig, first.text)
        self.assertTrue(first.from_ocr)
        self.assertEqual(first.text_direction, TextDirection.RIGHT_TO_LEFT)
        self.assertEqual(second.text_direction, TextDirection.LEFT_TO_RIGHT)
        self.assertEqual(first.rect.to_bounding_box(), box(40, 60, 170, 80))
        self.assertEqual([first.index, second.index], [0, 1])
        self.assertAlmostEqual(res.confidence.pages[1].ocr_score, 0.82)

    def test_native_text_wins_over_ocr_overlap(self):
        page = scan()
        model = engine()
        native = next(_cells(text(Line("מקורי", [0, 0, 120, 30])), box()))
        native.from_ocr = False
        model.post_process_cells([native], page, result())
        with (
            patch.object(model, "get_ocr_rects", return_value=[box()]),
            patch(
                "heocr.extract",
                return_value=text(
                    Line("כפול", [5, 2, 116, 29]), Line("סריקה", [0, 60, 120, 90])
                ),
            ),
        ):
            list(model(result(), [page]))
        self.assertEqual([c.text for c in page.cells], ["מקורי", "סריקה"])
        with patch("heocr.extract", return_value=text(Line("מחליף", [5, 2, 116, 29]))):
            list(engine(mode=OcrMode.FULL_PAGE)(result(), [page]))
        self.assertEqual([c.text for c in page.cells], ["מחליף"])

    def test_blank_and_unread_regions(self):
        self.assertEqual(list(_cells(doc(), box())), [])
        unread = doc()
        unread.unread.append(Unread("page", "ocr_short_for_ink"))
        with self.assertLogs("docling_heocr", "WARNING"):
            list(_cells(unread, box()))
        unread.unread = [Unread("page", "ocr_failed")]
        with self.assertRaises(RuntimeError):
            list(_cells(unread, box()))

    def test_bounds_and_table_fallback(self):
        table = Block(
            "table",
            cells=[[Cell("א"), Cell("ב")], [Cell("ג"), Cell("ד")]],
            bbox=[-5, 20, 305, 80],
        )
        cells = list(_cells(doc(table), box()))
        self.assertEqual([c.text for c in cells], ["א ב", "ג ד"])
        self.assertEqual(cells[1].rect.to_bounding_box(), box(0, 50, 300, 80))
        for coords in (None, [400, 50, 460, 120]):
            with self.assertRaises(ValueError):
                list(_cells(doc(Block("text", text="חסר", bbox=coords)), box()))

    def test_restore_environment_on_failure(self):
        with (
            patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}),
            patch("heocr.extract", side_effect=RuntimeError),
        ):
            os.environ.pop("HEOCR_NO_UPDATE_CHECK", None)
            with self.assertRaises(RuntimeError):
                list(engine()(result(), [scan()]))
            self.assertEqual(os.getenv("HF_HUB_OFFLINE"), "0")
            self.assertIsNone(os.getenv("HEOCR_NO_UPDATE_CHECK"))


class ColumnTests(unittest.TestCase):
    def columns(self, count=2, rtl_columns=True, label=DocItemLabel.TEXT):
        page = scan()
        clusters = [Cluster(id=0, label=DocItemLabel.TITLE, bbox=box(15, 10, 285, 32))]
        lines = [Line("כותרת", [15, 10, 285, 32])]
        # Force row-major, left-first input with non-aligned tops.
        for i in range(count):
            clusters.append(
                Cluster(id=i + 1, label=label, bbox=box(i * 100, 40, i * 100 + 92, 150))
            )
        for j in range(3):
            for i in range(count):
                y = 45 + 32 * j + i
                lines.append(
                    Line(f"טור {i} שורה {j}", [i * 100 + 2, y, i * 100 + 90, y + 22])
                )
        page.predictions.layout = LayoutPrediction(clusters=clusters)
        with patch("heocr.extract", return_value=text(*lines)):
            list(engine(rtl_columns=rtl_columns)(result(), [page]))
        return page, lines

    def test_two_and_three_columns_through_docling_layout(self):
        for count in [2, 3]:
            page, lines = self.columns(count)
            original = {line.text: box(*line.bbox) for line in lines}
            expected = [
                f"טור {i} שורה {j}" for i in reversed(range(count)) for j in range(3)
            ]
            self.assertEqual([c.text for c in page.cells], ["כותרת", *expected])
            self.assertEqual([c.index for c in page.cells], list(range(len(lines))))
            for c in page.cells:
                self.assertEqual(c.rect.to_bounding_box(), original[c.text])
            final = LayoutPostprocessor(
                page, page.predictions.layout.clusters, LayoutPostprocessorOptions()
            ).postprocess()
            self.assertEqual(len(final), 2)
            prose = next(c for c in final if c.label == DocItemLabel.TEXT)
            self.assertEqual([c.text for c in prose.cells], expected)

    def test_separate_stories_around_a_spanning_heading(self):
        page = scan()
        lines = []
        clusters = []
        expected = []
        for y in (10, 180):
            if y == 180:
                lines.append(Line("כותרת ביניים", [20, 115, 280, 140]))
                # A full-width line can be classified as ordinary text.
                clusters.append(
                    Cluster(id=2, label=DocItemLabel.TEXT, bbox=box(20, 115, 280, 140))
                )
                expected.append("כותרת ביניים")
            for x in (5, 155):
                clusters.append(
                    Cluster(
                        id=len(clusters),
                        label=DocItemLabel.TEXT,
                        bbox=box(x, y, x + 120, y + 65),
                    )
                )
                for offset in (0, 40):
                    lines.append(
                        Line(
                            f"שורה {x} {y + offset}",
                            [x, y + offset, x + 120, y + offset + 20],
                        )
                    )
            expected.extend(
                f"שורה {x} {y + offset}" for x in (155, 5) for offset in (0, 40)
            )
        page.predictions.layout = LayoutPrediction(clusters=clusters)
        with patch("heocr.extract", return_value=text(*lines)):
            list(engine()(result(), [page]))
        self.assertEqual([c.text for c in page.cells], expected)
        self.assertEqual(len(page.predictions.layout.clusters), 3)

    def test_staggered_paragraphs_are_not_columns(self):
        page = scan()
        lines = [
            Line("התחלה", [10, 10, 110, 25]),
            Line("המשך", [10, 40, 110, 55]),
            Line("פסקה אחרת", [170, 100, 280, 115]),
            Line("סוף", [170, 135, 280, 155]),
        ]
        with patch("heocr.extract", return_value=text(*lines)):
            list(engine()(result(), [page]))
        self.assertEqual([c.text for c in page.cells], [line.text for line in lines])

    def test_tables_and_opt_out_keep_their_layout(self):
        for opts in ({"rtl_columns": False}, {"label": DocItemLabel.TABLE}):
            page, lines = self.columns(**opts)
            self.assertEqual(len(page.predictions.layout.clusters), 3)
            self.assertEqual(
                [c.text for c in page.cells], [line.text for line in lines]
            )
