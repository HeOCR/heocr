"""Render the requested regions and map HeOCR lines back to Docling page space."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from io import BytesIO
from threading import Lock
from typing import ClassVar, Literal

import heocr
from docling.datamodel.base_models import Page
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import OcrMode, OcrOptions
from docling.exceptions import OcrLanguageNotSupportedError
from docling.models.base_ocr_model import BaseOcrModel
from docling.utils.ocr_language import OcrLanguage, OcrLanguageSupport
from docling.utils.profiling import TimeRecorder
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import BoundingRectangle, TextCell, TextDirection
from PIL import Image

from .columns import order_columns

_log = logging.getLogger(__name__)
_lock = Lock()


class HeOcrOptions(OcrOptions):
    kind: ClassVar[Literal["heocr"]] = "heocr"
    lang: list[str] = ["heb"]
    rtl_columns: bool = True


def _recognize(image: Image.Image, scale: float) -> heocr.Document:
    # The public raster API accepts encoded bytes. Avoid temporary page files
    # and any secondary rotation or warping of Docling's coordinate frame.
    buffer = BytesIO()
    image.save(buffer, format="PNG", dpi=(72 * scale, 72 * scale))
    offline = {"HEOCR_NO_UPDATE_CHECK": "1", "HF_HUB_OFFLINE": "1"}
    with _lock:
        previous = {key: os.environ.get(key) for key in offline}
        try:
            os.environ.update(offline)
            return heocr.extract(
                buffer.getvalue(),
                ocr_lang="heb",
                vlm=None,
                ocr_try_turns=False,
                ocr_straighten_photos=False,
                ocr_photo_pieces=False,
            )
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _spans(block):
    if block.cells:
        for index, row in enumerate(block.cells):
            cells = [cell for cell in row if cell.text.strip()]
            if any(cell.bbox is None for cell in cells):
                if not block.bbox:
                    raise ValueError("Missing HeOCR table bounds")
                x0, y0, x1, y1 = block.bbox
                dy = (y1 - y0) / len(block.cells)
                yield (
                    " ".join(c.text for c in cells),
                    (x0, y0 + index * dy, x1, y0 + (index + 1) * dy),
                    block.direction,
                )
            else:
                for cell in cells:
                    yield cell.text, cell.bbox, cell.direction
    elif block.lines:
        for line in block.lines:
            yield line.text, line.bbox, line.direction
    else:
        yield block.text, block.bbox, block.direction


def _cells(doc: heocr.Document, region: BoundingBox) -> Iterable[TextCell]:
    if len(doc.pages) != 1:
        raise ValueError("Expected a single HeOCR raster page")
    for item in doc.unread:
        if item.reason in {
            "ocr_failed",
            "ocr_call_failed",
            "ocr_route_unavailable",
            "time_limit",
        }:
            raise RuntimeError(f"HeOCR could not read a region ({item.reason})")
        _log.warning("HeOCR reported an unread region (%s)", item.reason)

    # Scale the reported page independently on each axis, accounting for
    # pixel rounding, render DPI and nonzero region offsets.
    page = doc.pages[0]
    sx, sy = region.width / page.width, region.height / page.height
    for block in doc.blocks:
        score = (block.ocr or {}).get("mean_confidence")
        for text, coords, direction in _spans(block):
            if not text.strip():
                continue
            if coords is None:
                raise ValueError("Missing bounds for recognized text")
            x0, y0, x1, y1 = coords
            box = BoundingBox(
                l=max(region.l, region.l + x0 * sx),
                t=max(region.t, region.t + y0 * sy),
                r=min(region.r, region.l + x1 * sx),
                b=min(region.b, region.t + y1 * sy),
                coord_origin=CoordOrigin.TOPLEFT,
            )
            if box.r <= box.l or box.b <= box.t:
                raise ValueError("Empty or off-page HeOCR text box")
            yield TextCell(
                index=0,
                text=text,
                orig=text,
                from_ocr=True,
                confidence=score / 100 if score is not None else 0.0,
                rect=BoundingRectangle.from_bounding_box(box),
                text_direction=TextDirection.LEFT_TO_RIGHT
                if direction == "ltr"
                else TextDirection.RIGHT_TO_LEFT,
            )


class HeOcrModel(BaseOcrModel):
    options: HeOcrOptions

    @classmethod
    def get_options_type(cls) -> type[HeOcrOptions]:
        return HeOcrOptions

    def supported_ocr_languages(self) -> OcrLanguageSupport:
        return OcrLanguageSupport(bcp47=["he"], native=["heb", "he"])

    def map_ocr_language(self, language: OcrLanguage) -> str:
        if language.native in ("heb", "he") or language.bcp47() == "he-Hebr":
            return "heb"
        raise OcrLanguageNotSupportedError(
            "HeOCR", language.tag(), supported=self.supported_ocr_languages()
        )

    def _recognize_page(self, page: Page, conv_res: ConversionResult) -> None:
        backend = page._backend
        assert backend is not None and page.size is not None
        size = page.size
        # One raster gives the reader both sides of the gutter. Keep
        # Docling's region selection and native-cell protection on mixed PDFs.
        if (
            self.options.mode == OcrMode.DEFAULT
            and not page.cells
            and any(
                box.area() >= 0.5 * size.width * size.height
                for box in backend.get_bitmap_rects()
            )
        ):
            regions = [
                BoundingBox(
                    l=0,
                    t=0,
                    r=size.width,
                    b=size.height,
                    coord_origin=CoordOrigin.TOPLEFT,
                )
            ]
        else:
            regions = self.get_ocr_rects(page)

        cells = []
        for region in regions:
            region = region.to_top_left_origin(size.height)
            if region.area() <= 0:
                continue
            image = backend.get_page_image(scale=self.options.scale, cropbox=region)
            cells.extend(_cells(_recognize(image, self.options.scale), region))
        replace_native = self.options.mode == OcrMode.FULL_PAGE or (
            self.options.replace_broken_text_layer and page._broken_text_layer
        )
        if cells and self.options.rtl_columns and (replace_native or not page.cells):
            order_columns(page, cells)
        self.post_process_cells(cells, page, conv_res)

    def __call__(
        self, conv_res: ConversionResult, page_batch: Iterable[Page]
    ) -> Iterable[Page]:
        if not self.enabled:
            yield from page_batch
            return
        self.resolve_ocr_languages()
        for page in page_batch:
            if page._backend is not None and page._backend.is_valid():
                with TimeRecorder(conv_res, "ocr"):
                    self._recognize_page(page, conv_res)
            yield page
