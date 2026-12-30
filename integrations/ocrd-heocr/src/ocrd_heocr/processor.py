"""Recognize PAGE text in an OCR-D workspace using local HeOCR models."""

from __future__ import annotations

import os
import unicodedata
from io import BytesIO, StringIO
from itertools import count
from pathlib import Path
from threading import Lock

import click
import heocr
from heocr.models import resolve
from lxml import etree
from ocrd import Processor
from ocrd.decorators import ocrd_cli_options, ocrd_cli_wrap_processor
from ocrd.processor import OcrdPageResult
from ocrd_models.ocrd_page import (
    OcrdPage,
    OrderedGroupType,
    ReadingOrderType,
    RegionRefIndexedType,
    TextEquivType,
    TextLineType,
    TextRegionType,
    WordType,
)

from .geometry import coordinates, word_boxes

_lock = Lock()
RTL = "right-to-left"
LTR = "left-to-right"


def _read(image, transform, model, psm):
    # OCR-D supplies a PIL crop and its affine transform. HeOCR accepts PNG
    # bytes, so no page or transcript needs to be written outside the workspace.
    buf = BytesIO()
    dpi = transform.get("DPI") or 300
    image.save(buf, format="PNG", dpi=(dpi, dpi))
    options = dict(
        ocr_lang="heb",
        ocr_psm=psm,
        vlm=None,
        ocr_try_turns=False,
        ocr_straighten_photos=False,
        ocr_photo_pieces=False,
    )
    if model:
        options.update(ocr_model=model, ocr_line_reader=False)
    offline = {"HEOCR_NO_UPDATE_CHECK": "1", "HF_HUB_OFFLINE": "1"}
    with _lock:
        previous = {key: os.environ.get(key) for key in offline}
        try:
            os.environ.update(offline)
            return heocr.extract(buf.getvalue(), **options)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _spans(block):
    if block.cells:
        # PAGE text lines are not a table-structure format. Use each cell's
        # own geometry if available, otherwise one band per row.
        for i, row in enumerate(block.cells):
            cells = [c for c in row if c.text.strip()]
            if any(c.bbox is None for c in cells):
                if block.bbox is None:
                    raise ValueError("HeOCR table has no coordinates")
                x, y, r, b = block.bbox
                step = (b - y) / len(block.cells)
                yield (
                    " ".join(c.text for c in cells),
                    (x, y + i * step, r, y + (i + 1) * step),
                    block.direction,
                )
            else:
                for c in cells:
                    yield c.text, c.bbox, c.direction
    elif block.lines:
        for line in block.lines:
            yield line.text, line.bbox, line.direction
    else:
        yield block.text, block.bbox, block.direction


def _lines(block, page, image):
    sx, sy = image.width / page.width, image.height / page.height
    for text, box, direction in _spans(block):
        if not text.strip():
            continue
        if box is None:
            raise ValueError("HeOCR text is missing a line box")
        x, y, r, b = box
        parts = text.splitlines()
        dy = (b - y) / len(parts)
        for i, part in enumerate(parts):
            if not part.strip():
                continue
            rect = (
                max(0, round(x * sx)),
                max(0, round((y + i * dy) * sy)),
                min(image.width, round(r * sx)),
                min(image.height, round((y + (i + 1) * dy) * sy)),
            )
            if rect[0] >= rect[2] or rect[1] >= rect[3]:
                raise ValueError("Invalid HeOCR line coordinates")
            yield " ".join(part.split()), rect, LTR if direction == "ltr" else RTL


def _union(boxes):
    x, y, r, b = zip(*boxes)
    return min(x), min(y), max(r), max(b)


def _word_direction(word, fallback):
    # Keep a Latin word or a number readable inside a Hebrew line.
    for char in word:
        bidi = unicodedata.bidirectional(char)
        if bidi in {"R", "AL"}:
            return RTL
        if bidi == "L":
            return LTR
    return LTR if any(c.isdecimal() for c in word) else fallback


def _annotate(line, span, image, transform, new_id):
    text, rect, direction = span
    line.set_readingDirection(direction)
    words = [
        WordType(
            id=new_id("w"),
            readingDirection=_word_direction(word, direction),
            Coords=coordinates(box, image, transform, line.Coords),
            TextEquiv=[TextEquivType(Unicode=word)],
        )
        for word, box in word_boxes(text, rect, image, rtl=direction == RTL)
    ]
    # OCR-D reverses the Word children of an RTL line when deriving its
    # TextEquiv. Store them accordingly, never reverse text inside a word.
    line.set_Word(words[::-1] if direction == RTL else words)
    line.set_TextEquiv([TextEquivType(Unicode=text)])


def _populate(region, spans, image, transform, new_id):
    for span in spans:
        coords = coordinates(span[1], image, transform, region.Coords)
        line = TextLineType(id=new_id("l"), Coords=coords)
        _annotate(line, span, image, transform, new_id)
        region.add_TextLine(line)
    _join(region)


def _join(region):
    region.set_readingDirection(RTL)
    region.set_textLineOrder("top-to-bottom")
    if region.TextLine:
        text = "\n".join(line.TextEquiv[0].Unicode or "" for line in region.TextLine)
        region.set_TextEquiv([TextEquivType(Unicode=text)])


class _InterchangePage(OcrdPage):
    """Use the default PAGE namespace for readers that look up literal tag names."""

    def export(self, outfile, *args, **kwargs):
        # OCR-D adds its ID and metadata after recognition. Keep its serializer
        # and change only namespace bindings, never prefixes inside user text.
        buffer = StringIO()
        self._pcgts.export(buffer, *args, **kwargs)
        root = etree.fromstring(buffer.getvalue().encode(), etree.XMLParser(resolve_entities=False, no_network=True))
        page_ns = etree.QName(root).namespace
        nsmap = {None: page_ns, **{k: v for k, v in root.nsmap.items() if v != page_ns}}
        result = etree.Element(root.tag, attrib=root.attrib, nsmap=nsmap)
        result.text = root.text
        result.extend(root)
        outfile.write(etree.tostring(result, encoding="unicode"))


class HeOcrRecognize(Processor):
    @property
    def executable(self):
        return "ocrd-heocr-recognize"

    def setup(self):
        self.model = None
        name = self.parameter["model"]
        if name != "auto":
            path = Path(self.resolve_resource(name)).absolute()
            # HeOCR checks a recognized release filename against its SHA-256.
            _, _, release = resolve(str(path))
            if release is None or release.url.rsplit("/", 1)[-1] != name:
                raise ValueError("Expected a registered HeOCR model")
            self.model = str(path)

    def _blocks(self, image, transform, psm):
        doc = _read(image, transform, self.model, psm)
        if len(doc.pages) != 1:
            raise ValueError("Expected exactly one HeOCR raster page")
        for item in doc.unread:
            if item.reason in {
                "ocr_failed",
                "ocr_call_failed",
                "ocr_route_unavailable",
                "time_limit",
            }:
                raise RuntimeError(f"HeOCR failed ({item.reason})")
            self.logger.warning("HeOCR reported an unread region (%s)", item.reason)
        for block in doc.blocks:
            spans = list(_lines(block, doc.pages[0], image))
            if spans:
                yield spans

    def _page(self, page, image, transform, new_id):
        order = OrderedGroupType(id=new_id("order"))
        border = page.Border.Coords if page.Border else None
        for index, spans in enumerate(self._blocks(image, transform, 3)):
            bounds = _union(span[1] for span in spans)
            region = TextRegionType(
                id=new_id("r"),
                primaryLanguage="Hebrew",
                Coords=coordinates(bounds, image, transform, border),
            )
            _populate(region, spans, image, transform, new_id)
            page.add_TextRegion(region)
            order.add_RegionRefIndexed(
                RegionRefIndexedType(index=index, regionRef=region.id)
            )
        if order.RegionRefIndexed:
            page.set_ReadingOrder(ReadingOrderType(OrderedGroup=order))
            page.set_readingDirection(RTL)
            page.set_textLineOrder("top-to-bottom")

    def _region(self, region, image, transform, new_id):
        if not self.parameter["overwrite"] and (
            region.TextEquiv
            or any(line.Word or line.TextEquiv for line in region.TextLine)
        ):
            raise ValueError(
                "Existing transcription or words. Set overwrite=true to replace them in the output."
            )
        crop, coords = self.workspace.image_from_segment(region, image, transform)
        if not region.TextLine:
            spans = [s for block in self._blocks(crop, coords, 6) for s in block]
            if not spans:
                self.logger.warning("HeOCR found no text in an input text region")
            region.set_TextEquiv([])
            _populate(region, spans, crop, coords, new_id)
            return
        for line in region.TextLine:
            raster, mapping = self.workspace.image_from_segment(line, crop, coords)
            spans = [s for block in self._blocks(raster, mapping, 7) for s in block]
            if not spans:
                self.logger.warning("HeOCR found no text in an input line")
                line.set_Word([])
                line.set_TextEquiv([TextEquivType(Unicode="")])
                continue
            span = (
                " ".join(s[0] for s in spans),
                _union(s[1] for s in spans),
                spans[0][2],
            )
            _annotate(line, span, raster, mapping, new_id)
        _join(region)

    def process_page_pcgts(self, *input_pcgts, page_id=None):
        (pcgts,) = input_pcgts
        page = pcgts.get_Page()
        image, transform, _ = self.workspace.image_from_page(page, page_id)
        existing = set(pcgts.etree.xpath("//@id"))
        serial = count(1)

        def new_id(kind):
            while True:
                candidate = f"heocr_{kind}_{next(serial)}"
                if candidate not in existing:
                    return candidate

        if not page.get_AllRegions():
            self._page(page, image, transform, new_id)
        else:
            for region in page.get_AllRegions(classes=["Text"], order="reading-order"):
                if not any(
                    child is not region
                    for child in region.get_AllRegions(classes=["Text"])
                ):
                    self._region(region, image, transform, new_id)
        return OcrdPageResult(_InterchangePage(pcgts, pcgts.etree, pcgts.mapping, pcgts.revmap))


@click.command()
@ocrd_cli_options
def cli(*args, **kwargs):
    return ocrd_cli_wrap_processor(HeOcrRecognize, *args, **kwargs)
