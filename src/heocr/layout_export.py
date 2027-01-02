"""hOCR 1.2 and ALTO 4.4 views of the same logical, pixel-positioned text."""

from __future__ import annotations

import math
import re
from xml.etree.ElementTree import Element, SubElement, tostring

from heocr import __version__
from heocr.page_geometry import pages, union
from heocr.unread_pages import unread_runs

_ALTO = "http://www.loc.gov/standards/alto/ns-v4#"
_XHTML = "http://www.w3.org/1999/xhtml"
_CAPABILITIES = "ocr_page ocr_carea ocr_par ocr_line ocrx_word ocrp_dir ocrp_lang"
_INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def _xml(root):
    result = tostring(root, encoding="unicode")
    if _INVALID_XML.search(result):
        raise ValueError("The recognized text contains characters forbidden in XML 1.0")
    return result + "\n"


def _element(parent, tag, kind, key, box, **attributes):
    title = "bbox " + " ".join(map(str, box))
    return SubElement(parent, tag, {"class": kind, "id": key, "title": title}, **attributes)


def _languages(doc):
    """Use declared OCR languages as hints, without copying model or path names."""
    options = doc.options.get("ocr") or {}
    languages = {"heb": ("he", "Hebr"), "eng": ("en", "Latn")}
    return [languages[code] for code in options.get("lang", "heb").split("+") if code in languages]


def to_hocr(doc, source):
    languages = _languages(doc)
    root = Element("html", xmlns=_XHTML, dir="rtl" if doc._rtl else "ltr")
    if languages:
        root.set("lang", languages[0][0])
    head = SubElement(root, "head")
    SubElement(head, "title").text = "HeOCR"
    SubElement(head, "meta", charset="utf-8")
    SubElement(head, "meta", name="ocr-system", content=f"HeOCR {__version__}")
    capabilities = SubElement(head, "meta", name="ocr-capabilities", content=_CAPABILITIES)
    SubElement(head, "meta", name="ocr-langs", content=" ".join(lang for lang, _ in languages) or "unknown")
    SubElement(head, "meta", name="ocr-scripts", content=" ".join(script for _, script in languages) or "unknown")
    SubElement(head, "meta", name="ocr-number-of-pages", content=str(len(doc.pages)))
    body = SubElement(root, "body")
    for record, (index, width, height, regions) in zip(doc.pages, pages(doc, source), strict=True):
        page = _element(body, "div", "ocr_page", f"page_{index + 1}", (0, 0, width, height))
        title = f"{page.get('title')}; ppageno {index}"
        # Only advertise a measured scan resolution for the original pixel grid.
        dpi = record.signals.get("dpi")
        if (
            isinstance(dpi, (int, float))
            and math.isfinite(dpi)
            and round(dpi) > 0
            and "dpi_assumed" not in record.flags
            and "image_downscaled" not in record.flags
            and record.signals.get("pixels") == [width, height]
        ):
            title += f"; scan_res {round(dpi)} {round(dpi)}"
            capabilities.set("content", _CAPABILITIES + " ocrp_scan_res")
        page.set("title", title)
        for bi, lines in enumerate(regions, 1):
            key = f"{index + 1}_{bi}"
            box = union(line.box for line in lines)
            area = _element(page, "div", "ocr_carea", f"block_{key}", box)
            par = _element(area, "p", "ocr_par", f"par_{key}", box, dir=lines[0].direction)
            for li, (box, direction, words) in enumerate(lines, 1):
                line = _element(par, "span", "ocr_line", f"line_{key}_{li}", box, dir=direction)
                for wi, (text, rect) in enumerate(words, 1):
                    word = _element(line, "span", "ocrx_word", f"word_{key}_{li}_{wi}", rect)
                    word.text = text
                    if wi < len(words):
                        word.tail = " "
                line.tail = "\n"
    return "<!DOCTYPE html>\n" + _xml(root)


def _coords(box):
    x, y, right, bottom = box
    return dict(HPOS=str(x), VPOS=str(y), WIDTH=str(right - x), HEIGHT=str(bottom - y))


def to_alto(doc, source):
    languages = _languages(doc)
    root = Element("alto", xmlns=_ALTO, SCHEMAVERSION="4.4")
    description = SubElement(root, "Description")
    SubElement(description, "MeasurementUnit").text = "pixel"
    # The schema's place for a note on how a page was made: the page points at the step.
    unread = {}
    written = {page.index for page in doc.pages}
    for number, run in enumerate(unread_runs(doc), 1):
        reached = [index for index in range(run.first, run.last + 1) if index in written]
        if reached:
            step = SubElement(description, "Processing", ID=f"unread_{number}")
            SubElement(step, "processingStepDescription").text = run.sentence(hebrew=False)
            unread.update(dict.fromkeys(reached, step.get("ID")))
    order = SubElement(root, "ReadingOrder")
    layout = SubElement(root, "Layout")
    for index, width, height, regions in pages(doc, source):
        number = str(index + 1)
        page = SubElement(
            layout, "Page", ID=f"page_{number}", PHYSICAL_IMG_NR=number, WIDTH=str(width), HEIGHT=str(height)
        )
        if index in unread:
            page.set("PROCESSINGREFS", unread[index])
        if not regions:
            continue
        group = SubElement(order, "OrderedGroup", ID=f"order_{number}")
        space = SubElement(page, "PrintSpace", **_coords((0, 0, width, height)))
        for bi, lines in enumerate(regions, 1):
            key = f"{number}_{bi}"
            SubElement(group, "ElementRef", ID=f"ref_{key}", REF=f"block_{key}")
            box = union(line.box for line in lines)
            block = SubElement(space, "TextBlock", ID=f"block_{key}", BASEDIRECTION=lines[0].direction, **_coords(box))
            if len(languages) == 1:
                block.set("LANG", languages[0][0])
            for li, (box, direction, words) in enumerate(lines, 1):
                line = SubElement(block, "TextLine", ID=f"line_{key}_{li}", BASEDIRECTION=direction, **_coords(box))
                for wi, (text, rect) in enumerate(words, 1):
                    if wi > 1:
                        SubElement(line, "SP")
                    SubElement(line, "String", ID=f"word_{key}_{li}_{wi}", CONTENT=text, **_coords(rect))
    if not len(order):
        root.remove(order)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + _xml(root)
