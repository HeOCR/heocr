"""Add a selectable, invisible Unicode layer with the PDFium editing API."""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import re
import tempfile
from contextlib import closing
from io import BytesIO
from pathlib import Path

from heocr.ocr.bidi import _reorder
from heocr.page_geometry import _direction, _spans, _word_boxes, union
from heocr.pdf import search_font
from heocr.pdf.search_delta import compact
from heocr.pdf.pdfium_lock import PDFIUM


def _located_words(line, text, box):
    """Use complete word positions where available, including confirmed digit boxes."""
    if line is None or not box or text != line.text:
        return
    words = line._form_grid_words
    if len(words) > 1 and [word for word, _ in words] == text.split():
        # Detector coordinates are pixels. Map their envelope to the recorded line.
        left, top, right, bottom = union(rect for _, rect in words)
        if right > left and bottom > top:
            x, y, r, b = box
            sx, sy = (r - x) / (right - left), (b - y) / (bottom - top)
            for word, (l, t, u, v) in words:
                yield word, (x + (l - left) * sx, y + (t - top) * sy, x + (u - left) * sx, y + (v - top) * sy)
            return
    if not (line.number_boxes or line.words) or "\n" in text:
        return
    positions = {(w["start"], w["end"]): w["bbox"] for w in [*(line.words or []), *(line.number_boxes or [])]
                 if w.get("bbox") and text[w["start"]:w["end"]] == w["text"]}
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    if not positions.keys() & set(spans) or box[2] - box[0] < len(spans):
        return
    fallback = _word_boxes(text, box, None, line.direction)
    for span, (word, rect) in zip(spans, fallback):
        yield word, positions.get(span, rect)


def _pieces(block):
    if not block.cells:
        for i, (text, box, direction) in enumerate(_spans(block)):
            words = list(_located_words(block.lines[i] if block.lines else None, text, box))
            if words:
                for word, rect in words:
                    yield word, rect, direction, f"w{i}"
            else:
                yield text, box, direction, "-"
        return
    for i, row in enumerate(block.cells):
        for j, cell in enumerate(row):
            if not cell.text.strip():
                continue
            box = cell.bbox
            if box is None and block.bbox:
                x, y, right, bottom = block.bbox
                step = (bottom - y) / len(block.cells)
                col = len(row) - 1 - j if block.direction != "ltr" else j
                width = (right - x) / len(row)
                box = x + col * width, y + i * step, x + (col + 1) * width, y + (i + 1) * step
            yield cell.text, box, cell.direction, f"{i},{j},{len(block.cells)},{len(row)}"


_POINT = r"[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]"
_RLM, _LRM = "\u200f", "\u200e"


def _glyphs(logical, rtl):
    """Visual glyphs for an invisible line, with their ToUnicode spellings."""
    visual, order = _reorder(logical, rtl, pair_brackets=True, base_first=False)
    # Some viewers mirror brackets again during extraction, others never
    # mirror them. Keep the logical bracket and isolate it from the RTL run.
    visual = "".join(_RLM + logical[i] + _LRM if c != logical[i] else c
                     for c, i in zip(visual, order))
    # PDFium treats a group of points as one weak run. Keep point order
    # within the group, without reversing the digits inside a date.
    visual = re.sub(_POINT + "{2,}", lambda m: m[0][::-1], visual)
    if rtl:
        # A comma or full stop and adjacent digits/points would otherwise
        # form one left-to-right run. Separators inside numbers stay put.
        visual = re.sub(r"([.,:/-])(?=" + _POINT + ")", r"\1" + _RLM, visual)
        visual = re.sub(r"(?<![0-9])([.,:/-])(?=[0-9])", r"\1" + _RLM, visual)
        visual = re.sub(r"(?<=[0-9])([.,:/-])(?![0-9])", _RLM + r"\1", visual)

    # PDF.js delays measuring a gap until the next non-combining glyph.
    # A small space before a point avoids a second, inferred space between
    # the point and its base. At the start of the visual line a directional
    # space also keeps the first point from attaching to the preceding line.
    # Mapping the entire cluster to a single CID would make PDFKit and
    # PDFium disagree about which side of the letter the points belong on.
    if re.match(_POINT, visual):
        yield " " + _RLM, search_font.SMALL_SPACE
    for i, char in enumerate(visual):
        if char == " ":
            yield char, search_font.SMALL_SPACE if re.match(_POINT, visual[i + 1:i + 2]) else search_font.SPACE
        elif char in (_RLM, _LRM):
            yield char, search_font.DIRECTION
        else:
            yield char, search_font.LETTER


def _lines(blocks):
    for group, block in enumerate(blocks):
        if block.kind == "figure":
            continue
        for text, box, direction, cell in _pieces(block):
            if not text.strip() and not (block.lines and box):
                continue
            if not box or not all(map(math.isfinite, box)):
                raise ValueError("Searchable PDF needs a position for each line of text")
            x, y, right, bottom = box
            lines = text.splitlines() or [""]
            step = (bottom - y) / len(lines)
            for i, line in enumerate(lines):
                logical = " ".join(line.split())
                if not logical:
                    logical = " "  # retain empty physical lines for paragraph layout
                rtl = (direction or _direction(logical, "rtl")) == "rtl"
                # The viewer reorders the visual stream, including nonspacing
                # marks. Reversing whole strings would also reverse numbers.
                if not any("\u0590" <= ch <= "\u08ff" for ch in logical):
                    rtl = False
                visual = tuple(_glyphs(logical, rtl))
                if visual:
                    yield visual, (x, y + i * step, right, y + (i + 1) * step), group, rtl, line, block.role, cell, "ocr_rows" in block.flags


def _matrix(page, record, box, advance):
    left, bottom, right, top = page.get_bbox()
    rotate = 0 if "text_sideways_on_screen" in record.flags else page.get_rotation()
    angle = int(record.signals.get("ocr_page_turn_degrees", 0))
    x, y, r, b = box
    if angle:
        from heocr.ocr.orientation import box_before_turn

        size = (record.height, record.width) if angle in (90, 270) else (record.width, record.height)
        x, y, r, b = box_before_turn(box, 360 - angle, size)
    rotate = (rotate - angle) % 360
    width, height = (top - bottom, right - left) if rotate in (90, 270) else (right - left, top - bottom)
    rw, rh = (record.height, record.width) if angle in (90, 270) else (record.width, record.height)
    x, r = x * width / rw, r * width / rw
    y, b = y * height / rh, b * height / rh
    x, y, r, b = max(x, 0), max(y, 0), min(r, width), min(b, height)
    if r <= x or b <= y:
        raise ValueError("Searchable PDF line is outside its page")
    h = (b - y) * search_font.LINE_FRACTION
    a = (r - x) / advance
    v = (y + b) / 2 + .3 * h
    return {
        0: (a, 0, 0, 1, left + x, top - v),
        90: (0, a, -1, 0, left + v, bottom + x),
        180: (-a, 0, 0, -1, right - x, bottom + v),
        270: (0, -a, 1, 0, right - v, top - x),
    }[rotate], h


def _put(pdf, page, record, lines, font, codes, *, tagged=False):
    import pypdfium2.raw as raw

    for mcid, (text, box, group, rtl, logical, role, cell, rows) in enumerate(lines):
        advance = sum(search_font.WIDTHS[gid] for _, gid in text) / 1000
        matrix, height = _matrix(page, record, box, advance)
        obj = raw.FPDFPageObj_CreateTextObj(pdf, font, height)
        if not obj:
            raise ValueError("PDFium could not create a search line")
        try:
            values = (ctypes.c_uint * len(text))(*(codes[ch] for ch in text))
            if not raw.FPDFText_SetCharcodes(obj, values, len(text)) or not raw.FPDFTextObj_SetTextRenderMode(obj, 3):
                raise ValueError("PDFium could not set invisible text")
            # Alt gives assistive technology the logical spelling of a visual
            # run. ActualText here would make PDFium reverse the words twice.
            mark = raw.FPDFPageObj_AddMark(obj, b"Span")
            alt = b"\xfe\xff" + logical.encode("utf-16-be")
            props = f"{group}/{int(rtl)}/{role}/{cell}/{int(rows)}".encode("ascii")
            if (not mark or not raw.FPDFPageObjMark_SetBlobParam(
                    pdf, obj, mark, b"Alt", search_font._buffer(alt), len(alt))
                    or not raw.FPDFPageObjMark_SetStringParam(pdf, obj, mark, b"HeOCRLine", props)):
                raise ValueError("Cannot record PDF reading order")
            if tagged and not raw.FPDFPageObjMark_SetIntParam(pdf, obj, mark, b"MCID", mcid):
                raise ValueError("Cannot link searchable PDF text to the structure tree")
            a, b, c, d, x, y = matrix
            raw.FPDFPageObj_Transform(obj, a / height, b / height, c, d, x, y)
            if not raw.FPDFPage_InsertObject(page, obj):
                raise ValueError("PDFium could not insert a search line")
        except BaseException:
            raw.FPDFPageObj_Destroy(obj)
            raise
    page.gen_content()


def _clear_layer(page):
    import pypdfium2.raw as raw

    objects = list(page.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT]))
    modes = {raw.FPDFTextObj_GetTextRenderMode(obj) for obj in objects}
    if 3 in modes and len(modes) > 1:
        raise ValueError("Cannot safely replace OCR mixed with visible PDF text")
    if modes - {3}:
        return False  # never remove visible lettering or superimpose another copy
    if any(obj.level for obj in objects):
        raise ValueError("Cannot safely replace hidden text inside a shared PDF form")
    for obj in objects:
        page.remove_obj(obj)
        obj.close()
    return True


def _extent(points, pixels):
    # PDFium rounds the scaled image boundary outwards. Choose a nearby
    # page dimension whose single-precision product cannot gain a pixel.
    for n in range(12):
        extent = ctypes.c_float(points + n * points * 1e-6).value
        scale = ctypes.c_float(pixels / extent).value
        if ctypes.c_float(scale * extent).value <= pixels:
            return extent
    return points


def _picture(pdf, record, image, data):
    import pypdfium2 as pdfium

    from heocr.images import _oriented

    image.seek(record.index)
    frame = _oriented(image.copy()).convert("RGB")
    width, height = _extent(record.width, frame.width), _extent(record.height, frame.height)
    page = pdf.new_page(width, height)
    obj = pdfium.PdfImage.new(pdf)
    embedded = False
    if image.format == "JPEG" and image.mode in ("L", "RGB") and image.getexif().get(274, 1) == 1:
        obj.load_jpeg(BytesIO(data))
        bitmap = obj.get_bitmap()
        embedded = bitmap.to_pil().convert("RGB").tobytes() == frame.tobytes()
        del bitmap
    if not embedded:
        with closing(pdfium.PdfBitmap.from_pil(frame)) as bitmap:
            obj.set_bitmap(bitmap)
    obj.set_matrix(pdfium.PdfMatrix().scale(width, height))
    page.insert_obj(obj)
    return page


def _check(pdf):
    import pypdfium2.raw as raw

    if raw.FPDF_GetSecurityHandlerRevision(pdf) != -1 or raw.FPDF_GetDocPermissions(pdf) != 0xffffffff:
        raise ValueError("Cannot change an encrypted or restricted PDF")
    if raw.FPDF_GetSignatureCount(pdf) != 0:
        raise ValueError("Cannot change a signed PDF")


def _build(doc, data, *, tagged=False):
    import pypdfium2 as pdfium
    from PIL import Image

    from heocr.api import IMAGE_FORMATS
    from heocr.images import frame_count

    if doc.format == "pdf":
        try:
            pdf = pdfium.PdfDocument(data)
        except pdfium.PdfiumError as exc:
            raise ValueError("Cannot open encrypted or invalid PDF") from exc
        image = None
    elif doc.format in IMAGE_FORMATS:
        image = Image.open(BytesIO(data))
        pdf = pdfium.PdfDocument.new()
    else:
        raise ValueError("Searchable PDF needs a PDF or image source")
    font = None
    try:
        if image is None:
            _check(pdf)
        count = len(pdf) if image is None else frame_count(image)
        if not count or [p.index for p in doc.pages] != list(range(count)):
            raise ValueError("Searchable PDF needs a complete record for every source page")
        blocks = {p.index: [] for p in doc.pages if p.route == "ocr" or image is not None}
        if tagged:
            from heocr.pdf import search_tags

            if len(blocks) != count:
                raise ValueError("Tagged output needs OCR on every page. Use ordinary searchable PDF for mixed files")
            title = search_tags.prepare(pdf) if image is None else ""
            pictures = {}
        for block in doc._plain_blocks if not tagged and doc._plain_blocks is not None else doc.blocks:
            if block.page in blocks:
                blocks[block.page].append(block)
        layout = {idx: list(_lines(items)) for idx, items in blocks.items()}
        chars = sorted({ch for rows in layout.values() for text, *_ in rows for ch in text})
        codes = {ch: i + 1 for i, ch in enumerate(chars)}
        changed = False
        for record in doc.pages:
            lines = layout.get(record.index)
            if tagged and not lines:
                raise ValueError("Tagged output needs readable text on every page. Check the OCR record")
            if image is None and not lines:
                continue
            with closing(pdf[record.index] if image is None else _picture(pdf, record, image, data)) as page:
                if image is None and not _clear_layer(page):
                    if tagged:
                        raise ValueError("Tagged output cannot replace visible PDF lettering")
                    continue
                if tagged:
                    pictures[record.index] = search_tags.mark_scan(pdf, page, blocks[record.index], lines)
                if lines and font is None:
                    font = search_font.load(pdf, codes)
                _put(pdf, page, record, lines, font, codes, tagged=tagged)
                changed = True
        if tagged:
            result = search_tags.save(doc, pdf, blocks, layout, pictures, title)
            if image is None:
                search_tags.check_picture(data, result)
            return result
        if not changed:
            return data
        buffer = BytesIO()
        pdf.save(buffer, flags=pdfium.raw.FPDF_INCREMENTAL if image is None else 0)
        result = buffer.getvalue()
        return compact(data, result) if image is None else result
    finally:
        if font:
            pdfium.raw.FPDFFont_Close(font)
        pdf.close()
        if image is not None:
            image.close()


def searchable_pdf(doc, source, *, tagged=False):
    import pypdfium2 as pdfium

    from heocr.api import _source_bytes

    data = _source_bytes(source)
    if hashlib.sha256(data).hexdigest() != doc.sha256:
        raise ValueError("The PDF source must match the extracted document")
    try:
        with PDFIUM:
            return _build(doc, data, tagged=tagged)
    except pdfium.PdfiumError as exc:
        raise ValueError(f"Cannot save searchable PDF: {exc}") from exc


def write_searchable_pdf(doc, source, path, *, tagged=False):
    """Write a searchable copy to a separate file, preserving the input even on failure."""
    target = Path(path)
    if target.is_file():
        if isinstance(source, (str, os.PathLike)):
            same = target.samefile(source)
        else:
            same = target.stat().st_size == doc.size and hashlib.sha256(target.read_bytes()).hexdigest() == doc.sha256
        if same:
            raise ValueError("The output must not overwrite the source")
    data = searchable_pdf(doc, source, tagged=tagged)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(data)
            out.close()
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
