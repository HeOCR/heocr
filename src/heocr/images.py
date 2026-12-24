"""Images as input files (D4b): PNG, JPEG, TIFF (multi-page), GIF, BMP, WebP and JPEG 2000.

Each frame is a page of class T5, read by the OCR route with everything it does on a scanned
PDF page: ruled tables cell by cell (D3e), ink accounting, the number model for amounts.

- **Pages:** every frame of a TIFF is a page, in file order. An animated GIF is read as its
  first frame only, and says so (``image_frames_skipped``): its frames are animation, not pages.
  A phone photo can hold a second picture of the same view, such as the brightness map of an HDR
  photo (Pillow's "MPO"). Only its main picture is a page.
- **Orientation:** EXIF orientation is applied before reading, as a viewer shows the image.
- **Resolution:** the file's own DPI when it gives one; otherwise the page is flagged ``dpi_assumed``
  (Tesseract's results depend on it) and 300 is assumed, except for a picture with the shape of an
  A4 or Letter sheet, which is that sheet (``dpi_from_paper_size``: a 1754-pixel A4 scan is 150 dpi).
  Boxes are in points at that DPI.
- **Size:** a frame over ``MAX_RENDER_PIXELS`` is scaled down to it before OCR and flagged
  ``image_downscaled``; a hostile size cannot allocate unbounded memory, and Pillow's own
  decompression-bomb limit stays on. Page-sized continuous-tone PNG and TIFF scans with a
  declared low DPI can be upsampled for OCR, keeping their physical page and box coordinates.
- **Colour:** transparency is flattened onto white, and the frame is read in grey levels.
- **Pages:** at most ``max_pages`` frames are read (``contract.MAX_PAGES``, 2,000 by default);
  the rest are one ``unread`` entry (``page_limit``), and the document is flagged.
- **Nothing silent:** a frame without ink is an ``empty`` page; a file Pillow cannot decode, or
  a frame that fails to load, goes to ``unread`` with the reason. When OCR is enabled, a
  frame that fails the ink check also records why OCR was skipped.
"""

from __future__ import annotations

import copy
import io

from heocr import progress
from heocr.contract import Document, Page, Unread, page_limit, pages_left_unread, time_up
from heocr.ocr import handwriting_lines, line_crop
from heocr.ocr.regions import MAX_RENDER_PIXELS, RENDER_DPI, faded_print, has_ink, text_marks

MIN_DPI = 50  # a smaller declared resolution is a placeholder (JFIF's 1:1 aspect, 72 by default in some tools)
MAX_DPI = 2400
ASSUMED_DPI = RENDER_DPI
LOW_SCAN_DPI = RENDER_DPI / 3
MIN_SCAN_EDGE_PT = 360  # smallest side of a page, to exclude labels and other cropped regions


def _oriented(frame):
    from PIL import Image, ImageOps

    frame = ImageOps.exif_transpose(frame)
    if frame.mode in ("RGBA", "LA", "PA") or (frame.mode == "P" and "transparency" in frame.info):
        rgba = frame.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        frame = Image.alpha_composite(white, rgba)
    return frame


def frame_count(image) -> int:
    """The frames of an image file, without the extra pictures of the same view that a phone stores in a photo (MPO)."""
    return 1 if (image.format or "").upper() == "MPO" else getattr(image, "n_frames", 1)


def frame_page_count(image) -> int:
    return frame_count(image) if (image.format or "").upper() == "TIFF" else 1


def _dpi(frame) -> tuple[float, bool]:
    dpi = frame.info.get("dpi")
    if dpi:
        try:
            value = float(dpi[0] if isinstance(dpi, (tuple, list)) else dpi)
        except (TypeError, ValueError):
            value = 0.0
        if abs(value - round(value)) < 0.1:
            value = float(round(value))  # PNG stores pixels per metre: 150 dpi comes back as 149.99
        if MIN_DPI <= value <= MAX_DPI:
            return value, False
    return float(ASSUMED_DPI), True


PAPER_SHAPES = (841.89 / 595.28, 792.0 / 612.0)  # longer side over shorter: A4, Letter
PAPER_SHAPE_NEAR = 0.02  # a picture this near a paper's shape is that sheet; 4:3 and 3:2 photos are not
PAPER_DPI = (100.0, 600.0)  # the resolutions at which a sheet's pixel size is believed


def paper_dpi(width: int, height: int) -> float | None:
    """The resolution of a picture that names none but has the shape of an A4 or Letter sheet: the one at which it is that
    sheet, when that is a scanner's (``PAPER_DPI``); None for any other picture."""
    short, long = sorted((width, height))
    if short <= 0:
        return None
    for shape, sheet in zip(PAPER_SHAPES, (841.89, 792.0), strict=True):
        if abs(long / short / shape - 1) <= PAPER_SHAPE_NEAR:
            dpi = long / (sheet / 72)
            for usual in (150.0, 200.0, 300.0, 400.0, 600.0):  # a usual resolution, give or take the shape's slack
                if abs(dpi / usual - 1) <= PAPER_SHAPE_NEAR:
                    return usual
            return round(dpi, 1) if PAPER_DPI[0] <= dpi <= PAPER_DPI[1] else None
    return None


def read_image(body: bytes, doc: Document) -> None:
    """Fill ``doc`` with the pages of an image file, each read by OCR."""
    from PIL import Image, UnidentifiedImageError

    from heocr.pdf.reader import PageText, _ocr_page

    try:
        import PIL

        doc.components["Pillow"] = PIL.__version__
        image = Image.open(io.BytesIO(body))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        doc.unread.append(Unread(scope="document", reason="image_unreadable", detail=f"{type(exc).__name__}: {exc}"[:300]))
        doc.flags.append("not_read")
        return
    total = frame_count(image)
    if doc._handwriting_nc_line and total != 1:
        raise ValueError("handwriting_nc_line needs a single-frame image")
    frames = frame_page_count(image)
    if total > frames:
        doc.flags.append("image_frames_skipped")
    doc.page_count = frames
    pages = page_limit(doc, frames)
    suggest_pointed = (doc._ocr_settings or {}).pop("detect_pointed", False)
    detect_print_kind = (doc._ocr_settings or {}).pop("detect_print_kind", False)
    if suggest_pointed or detect_print_kind:  # before the pages are read: each kind of print is read with its own model
        from heocr.ocr import routes

        def preview(index, edge=None):
            image.seek(index)
            return _oriented(image)

        if suggest_pointed:
            routes.detect_pointed(doc, pages, preview)
        if detect_print_kind:
            routes.detect_print_kind(doc, pages, preview)
    for index in range(pages):
        if time_up(doc):
            pages_left_unread(doc, index, pages)
            break
        progress.page(doc, index, pages)
        try:
            image.seek(index)
            copied = image.copy()
            frame = _oriented(copied)
            hybrid_image = frame if doc._hybrid is not None else None
            frame = frame.convert("L")
        except (OSError, ValueError, EOFError) as exc:
            doc.unread.append(Unread(scope="page", reason="image_unreadable", page=index, detail=f"frame {index}: {type(exc).__name__}"))
            continue
        dpi, assumed = _dpi(image)
        flags = ["dpi_assumed"] if assumed else []
        if assumed and (sheet := paper_dpi(*frame.size)) is not None:  # still "assumed": the file names no resolution
            dpi = sheet
            flags.append("dpi_from_paper_size")
        scale = dpi / 72  # pixels per point
        width, height = frame.size[0] / scale, frame.size[1] / scale
        if frame.size[0] * frame.size[1] > MAX_RENDER_PIXELS:
            factor = (MAX_RENDER_PIXELS / (frame.size[0] * frame.size[1])) ** 0.5
            frame = frame.resize((max(1, int(frame.size[0] * factor)), max(1, int(frame.size[1] * factor))))
            scale *= factor
            flags.append("image_downscaled")
        image_format = (image.format or "").lower()
        signals = {"image_format": image_format, "frame": index, "dpi": round(dpi, 1), "pixels": list(frame.size)}
        if doc._handwriting_nc_line:
            page = Page(index, round(width, 2), round(height, 2), "T5", "none", signals, {}, flags)
            handwriting_lines.read_declared_line(doc, page, frame, scale)
            continue
        line_frame = frame if handwriting_lines.enabled(doc) and frames == 1 else None
        if doc._handwriting_auto_line and line_frame is not None:
            page = Page(index, round(width, 2), round(height, 2), "T5", "none", signals, {"chars_read": 0}, flags)
            if handwriting_lines.read_auto_line(doc, page, line_frame, scale):
                continue
        first_block, first_unread, first_page = len(doc.blocks), len(doc.unread), len(doc.pages)
        unruled = None
        if frames == 1 and line_crop.accepts_settings(doc) and line_crop.line_band(doc, frame, scale) is None:
            unruled = line_crop.without_ruling(frame)  # an image that already shows one clean band is left as it is
        one_line = unruled if unruled is not None else frame
        if unruled is not None:
            signals["ocr_ruling_removed"] = True
        if (frames == 1 and line_crop.accepts_settings(doc) and (band := line_crop.line_band(doc, one_line, scale)) is not None
                and line_crop.read_line_crop(doc, index, one_line, scale, round(width, 2), round(height, 2), signals, flags, band)):
            if line_frame is not None:
                handwriting_lines.reconsider(doc, index, one_line, scale, first_block, first_unread, first_page)
            continue
        signals.pop("ocr_ruling_removed", None)  # the page reader reads the image as it came
        few, faded = None, None
        if not has_ink(frame):
            few = len(text_marks(frame))  # a page number or one short line is far less ink than has_ink asks for
            if few == 0 and (faded := faded_print(frame)) is not None:
                frame, few = faded, None  # a page of pale print, else left unread: read with its light evened (never a page
                # that has marks to read as it is: evening costs a readable page its table)
                flags.append("ocr_faded_print_evened")
        if few == 0:
            if doc._ocr_settings is not None:
                doc.unread.append(Unread(scope="page", reason="ocr_skipped_no_ink", page=index,
                                         detail="image below the ink threshold; OCR was not run"))
            doc.pages.append(Page(index, round(width, 2), round(height, 2), "empty", "none", signals, {"chars_total": 0, "chars_read": 0, "status": "nothing_to_read"}, flags))
            continue
        if few:
            signals["few_text_marks"] = few
        exif = image.getexif() if image.format == "JPEG" and doc._rtl else {}
        camera_jpeg = bool(exif.get(271) or exif.get(272))  # Camera Make or Model.
        if (doc._ocr_settings is not None and doc._handwriting is None
                and image_format in ("png", "tiff") and not assumed and dpi <= LOW_SCAN_DPI
                and min(width, height) >= MIN_SCAN_EDGE_PT
                and 4 * frame.width * frame.height <= MAX_RENDER_PIXELS
                and frame.getcolors(maxcolors=2) is None):
            # Interpolate gray edges for layout and recognition at the working scale.
            frame = frame.resize((2 * frame.width, 2 * frame.height), Image.Resampling.BICUBIC)
            scale *= 2
            signals["ocr_pixels"] = list(frame.size)
            flags.append("image_ocr_upsampled")
        options = {}
        if (image_format in ("png", "tiff") and copied.mode == "RGB" and faded is None
                and frame.size == copied.size and min(width, height) >= MIN_SCAN_EDGE_PT):
            from PIL import ImageOps

            options["form_image"] = ImageOps.exif_transpose(copied)
        if (doc._ocr_settings or {}).get("under_stamps") and copied.mode not in ("L", "1", "LA", "I", "I;16", "F"):
            options["colour_image"] = _oriented(copied).convert("RGB")  # the page itself is read in grey levels
        max_edge = (doc._ocr_settings or {}).get("phone_max_edge")
        if max_edge is not None and max(frame.size) > max_edge:
            factor = max_edge / max(frame.size)
            size = tuple(max(1, round(edge * factor)) for edge in frame.size)
            frame = frame.resize(size, Image.Resampling.BOX)
            if "form_image" in options:
                options["form_image"] = options["form_image"].resize(size, Image.Resampling.BOX)
            scale *= factor
            flags.append("ocr_phone_raster_downscaled")
            signals["ocr_pixels"] = list(size)
        if "colour_image" in options and options["colour_image"].size != frame.size:
            options["colour_image"] = options["colour_image"].resize(frame.size, Image.Resampling.BICUBIC)
        first_block, first_unread, first_page = len(doc.blocks), len(doc.unread), len(doc.pages)
        before = (copy.deepcopy(signals), list(flags)) if few else None  # print too pale for has_ink, with some marks
        _ocr_page(doc, index, None, round(width, 2), round(height, 2), "T5", signals, PageText(), flags,
                  rendered=(frame, scale), camera_jpeg=camera_jpeg, hybrid_image=hybrid_image, **options)
        if before is not None and not time_up(doc) and not any(block.kind == "table" for block in doc.blocks[first_block:]):
            _evened_reread(doc, index, frame, scale, (round(width, 2), round(height, 2)), before,
                           (first_block, first_unread, first_page), camera_jpeg=camera_jpeg, hybrid_image=hybrid_image,
                           **{name: value for name, value in options.items() if name != "form_image"})
        if doc._handwriting is None and "form_image" in options and signals.get("ocr_hybrid") != "hosted":
            from heocr.pdf.checkboxes import append_checkmarks

            append_checkmarks(doc, index, options["form_image"], scale)
        if (doc._ocr_settings is not None and len(doc.unread) == first_unread
                and not any(block.text.strip() or block.cells for block in doc.blocks[first_block:])):
            doc.unread.append(Unread(scope="page", reason="ocr_found_no_text", page=index,
                                     detail="image contains ink but OCR emitted no text"))
            if len(doc.pages) > first_page:
                doc.pages[-1].flags.append("ocr_found_no_text")
                doc.pages[-1].coverage.update(status="unread", chars_ocr=0)
        if line_frame is not None and doc._handwriting is None:
            handwriting_lines.reconsider(doc, index, line_frame, scale, first_block, first_unread, first_page)


def _evened_reread(doc: Document, index: int, frame, scale: float, size, before, first, **options) -> None:
    """A page of pale print, read as it is, shows no table: read it again with the paper's light evened, and keep that
    reading when it finds one. Wear can leave a grid's rules and figures too faint to be told from the paper; evening a page
    that reads well costs it detail, so it is never the first reading."""
    from heocr.pdf.reader import PageText, _ocr_page

    evened = faded_print(frame)
    if evened is None:
        return
    first_block, first_unread, first_page = first
    kept = doc.blocks[first_block:], doc.unread[first_unread:], doc.pages[first_page:]
    del doc.blocks[first_block:], doc.unread[first_unread:], doc.pages[first_page:]
    signals, flags = copy.deepcopy(before[0]), before[1] + ["ocr_faded_print_evened"]
    signals.pop("few_text_marks", None)  # evened, the page is no longer one of a few marks
    _ocr_page(doc, index, None, *size, "T5", signals, PageText(), flags, rendered=(evened, scale), **options)
    if not any(block.kind == "table" for block in doc.blocks[first_block:]):
        del doc.blocks[first_block:], doc.unread[first_unread:], doc.pages[first_page:]
        doc.blocks.extend(kept[0])
        doc.unread.extend(kept[1])
        doc.pages.extend(kept[2])
