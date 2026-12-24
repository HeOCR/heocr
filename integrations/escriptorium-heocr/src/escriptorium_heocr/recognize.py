"""Local recognition in the coordinate frame of the stored page image."""

from io import BytesIO

from PIL import Image, ImageDraw

from .api import BridgeError


def _extract(image, *, single=False):
    import heocr

    buf = BytesIO()
    image.save(buf, "PNG", dpi=(300, 300))
    result = heocr.extract(
        buf.getvalue(),
        ocr_lang="heb",
        ocr_psm=7 if single else 3,
        ocr_layout=None if single else "v1",
        ocr_try_turns=False,
        ocr_straighten_photos=False,
        ocr_photo_pieces=False,
        vlm=None,
    )
    if len(result.pages) != 1 or any(item.reason != "ocr_skipped_no_ink" for item in result.unread):
        raise BridgeError("HeOCR reported unread content. Check the image and local models.")
    return result


def _spans(block):
    if block.cells:
        for row in block.cells:
            for cell in row:
                yield cell.text, cell.bbox
    elif block.lines:
        for line in block.lines:
            yield line.text, line.bbox
    else:
        yield block.text, block.bbox


def _segment(image):
    doc = _extract(image)
    page = doc.pages[0]
    sx, sy = image.width / page.width, image.height / page.height
    rows = []
    # Preserve the reader's column and line order, including logical RTL cells.
    for block in doc.blocks:
        for text, box in _spans(block):
            if not text.strip():
                continue
            if box is None:
                raise BridgeError(
                    "Text without page geometry. Segment the page in eScriptorium first."
                )
            x, y, right, bottom = box
            parts = text.splitlines()
            step = (bottom - y) / len(parts)
            for i, part in enumerate(parts):
                if not part.strip():
                    continue
                left = max(0, round(x * sx))
                right_px = min(image.width - 1, round(right * sx))
                top = max(0, round((y + i * step) * sy))
                bottom_px = min(image.height - 1, round((y + (i + 1) * step) * sy))
                if left >= right_px or top >= bottom_px:
                    raise BridgeError("Empty line geometry.")
                # The recognizer gives a box, not a measured baseline.
                base = bottom_px - round((bottom_px - top) * 0.15)
                rows.append(
                    {
                        "mask": [
                            [left, top],
                            [right_px, top],
                            [right_px, bottom_px],
                            [left, bottom_px],
                        ],
                        "baseline": [[right_px, base], [left, base]],
                        "content": part.strip(),
                    }
                )
    if not rows and page.page_class != "empty":
        raise BridgeError("No lines detected on a nonblank page.")
    return rows


def _existing(image, line):
    # A transcription shares its segmentation with every other layer.
    # Respect even nonrectangular masks. Never replace another editor's lines.
    points = line.get("mask")
    if not points or len(points) < 3:
        raise BridgeError("Existing lines need masks. Generate line masks in eScriptorium first.")
    coords = [(round(x), round(y)) for x, y in points]
    if any(not (0 <= x <= image.width and 0 <= y <= image.height) for x, y in coords):
        raise BridgeError("Line mask outside page bounds.")
    xs, ys = zip(*coords)
    left, top = min(xs), min(ys)
    crop = image.crop((left, top, max(xs), max(ys)))
    mask = Image.new("L", crop.size)
    ImageDraw.Draw(mask).polygon([(x - left, y - top) for x, y in coords], fill=255)
    if mask.getbbox() is None:
        raise BridgeError("Empty line mask.")
    white = Image.new("RGB", crop.size, "white")
    white.paste(crop, mask=mask)
    text = " ".join(_extract(white, single=True).text.splitlines()).strip()
    if not text:
        raise BridgeError("Existing line could not be read.")
    return {"line": line["pk"], "content": text}


def recognize(data, size, lines):
    with Image.open(BytesIO(data)) as source:
        if source.width * source.height > 80_000_000 or (source.format != "MPO" and getattr(source, "n_frames", 1) != 1):
            raise BridgeError("Expected a single page of at most 80 megapixels.")
        if size and tuple(size) != source.size:
            raise BridgeError("Stored page dimensions differ from the image.")
        image = Image.new("RGB", source.size, "white")
        rgba = source.convert("RGBA")
        image.paste(rgba, mask=rgba.getchannel("A"))
    if lines:
        return [_existing(image, line) for line in lines]
    return _segment(image)
