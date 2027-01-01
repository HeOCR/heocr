"""Keep an intact QR symbol from adding a word to a distant line of text."""


def _intact(image, box):
    # Use the word, not a larger region that could also include a caption.
    left, top, right, bottom = map(round, box)
    w, h = right - left, bottom - top
    if not (48 <= min(w, h) and max(w, h) <= 512 and .88 <= w / h <= 1.14):
        return False
    pad = round(min(w, h) / 8)
    if left < pad or top < pad or right + pad > image.width or bottom + pad > image.height:
        return False
    try:
        import zxingcpp as zx
    except ImportError:  # phone builds may omit the decoder
        return False
    import numpy as np
    from PIL import Image, ImageDraw

    crop = image.crop((left - pad, top - pad, right + pad, bottom + pad)).convert("L")
    try:
        symbol = zx.read_barcode(crop, formats=zx.BarcodeFormat.QRCode)
        if not symbol or not symbol.valid:
            return False
        pos = symbol.position
        corners = (pos.top_left, pos.top_right, pos.bottom_left, pos.bottom_right)
        # Require all four corners at the edges of this word, and clear paper outside.
        for x in (pad, w + pad):
            for y in (pad, h + pad):
                if not any(max(abs(p.x - x), abs(p.y - y)) <= pad / 2 for p in corners):
                    return False
        pixels = np.asarray(crop)
        dark, light = crop.getextrema()
        if light - dark < 90:
            return False
        outside = Image.new("L", crop.size, 1)
        outline = [(p.x, p.y) for p in (pos.top_left, pos.top_right, pos.bottom_right, pos.bottom_left)]
        mask = ImageDraw.Draw(outside)
        mask.polygon(outline, fill=0)
        mask.line([*outline, outline[0]], fill=0, width=5)  # allow for edge sampling
        if np.any((np.asarray(outside) != 0) & (pixels <= (light + dark) / 2)):
            return False
        # Decoding alone tolerates missing or overprinted modules. Require
        # every sampled module to match a fresh encoding, even if that
        # leaves other valid encodings alone. Never follow or record the data.
        encoded = zx.create_barcode(symbol.text, zx.BarcodeFormat.QRCode, symbol.ec_level)
        seen = np.asarray(symbol.to_image(with_quiet_zones=False))
        clean = np.asarray(encoded.to_image(with_quiet_zones=False))
        # Some bindings return inverted luminance for the sampled symbol.
        return (seen.size > 0 and seen.shape == clean.shape
                and np.array_equal(seen == seen[0, 0], clean == clean[0, 0]))
    except (AttributeError, ValueError, RuntimeError, TypeError):
        return False


def text_pieces(row, image):
    """After grouping, keep the text beside a separate, much taller QR code."""
    if len(row) != 2 or image is None:
        return row
    mark, text = sorted(row, key=lambda line: len(line.text))
    if (not 1 <= len(mark.text) <= 3 or len(mark.words) != 1 or mark.words[0].text != mark.text
            or mark.words[0].inserted or mark.number_readings or mark.raised
            or len(text.words) < 3 or text.raised):
        return row
    l, t, r, b = mark.bbox
    x, y, z, end = text.bbox
    if (b - t >= 2 * (end - y) > 0 and max(x - r, l - z) >= b - t
            and _intact(image, mark.words[0].bbox)):
        return [text]
    return row
