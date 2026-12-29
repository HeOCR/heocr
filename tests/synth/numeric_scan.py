"""Invented, evenly spaced numerical sheet for offline tests."""

from PIL import Image, ImageDraw


def numeric_sheet():
    page = Image.new("L", (960, 640), 255)
    draw = ImageDraw.Draw(page)
    for row in range(20):
        for col in range(10):
            draw.text((25 + 92 * col, 20 + 30 * row), str(1234 + row * 13 + col), fill=0)
    return page


def header_sheet(*, titles=0, ruled=True, wrap=False, stub=False):
    """Invented OCR tracks with two groups of two leaves and an optional outer stub."""
    from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord

    n = 5 if stub else 4
    rows = [[(n * 50 + 14, "שנת"), (n * 50 - 14, "דוח")] for _ in range(titles)]
    rows.append([(100, "West"), (300, "East")] + ([(450, "Code")] if stub else []))
    rows.append([(50 + 100 * j, "Label" + str(j)) for j in range(4)])
    if wrap:
        rows.append([(50 + 100 * j, "Line" + str(j)) for j in range(4)])
    for i in range(10):
        rows.append([(50 + 100 * j, str(100 + 10 * i + j)) for j in range(n)])

    page = Image.new("L", (100 * n, 30 * len(rows)), 255)
    draw = ImageDraw.Draw(page)
    lines = []
    for i, row in enumerate(rows):
        y = i * 30 + 8
        words = [OcrWord(t, [x - 15, y, x + 15, y + 14], 94) for x, t in row]
        for x, t in row:
            draw.text((x - 15, y), t if t.isascii() else "ABC", fill=0)
        lines.append(OcrLine(" ".join(w.text for w in words), [0, y, page.width, y + 14],
                             [w.confidence for w in words], ("1", str(i)), words))
    if ruled:
        y = (titles + 1) * 30
        draw.line((0, y, page.width - 1, y), fill=0)
    return page, OcrResult(lines)


def mixed_sheet(*, labels=True):
    """Paragraphs with recurring short labels that look like columns when viewed sideways."""
    page = Image.new("L", (960, 1050), 255)
    draw = ImageDraw.Draw(page)
    for i in range(30):
        y = 25 + i * 32
        if labels and i % 2:
            for x in range(35, 860, 150):
                draw.text((x, y), "AB 19", fill=0)
        else:
            draw.text((35, y), "The long paragraph has individual words. " * 4, fill=0)
    return page


def wide_cell_sheet(columns, *, ruled=True):
    """Short number groups beside a sentence, with font-independent glyph footprints."""
    page = Image.new("L", (1050, 1100), 255)
    draw = ImageDraw.Draw(page)
    if ruled:
        for x in ([35, 230, 430, 1015] if columns == 3 else [35, 430, 1015]):
            draw.line((x, 25, x, 1049), fill=0, width=2)
        for i in range(17):
            y = 25 + i * 64
            draw.line((35, y, 1015, y), fill=0, width=2)
    for row in range(16):
        y = 45 + row * 64
        for x in ([50, 248] if row % 2 else [50, 130, 248, 340]):
            draw.text((x, y), str(1954 + 13 * row), fill=0)
        for x in range(459, 997, 12):
            draw.rectangle((x, y, x + 6, y + 13), fill=0)
    return page


def pale_cell_sheet(length, skew):
    """A faded grid with horizontal fragments shorter than a third of the scan."""
    page = wide_cell_sheet(3, ruled=False)
    pen = ImageDraw.Draw(page)
    for i in range(17):
        y = 25 + i * 64
        for x in (35, 380, 710):
            pen.line((x, y, x + round(page.width * length), y), fill=203, width=2)
    for x in (35, 230, 430, 1015):
        pen.line((x, 25, x, 1049), fill=203, width=2)
    return page.rotate(skew, resample=Image.Resampling.BILINEAR, fillcolor=255)


def edge_sheet(*, frame=True, inside=False, vertical=True, stacked=False):
    """A ruled sheet with titles and footnotes close enough to fall into the OCR grid."""
    from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord

    rows = [[(115, "Table 3"), (190, "Rainfall")], [(150, "(2017–2020)")]]
    body = [[(35 + 100 * j, str(100 + 10 * i + j)) for j in range(4)] for i in range(10)]
    rows.extend(body)
    if stacked:
        rows.append([(130, "Table 4. Snowfall")])
        rows.extend(body)
    rows.append([(110, "Note: provisional totals")])
    image = Image.new("L", (400, len(rows) * 32 + 20), 255)
    draw = ImageDraw.Draw(image)
    lines = []
    for i, row in enumerate(rows):
        y = i * 32 + 18
        words = []
        for x, text in row:
            draw.text((x, y), text, fill=0)
            words.append(OcrWord(text, [x, y, x + round(draw.textlength(text)), y + 14], 94))
        lines.append(OcrLine(" ".join(w.text for w in words), [0, y, 400, y + 14], [94] * len(row), ("1", str(i)), words))
    for a, b in ([(2, 12), (13, 23)] if stacked else [(2, 12)]):
        top, bottom = (a * 32 + 10, b * 32 + 10)
        if frame:
            for y in (top, bottom):
                draw.line((10, y, 390, y), fill=0, width=2)
        if vertical:
            for x in (100, 200, 300):
                draw.line((x, top, x, bottom), fill=0, width=2)
        if inside:
            draw.rectangle((10, 10, 390, image.height - 10), outline=0, width=2)
    return image, OcrResult(lines)
