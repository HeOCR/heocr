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


def mixed_sheet():
    """A compact ruled list between paragraphs on a page with recurring short labels."""
    page = Image.new("L", (960, 1050), 255)
    draw = ImageDraw.Draw(page)
    for i in range(30):
        y = 25 + i * 32
        if 300 <= y <= 510:
            continue
        if i % 2:
            for x in range(35, 860, 150):
                draw.text((x, y), "AB 19", fill=0)
        else:
            draw.text((35, y), "The long paragraph has individual words. " * 4, fill=0)
    for x in range(30, 931, 150):
        draw.line((x, 310, x, 490), fill=0, width=2)
    for y in range(310, 491, 60):
        draw.line((30, y, 930, y), fill=0, width=2)
    for i in range(3):
        for j in range(6):
            draw.text((60 + 150 * j, 335 + 60 * i), str(111 + 100 * i + j), fill=0)
    return page
