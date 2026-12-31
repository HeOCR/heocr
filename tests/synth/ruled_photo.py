"""Invented pages for the handwriting line finder."""
from PIL import Image, ImageDraw


def sheet(*, pitch=52, shade=True, ruled=True):
    image = Image.new("L", (1100, 1450), 240)
    draw = ImageDraw.Draw(image)
    if shade:
        for x in range(image.width):
            draw.line((x, 0, x, image.height), fill=180 + x // 16)
    for y in range(90, 1400, pitch):
        if ruled:
            draw.line((25, y, 1075, y), fill=142, width=2)
        # Broken groups of slanted pen strokes above each guide.
        for x in range(100, 1000, 85):
            draw.line((x, y - 6, x + 8, y - 16, x + 14, y - 4), fill=48, width=3)
    return image
