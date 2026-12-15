"""Invented, evenly spaced numerical sheet for offline tests."""

from PIL import Image, ImageDraw


def numeric_sheet():
    page = Image.new("L", (960, 640), 255)
    draw = ImageDraw.Draw(page)
    for row in range(20):
        for col in range(10):
            draw.text((25 + 92 * col, 20 + 30 * row), str(1234 + row * 13 + col), fill=0)
    return page
