"""Invented single-letter line pictures for the local adaptation checks."""
from PIL import Image, ImageDraw


def line(index, slant=0):
    image = Image.new("L", (80, 40), "white")
    pen = ImageDraw.Draw(image)
    x = 18 + index
    pen.line([(x, 7), (x + 17, 7), (x + 17 + slant, 31)], width=3, fill="black")
    pen.line([(x, 18), (x + slant, 31)], width=3, fill="black")
    return image
