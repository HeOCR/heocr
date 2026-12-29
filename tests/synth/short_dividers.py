"""Draw a short ruled band with a merged heading and two totals."""

from PIL import Image, ImageDraw


def sheet(columns=3, rows=2, shade=40, gap=0, span=False):
    scale = 3
    xs = [30 + 162 * i for i in range(columns + 1)]
    start, bottom = 330, 330 + 36 * rows
    image = Image.new("L", (xs[-1] + 30, bottom + 80), 255)
    pen = ImageDraw.Draw(image)
    for y in (30, 90, 190, 290, start, bottom, bottom + 40):
        pen.line((xs[0], y, xs[-1], y), 25, 2)
    for x in (xs[0], xs[-1]):
        pen.line((x, 30, x, bottom + 40), 25, 2)
    for x in xs[1:-1]:
        pen.line((x, 90, x, 290), 25, 2)
        pen.line((x, start, x, bottom), shade, 2)
    if gap:
        mid = (start + bottom) // 2
        pen.rectangle((xs[1], mid - gap, xs[1] + 1, mid + gap), 255)
    for y in range(start + 36, bottom, 36):
        pen.line((xs[0], y, xs[-2] if span else xs[-1], y), 25, 2)
    return image, scale


def faint_tracks(shade):
    """A short partial crossbar survives even when a long column line disappears."""
    image, scale = sheet(3, 2, span=True)
    pen = ImageDraw.Draw(image)
    pen.rectangle((354, 92, 355, 289), shade)
    pen.line((30, 190, 516, 190), 25, 2)
    pen.rectangle((32, 366, 191, 367), 255)
    pen.line((192, 90, 192, 402), 25, 2)
    return image, scale
