"""Invented ruled paper and strokes. No handwriting samples or fonts."""

from PIL import Image, ImageDraw


def notebook(*, slope=0., vertical=False, printed=False, blank=False, skip=()):
    image = Image.new("RGB", (1100, 1500), (250, 250, 245))
    draw = ImageDraw.Draw(image)
    rule = (110, 166, 211)
    for i in range(21):
        guide = 80 + i * 66
        draw.line((20, guide, 1080, guide + round(1060 * slope)), fill=rule, width=2)
        if blank or i == 0 or i in skip:
            continue
        # A shared white gutter makes the guides look like a two-column table.
        for j, x in enumerate([*range(110, 455, 22), *range(620, 1000, 22)]):
            bottom = guide + round((x - 20) * slope) - 6
            if not printed:
                bottom -= (7 * j + i) % 13
            draw.line([(x, bottom), (x + 6, bottom - 21), (x + 12, bottom - 3),
                       (x + 14, bottom - 16)], fill=(28, 46, 129), width=3)
    if vertical:
        draw.line((566, 80, 566 - round(1320 * slope), 1400), fill=rule, width=3)
    return image
