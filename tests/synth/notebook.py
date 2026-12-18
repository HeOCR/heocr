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


def faint_notebook(*, phone=False, divider=False, printed=False, missing=()):
    """A short ruled area, crossed-out strokes and an underlined first row."""
    image = Image.new("RGB", (1100, 1500), (249, 248, 245))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1100, 41), fill=(236, 166, 185))
    draw.line((935, 56, 943, 1450), fill=(230, 190, 195), width=2)
    if divider:
        draw.line((550, 80, 550, 1400), fill=(170, 187, 210), width=2)
    ink = (30, 49, 134)
    for i in range(21):
        y = 80 + i * 66
        if i not in missing:
            draw.line((180, y, 965, y), fill=(219, 230, 245), width=1)
        if not i:
            continue
        shift = 0 if printed else (i % 4) * 5
        left = 350 if i == 1 else 210
        for j, x in enumerate(range(left, 910, 22)):
            bottom = y - 2 + shift
            if not printed:
                bottom -= (7 * j + i) % 13
            draw.line([(x, bottom), (x + 6, bottom - 24), (x + 12, bottom - 3),
                       (x + 14, bottom - 15)], fill=ink, width=3)
        if i in (1, 6, 13):
            draw.line((left, y + shift, 906 if i == 1 else 440, y + shift + 2), fill=ink, width=2)
        if i in (3, 9, 17):
            for delta in (-5, 4):
                draw.line((490, y - 13 - delta, 633, y - 14 + delta), fill=ink, width=3)
    if phone:
        from PIL import ImageFilter

        for x in range(110):
            shade = 118 + x
            draw.line((x, 0, x, 1499), fill=(shade, shade, shade))
        image = image.transform(image.size, Image.Transform.PERSPECTIVE,
                                (1.075, -.012, -42, -.048, 1.034, 6, .000025, .000005),
                                Image.Resampling.BICUBIC, fillcolor=(77, 62, 57))
        image = image.filter(ImageFilter.GaussianBlur(.6))
    return image
