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


def partial_guides(*, phone, level=False):
    """Faded notebook with eight aligned word groups across 17 body rows."""
    height, pitch, top = (1812, 70, 150) if phone else (1584, 65, 95)
    page = Image.new("RGB", (1100, height), (249, 248, 245))
    draw = ImageDraw.Draw(page)
    draw.rectangle((0, 0, 1099, 42), fill=(237, 165, 189))
    visible = {*range(5, 14), 16} if phone else {3, 4, 6, 11, 14, 17}
    partial = {3, 18} if phone else {5, 12, 19}
    ink = (29, 50, 134)
    for i in range(1, 21):
        y = top + i * pitch
        shade = (223, 231, 239) if i in visible | partial else (246, 247, 246)
        draw.line((18 if phone else 70, y, 390 if i in partial else 1065, y), fill=shade, width=2)
        groups = range(90, 1000, 120) if 2 <= i <= 18 else range(330, 790, 80)
        for j, left in enumerate(groups):
            for k in range(4):
                x = left + k * 17
                b = y - 6 if level else y - (7 * j + 5 * k + i) % 15 + i % 8
                draw.line([(x, b), (x + 6, b - 26), (x + 11, b - 3), (x + 14, b - 16)], fill=ink, width=3)
        if i == 1 or (phone and i == 19):
            draw.line((340, y + 6, 795, y + 6), fill=ink, width=3)
    if phone:
        page = page.transform(page.size, Image.Transform.PERSPECTIVE,
                              (1.012, -.012, 1, -.033, 1.009, 4, .000011, .000003),
                              Image.Resampling.BICUBIC, fillcolor=(189, 176, 170))
        # Two short, level pen marks appear as horizontal rulings in the
        # print detector. Neither is a full notebook guide.
        for y in (270, 1460):
            ImageDraw.Draw(page).line((710, y, 833, y), fill=ink, width=2)
    return page.resize((2004 if phone else 2293, 3301))


def faint_scan():
    """Eighteen blue ink rows. Only a short run of the grey-blue rules survives."""
    page = Image.new("RGB", (1100, 1584), (248, 248, 246))
    draw = ImageDraw.Draw(page)
    for i in range(18):
        y = 172 + i * 64
        if i in (4, 5, 6, 8, 10, 11):
            draw.line((70, y, 1065, y), fill=(232, 236, 242), width=2)
        elif i in (2, 9, 15):
            draw.line((70, y, 405, y), fill=(232, 236, 242), width=2)
        else:
            draw.line((70, y, 1065, y), fill=(246, 247, 245), width=2)
        for j, x in enumerate(range(155 + (i * 57) % 250, 1000, 24)):
            b = y - 3 - (j * 5 + i) % 16
            draw.line([(x, b - 19), (x + 6, b), (x + 12, b - 27), (x + 16, b - 4)],
                      fill=(30, 50, 130), width=3)
    return page.resize((2293, 3301))


def layered_notebook(*, faint=False):
    """A scanner has placed unusable invisible Latin OCR over the two page images."""
    from tests.synth.pdf import PdfPage, TextLine, make_pdf

    pages = []
    for phone in (True, False):
        picture = faint_scan() if faint and not phone else partial_guides(phone=phone)
        w, h = (picture.width - .1) * 72 / 300, (picture.height - .1) * 72 / 300
        pages.append(PdfPage(width=w, height=h, invisible=True, rgb_rasters=True,
                             lines=[TextLine("unusable scanner layer with misplaced letters", 16, 48, rtl=False)],
                             rasters=[(0, 0, w, h, picture)]))
    return make_pdf(pages)
