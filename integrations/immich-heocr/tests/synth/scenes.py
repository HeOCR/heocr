"""Generate two JPEG scenes and the ink mask of the word to look for."""

import io

from PIL import Image, ImageDraw, ImageFilter, ImageFont


def scene(kind, font):
    sign = kind == "sign"
    word = "ירושלים" if sign else "חשבונית"
    size = (1400, 900) if sign else (900, 1400)
    page = Image.new("RGB", size, "#87969b" if sign else "#856853")
    ink = Image.new("L", size)
    draw = ImageDraw.Draw(page)
    if sign:
        draw.rectangle((644, 290, 756, 900), fill="#57585a")
        draw.rounded_rectangle((90, 120, 1310, 670), 30, fill="white", outline="#204f93", width=24)
        draw.polygon([(155, 395), (272, 300), (272, 360), (420, 360),
                      (420, 430), (272, 430), (272, 490)], fill="#204f93")
        center, height = (830, 385), 188
    else:
        draw.rectangle((150, 85, 780, 1340), fill="#554137")
        draw.rectangle((127, 68, 757, 1323), fill="#fcfaf2")
        center, height = (442, 240), 112
        face = ImageFont.truetype(font, 58)
        for y, text in [(470, "לחם"), (623, "חלב"), (776, "גבינה"), (1080, "לתשלום")]:
            draw.text((680, y), text, font=face, anchor="rm", direction="rtl", fill="black")
        for y, price in [(470, "12.00"), (623, "8.00"), (776, "15.00"), (1080, "35.00")]:
            draw.text((199, y), price, font=face, anchor="lm", fill="black")
        for y in (359, 962):
            draw.line((188, y, 695, y), fill="#636363", width=3)
    ImageDraw.Draw(ink).text(center, word, font=ImageFont.truetype(font, height),
                             anchor="mm", direction="rtl", fill=255)
    page.paste("#101218", mask=ink)
    angle = -4 if sign else 2
    page = page.rotate(angle, Image.Resampling.BICUBIC, fillcolor=page.getpixel((0, 0)))
    ink = ink.rotate(angle)
    data = io.BytesIO()
    page.filter(ImageFilter.GaussianBlur(0.9)).save(data, format="JPEG", quality=85)
    return data.getvalue(), word, ink
