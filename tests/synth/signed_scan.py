"""A single invented row from a signed decimal sheet."""

from PIL import Image, ImageDraw


def signed_sheet(mark):
    image = Image.new("L", (360, 50), 255)
    draw = ImageDraw.Draw(image)
    if mark:
        # A sign followed by two upright figures with a small point between them.
        draw.rectangle((134, 23, 153, 26), fill=0)
        if mark == "+":
            draw.rectangle((142, 15, 145, 34), fill=0)
        elif mark == "4":
            draw.line((148, 13, 148, 35), fill=0, width=4)
            draw.line((148, 13, 134, 24), fill=0, width=4)
        draw.rectangle((166, 14, 170, 35), fill=0)
        draw.rectangle((175, 32, 178, 35), fill=0)
        draw.rectangle((184, 14, 188, 35), fill=0)
    return image
