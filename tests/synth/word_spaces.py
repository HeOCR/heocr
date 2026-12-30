"""A line with one stroke per printed character, in right-to-left order."""

from PIL import Image


def strokes(text, *, letter_gap=2, word_gap=9, ink=0):
    image = Image.new("L", (320, 40), 255)
    x = 305
    for char in text:
        if char == " ":
            x -= word_gap - letter_gap
        else:
            image.paste(ink, (x - 8, 9, x, 31))
            x -= 8 + letter_gap
    return image
