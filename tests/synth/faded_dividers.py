"""Synthetic variations on an otherwise uniformly ruled form."""


def fade_header(image, xs, top, height, px, dividers, *, inset=False):
    """Lighten the header dividers and optionally inset the first row rule."""
    from PIL import ImageDraw
    draw = ImageDraw.Draw(image)
    for x, grey in zip(xs[1:-1], dividers, strict=True):
        draw.line((px(x), px(top) + 1, px(x), px(top + height) - 1), fill=grey)
    if inset:
        y = px(top + height)
        for x in (xs[0], xs[-1] - 5):
            draw.line((px(x) + 1, y, px(x + 5) - 1, y), fill=255)
