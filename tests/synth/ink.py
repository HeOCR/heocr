"""Print in a made page image: a dark box with a light hole in it, as letters have. A flat dark box is a blacked-out field."""


def word(draw, box, grey: int, scale: float, paper: int = 255) -> None:
    """``box`` in pixels, ``scale`` in pixels per point; the hole is 3 pt wide, a third of the way in."""
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=grey)
    x, y, half = x0 + (x1 - x0) // 3, (y0 + y1) // 2, round(1.5 * scale)
    draw.rectangle([x - half, y - half, x + half, y + half], fill=paper)
