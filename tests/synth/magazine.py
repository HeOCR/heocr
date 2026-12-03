"""Produce fictional Hebrew magazine pages and their exact ordered block boxes.

Development fixtures, not a real-world benchmark. Text is CC0. Supply a freely
licensed Hebrew TrueType font, for example Heebo (SIL OFL 1.1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

WIDTH, HEIGHT = 1200, 1600  # reference pixels, 6 x 8 inches at 200 dpi
LINES = (
    "בבוקר נפתח השוק ליד הגן",
    "אנשים הלכו בין העצים בעיר",
    "הרוח הביאה ריח של לחם טרי",
    "ילדים ציירו על דף בצבע כחול",
    "בדרך הביתה ראינו ציפור קטנה",
    "בשכונה פתחו מקום למפגש",
    "הספר מספר על ימים רחוקים",
    "החברים ישבו סביב השולחן",
    "בכל חלון הופיע אור רך",
    "מחר נצא לטייל בשביל החדש",
    "המוזיקה נשמעה עד הערב",
    "לכל סיפור יש מקום משלו",
)


def page(index: int, font_path: str, dpi: int = 150, scan: bool = False, bold_font_path: str | None = None):
    """Return RGB image and gold; each box is in output-image pixels, top left first."""
    if not 0 <= index < 60 or dpi not in (100, 150, 300):
        raise ValueError("index must be 0..59 and dpi 100, 150, or 300")
    scale = dpi / 200
    w, h = round(WIDTH * scale), round(HEIGHT * scale)
    image = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(image)
    blocks = []
    objects = []

    def rect(box, fill):
        draw.rectangle(tuple(round(v * scale) for v in box), fill=fill)

    def region(kind, box):
        objects.append({"kind": kind, "bbox": [round(v * scale) for v in box]})

    def text(kind, value, x, y, max_width, size=24, color="black", bold=False):
        # Basic FreeType draws glyphs left to right; Hebrew here has no combining
        # marks or mixed scripts. Reverse glyph order while gold remains logical.
        visual = value[::-1] if any("א" <= c <= "ת" for c in value) else value
        font_size = max(1, round(size * scale))
        selected_font = bold_font_path if bold and bold_font_path else font_path
        font = ImageFont.truetype(selected_font, font_size)
        bounds = draw.textbbox((0, 0), visual, font=font)
        while bounds[2] - bounds[0] > max_width * scale and font_size > 1:
            font_size -= 1
            font = ImageFont.truetype(selected_font, font_size)
            bounds = draw.textbbox((0, 0), visual, font=font)
        if font_size < 12 * scale:
            raise ValueError(f"{kind} is too small: {value}")
        right = round(x * scale)
        top = round(y * scale)
        pos = (right - bounds[2], top - bounds[1])
        draw.text(pos, visual, font=font, fill=color)
        box = list(draw.textbbox(pos, visual, font=font))
        blocks.append({"id": f"b{len(blocks):03d}", "kind": kind, "text": value, "bbox": box,
                       "bold": bool(bold and bold_font_path)})

    def lines(x, y, n, width, kind="body", step=38):
        for i in range(n):
            text(kind, LINES[(index * 3 + i + int(x)) % len(LINES)], x, y + i * step, width)

    three = index % 3 == 0
    text("headline", "סיפורים מן העיר והגינה", 1130, 70, 1010, 48, bold=True)
    if three:
        # Headline spans the two right-hand columns, sidebar remains separate.
        lines(1130, 180, 8, 310)
        lines(750, 180, 8, 310)
        rect((60, 175, 360, 515), "#d7e5ec")
        region("sidebar", (60, 175, 360, 515))
        text("sidebar", "חדשות מן השכונה", 340, 200, 270, 26)
        lines(340, 250, 5, 270, "sidebar")
    else:
        # The picture interrupts the inside of both columns: short fragments
        # either side, a caption below, then the columns continue.
        lines(1130, 180, 5, 490)
        inset = (index % 5) * 14
        lines(1130, 385, 5, 220 + inset)
        lines(1130, 820, 5, 490)
        lines(550, 180, 5, 490)
        lines(310 - inset, 385, 5, 220 - inset)
        lines(550, 820, 5, 490)
        rect((335 - inset, 375, 850 - inset, 730), "#8fa9b2")
        region("picture", (335 - inset, 375, 850 - inset, 730))
        rect((350 - inset, 390, 835 - inset, 715), "#b8cbd0")
        rect((350 - inset, 625, 835 - inset, 715), "#6b8c78")
        draw.ellipse(tuple(round(v * scale) for v in (410 - inset, 420, 490 - inset, 500)), fill="#eedc9a")
        text("caption", "מבט אל הגינה ביום בהיר", 810 - inset, 750, 470, 22)
    rect((665, 1100, 1135, 1245), "#284c67")
    region("coloured_box", (665, 1100, 1135, 1245))
    text("box", "מילים לבנות על רקע כהה", 1105, 1135, 420, 27, "white")
    text("box", "סיפור קצר בתוך מסגרת", 1105, 1180, 420, 27, "white")
    text("quote", "יש מקום לכל סיפור", 565, 1110, 480, 32, bold=True)
    for i, bullet in enumerate(("■", "●", "•")):
        # Marker and Hebrew are separate draw calls to avoid bidi dependencies.
        value = "רשימה של רעיונות"
        text("bullet", value, 535, 1170 + i * 42, 430)
        marker_size = 15 if bullet != "•" else 9
        marker_box = [round(v * scale) for v in (550, 1178 + i * 42,
                      550 + marker_size, 1178 + i * 42 + marker_size)]
        if bullet == "■":
            draw.rectangle(marker_box, fill="black")
        else:
            draw.ellipse(marker_box, fill="black")
        blocks[-1]["text"] = bullet + " " + value
        b = blocks[-1]["bbox"]
        blocks[-1]["bbox"] = [min(b[0], marker_box[0]), min(b[1], marker_box[1]), max(b[2], marker_box[2]), max(b[3], marker_box[3])]
    text("footnote", "הערה קצרה בתחתית העמוד", 1130, 1450, 600, 21)
    text("page_number", str(index + 1), 110, 1510, 70, 22)
    if scan:
        # Light blur and reduced contrast; geometry remains unchanged.
        image = image.filter(ImageFilter.GaussianBlur(radius=0.3 * scale))
        image = image.point(lambda p: round(12 + p * 0.94))
    gold = {"page": index, "dpi": dpi, "scan": scan, "size": [w, h],
            "font_sha256": hashlib.sha256(Path(font_path).read_bytes()).hexdigest(),
            "bold_font_sha256": hashlib.sha256(Path(bold_font_path).read_bytes()).hexdigest() if bold_font_path else None,
            "features": ["three_columns", "sidebar"] if three else ["wrapped_picture", "caption"],
            "blocks": blocks, "objects": objects, "reading_order": [b["id"] for b in blocks]}
    return image, gold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", required=True, help="path to an openly licensed Hebrew font")
    parser.add_argument("--bold-font", help="path to an openly licensed bold Hebrew font")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", required=True, choices=("open", "closed"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for index in (range(30) if args.split == "open" else range(30, 60)):
        for dpi in (100, 150, 300):
            for scan in (False, True):
                image, gold = page(index, args.font, dpi, scan, args.bold_font)
                stem = f"page-{index:02d}-{dpi}-{'scan' if scan else 'digital'}"
                image.save(args.output / f"{stem}.png", dpi=(dpi, dpi))
                (args.output / f"{stem}.json").write_text(json.dumps(gold, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
