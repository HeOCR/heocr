"""Seeded Hebrew magazine and control pages for OCR development.

The fictional text and procedural illustrations are CC0. Font files are
supplied separately. Reference positions are top-left image pixels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

DPIS = (100, 150, 300)
SPLITS = {"open": range(30), "closed": range(30, 60), "ordinary": range(300)}
FAMILIES = ("wrapped_picture", "wrapped_box", "three_columns", "sidebar", "caption")
CONTROLS = ("letter", "form", "table", "invoice", "report", "contents")
BULLETS = ("■", "●", "•")
SUBJECTS = (
    "השוק הישן", "הספרייה הקטנה", "חוף הרחצה", "שביל הרכבת", "גינת התבלינים",
    "בית המלאכה", "תחנת האוטובוס", "בריכת החורף", "המגרש החדש", "חצר המוזיאון",
)
SENTENCES = (
    "בתחילת השבוע הגיעו מבקרים לא צפויים אל {place}, והתעכבו ליד השער.",
    "רוב המשתתפים העדיפו ללכת ברגל, אף שהשמש כבר עמדה גבוה מעל הבתים.",
    "בצד השני של הדרך נשמעה מוזיקה חלשה, ומישהו פתח את החלון.",
    "כשירד הערב התחיל הוויכוח על תוכנית הקיץ ועל השימוש בחצר המשותפת.",
    "במהלך השיחה הציעו הילדים לבנות ספסל מעץ שכבר שנים שכב במחסן.",
    "למחרת הונחו ליד הדלת כמה כיסאות מתקפלים, ולצדם סל עם לחם טרי.",
    "עוד לפני שנגמר המפגש, עלה הרעיון לקבוע יום קבוע לעבודת הגינה.",
    "באותו בוקר התאספו השכנים ליד {place}, וכמה מהם הביאו כלי עבודה.",
    "הגשם פסק מעט לפני הצהריים, והשבילים נצצו באור שהגיע מן הים.",
    "הקבוצה עברה על המפה ובחרה קטע קצר של דרך שאפשר לתקן בקלות.",
    "מבעד לחלון הגדול ראינו ציפורים קטנות אוספות ענפים לקראת הלילה.",
    "את הסיפור הזה שמעתי בדרך אל {place}, בזמן שחיכינו לחבר שלא הגיע.",
    "את התוכניות הראשונות שמרו במגירה עד שמצאו מקום ראוי לתלות אותן.",
    "אנשי הצוות שלחו הודעה קצרה וביקשו להצטרף לסיבוב הבא בשכונה.",
    "לפני שסגרו את הדלת עברו עוד פעם על המדפים ועל רשימת הספרים.",
    "בפינה השקטה של הגן הכינו שולחן קטן, כוסות ומחברת לציור.",
)
NOTES = ("הדרך משתנה מעט בכל עונה", "מתוך השיחה אחרי המפגש", "עדכון קצר בסוף היום")


@lru_cache(maxsize=48)
def _font(path, size):
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


@lru_cache(maxsize=32)
def _font_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _visual(value):
    # All strings are pure RTL or pure numeric. The final full stop belongs
    # on the visual left. Bullet glyphs are drawn separately.
    return value[::-1] if any("א" <= c <= "ת" for c in value) else value


def variants(index, all_variants=False):
    if all_variants:
        return [(dpi, scan) for dpi in DPIS for scan in (False, True)]
    return [(DPIS[index % len(DPIS)], bool(index // len(DPIS) % 2))]


def page(index, fonts, dpi=150, scan=False, *, ordinary=False):
    """Render one page from a seed and return (PIL image, ordered reference)."""
    if index not in SPLITS["ordinary" if ordinary else "open"] and (ordinary or index not in SPLITS["closed"]):
        raise ValueError("invalid page index")
    if dpi not in DPIS or not fonts:
        raise ValueError("expected a supported DPI and at least one font pair")
    # Each magazine split covers all five families. Page geometry, text, and
    # color choices are independent per page, shared across that page's rasters.
    rng = random.Random((834821 if ordinary else 734892) + index)
    family = ("ordinary" if ordinary else FAMILIES[index % len(FAMILIES)])
    if ordinary and index >= 100:
        family += "_" + CONTROLS[(index - 100) % len(CONTROLS)]
    normal, bold = fonts[rng.randrange(len(fonts))]
    width, height = rng.randrange(1110, 1280), rng.randrange(1460, 1660)
    scale = dpi / 200
    image = Image.new("RGB", (round(width * scale), round(height * scale)), "white")
    draw = ImageDraw.Draw(image)
    blocks, objects = [], []
    place = rng.choice(SUBJECTS)

    def pixels(box):
        return [round(v * scale) for v in box]

    def region(kind, box, fill):
        box = pixels(box)
        draw.rectangle(box, fill=fill)
        objects.append({"kind": kind, "bbox": box})

    def text(kind, value, x, y, size, *, strong=False, color="#151719", marker=None):
        font = _font(bold if strong else normal, max(1, round(size * scale)))
        visual = _visual(value)
        left, top, right, _ = draw.textbbox((0, 0), visual, font=font)
        pos = (round(x * scale) - right, round(y * scale) - top)
        draw.text(pos, visual, font=font, fill=color)
        box = list(draw.textbbox(pos, visual, font=font))
        if marker:
            diameter = size * (.66 if marker != "•" else .35)
            left, center = x + size * .35, (box[1] + box[3]) / (2 * scale)
            shape = pixels((left, center - diameter / 2, left + diameter, center + diameter / 2))
            if marker == "■":
                draw.rectangle(shape, fill="#151719")
            else:
                draw.ellipse(shape, fill="#151719")
            box = [box[0], min(box[1], shape[1]), shape[2] + 1, max(box[3], shape[3] + 1)]
            value = marker + " " + value
        blocks.append({"id": len(blocks), "kind": kind, "text": value, "bbox": box, "bold": strong})

    def story():
        while True:
            for sentence in rng.sample(SENTENCES, len(SENTENCES)):
                yield from sentence.format(place=place).split()

    def flow(words, x, y, widths, step, size, *, kind="body", color="#151719"):
        font = _font(normal, round(size * scale))
        for offset, w in enumerate(widths):
            line = [next(words)]
            while font.getlength(_visual(" ".join([*line, words.next]))) <= w * scale:
                line.append(next(words))
            text(kind, " ".join(line), x, y + offset * step, size, color=color)

    class Words:
        def __init__(self):
            self.words = story()
            self.next = next(self.words)

        def __next__(self):
            current, self.next = self.next, next(self.words)
            return current

    margin = rng.randrange(55, 85)
    right = width - margin
    start = rng.randrange(146, 194)
    size = rng.randrange(22, 28)
    pitch = rng.randrange(30, 36)
    if family.startswith("wrapped"):
        # Dense and aligned on both sides of the inset, as in a magazine.
        pitch = max(size + 3, pitch)
    title = "סיפורי השכונה בעקבות ביקור ליד " + place if family == "three_columns" else "ביקור ליד " + place
    text("headline", title, right, rng.randrange(51, 74), rng.randrange(40, 49), strong=True)
    if ordinary and index >= 100:
        left = margin + 30
        full = width - 2 * margin
        if family.endswith("_letter"):
            text("greeting", "שלום לחברי השכונה", right, start, size)
            words = Words()
            for i in range(3):
                flow(words, right, start + (i * 6 + 2) * pitch, [full] * (4 + i % 2), pitch, size)
            text("signature", "בברכה צוות השכונה", right, start + 24 * pitch, size)
        elif family.endswith("_report"):
            col = (full - 62) // 2
            flow(Words(), right, start, [col] * 14, pitch, size)
            flow(Words(), right - col - 62, start + rng.randrange(12, 27), [col] * 13, pitch, size)
            text("footnote", rng.choice(NOTES), right, height - 135, size - 4)
        elif family.endswith("_contents"):
            for i, subject in enumerate(rng.sample(SUBJECTS, len(SUBJECTS))):
                y = start + i * (pitch + 12)
                text("entry", subject, right, y, size)
                text("page_link", str(5 + i * 4), left, y, size)
                draw.line(pixels((left + 20, y + size / 2, right - 270, y + size / 2)), fill="#a1a1a1")
        else:
            columns = (right - 12, margin + full * .58, margin + full * .29)
            if family.endswith("_form"):
                for i, label in enumerate(("שם המקום", "יום הביקור", "שעת המפגש", "שם הקבוצה", "סוג פעילות", "הערות")):
                    y = start + i * 60
                    text("label", label, right, y, size)
                    stroke = pixels((left, y + size, right - 220, y + size))
                    draw.line(stroke, fill="#707070", width=max(1, round(scale)))
                    if i % 2:
                        text("entry", rng.choice(SUBJECTS), right - 239, y, size)
            else:
                labels = ("שם המוצר", "מספר פריטים", "מחיר ליחידה") if family.endswith("_invoice") else (
                    "שם המקום", "מספר קבוצה", "כמות מבקרים")
                for i, x in enumerate(columns):
                    text("label", labels[i], x, start + 9, size, strong=True)
                for j, subject in enumerate(rng.sample(SUBJECTS, 7)):
                    y = start + 60 * (j + 1) + 9
                    for k, value in enumerate((subject, str(10 + j), str((j + 3) * 7))):
                        text("cell", value, columns[k], y, size)
                if family.endswith("_table") or index % 4 == 0:
                    xs = (margin, columns[2] + 16, columns[1] + 16, right)
                    ys = range(start, start + 481, 60)
                    for x in xs:
                        draw.line(pixels((x, ys[0], x, ys[-1])), fill="#373737", width=max(1, round(scale * 2)))
                    for y in ys:
                        draw.line(pixels((xs[0], y, xs[-1], y)), fill="#373737", width=max(1, round(scale * 2)))
    elif ordinary:
        if index % 5 == 0:
            # An ordinary right-aligned list of prices protects actual unruled tables.
            for i, label in enumerate(("דמי כניסה", "בקבוק מים", "כרטיס נוסף", "דמי משלוח", "סהכ לתשלום")):
                text("label", label, right - 20, start + i * 58, size)
                text("amount", str(3 * (i + 2)), right - width * .43, start + i * 58, size)
        else:
            words = Words()
            for i in range(rng.randrange(2, 5)):
                flow(words, right - (i % 2) * 12, start + i * pitch * 7,
                     [width - margin * 2] * rng.randrange(4, 7), pitch, size)
    else:
        gutter = rng.randrange(44, 83)
        ncols = 3 if family == "three_columns" else 2
        col = (width - margin * 2 - gutter * (ncols - 1)) // ncols
        left_edge = right - col - gutter
        if family.startswith("wrapped"):
            y_top = start + 5 * pitch
            inner_left = margin + rng.randrange(175, 229)
            inner_right = right - rng.randrange(175, 229)
            middle_pitch = max(size + 2, pitch - 4)
            middle_rows = rng.randrange(5, 9)
            y_bottom = y_top + middle_rows * middle_pitch + 14
            tail = y_bottom + 67
            size_inset = size - 2
            right_words, left_words = Words(), Words()
            flow(right_words, right, start, [col] * 4, pitch, size)
            flow(right_words, right, y_top, [right - inner_right - 14] * middle_rows, middle_pitch, size_inset)
            flow(right_words, right, tail, [col] * 5, pitch, size)
            flow(left_words, left_edge, start, [col] * 4, pitch, size)
            flow(left_words, inner_left - 14, y_top, [inner_left - margin - 14] * middle_rows, middle_pitch, size_inset)
            flow(left_words, left_edge, tail, [col] * 5, pitch, size)
            art = (inner_left, y_top - 12, inner_right, y_bottom)
            if family == "wrapped_box":
                region("inset", art, rng.choice(("#223d55", "#4c3447", "#35554b")))
                flow(Words(), inner_right - 22, y_top + 26, [inner_right - inner_left - 44] * 3, pitch, size,
                     kind="box", color="white")
            else:
                region("picture", art, "#7ca6b4")
                x0, y0, x1, y1 = pixels(art)
                w, h = x1 - x0, y1 - y0
                picture = Image.new("RGB", (w, h), "#7ca6b4")
                paint = ImageDraw.Draw(picture)
                for i in range(5):
                    x = w * i / 4
                    top = h * (.35 + .12 * rng.random())
                    paint.ellipse((x - w / 5, top, x + w / 5, h * 1.6), fill="#456f62")
                paint.ellipse((w * .10, h * .12, w * .19, h * .32), fill="#efdd9a")
                image.paste(picture, (x0, y0))
                text("caption", rng.choice(NOTES), inner_right, y_bottom + 9, size - 4)
        else:
            for i in range(ncols):
                x = right - i * (col + gutter)
                y = start + (rng.randrange(0, 18) if i else 0)
                if family == "sidebar" and i == 1:
                    region("sidebar", (x - col - 12, y - 11, x + 13, y + 8 * pitch), "#dce8eb")
                    text("sidebar", "חדשות מן השכונה", x, y, size + 3, strong=True)
                    y += pitch * 1.5
                flow(Words(), x, y, [col] * rng.randrange(5, 8), pitch, size,
                     kind="sidebar" if family == "sidebar" and i == 1 else "body")
            if family == "caption":
                y = start + pitch * 8
                region("picture", (right - col, y, right, y + 166), "#b6c8cc")
                draw.polygon(pixels((right - col, y + 166, right - col / 2, y + 24, right, y + 166)), fill="#5d7c76")
                text("caption", rng.choice(NOTES), right, y + 174, size - 4)
        y = height - rng.randrange(415, 481)
        box_right = right if index % 2 else left_edge
        quote_right = left_edge if index % 2 else right
        region("coloured_box", (box_right - col + 6, y, box_right + 8, y + 128), "#284c67")
        text("box", "מילים בתוך מסגרת", box_right - 10, y + 24, size, strong=True, color="white")
        text("box", "מתוך יומן השכונה", box_right - 10, y + 24 + pitch, size, color="white")
        text("quote", "לכל סיפור יש מקום", quote_right - 18, y + 8, size + 7, strong=True)
        for i, marker in enumerate(BULLETS):
            value = ("הליכה בשביל", "מקום למפגש", "ספרים לילדים")[i]
            text("bullet", value, quote_right - 30, y + 58 + i * (pitch + 5), size, marker=marker)
        text("footnote", rng.choice(NOTES), right, height - 106, size - 5)
    text("page_number", str(index + 1), margin + 36, height - 67, size - 4)
    if scan:
        image = image.filter(ImageFilter.GaussianBlur(radius=.45 * scale))
        image = image.point(lambda p: round(13 + p * .93))
    return image, {
        "page": index, "family": family, "dpi": dpi, "scan": scan, "size": list(image.size),
        "font_sha256": _font_hash(normal), "bold_font_sha256": _font_hash(bold),
        "blocks": blocks, "objects": objects, "reading_order": [b["id"] for b in blocks],
    }


def add_font_args(parser):
    parser.add_argument("--font", action="append", nargs=2, metavar=("REGULAR", "BOLD"), required=True,
                        help="open font pair, repeatable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_font_args(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for index in SPLITS[args.split]:
        for dpi, scan in variants(index, all_variants=args.split != "ordinary"):
            image, gold = page(index, args.font, dpi, scan, ordinary=args.split == "ordinary")
            stem = f"{args.split}-{index:02d}-{dpi}-{'scan' if scan else 'digital'}"
            image.save(args.output / f"{stem}.png", dpi=(dpi, dpi))
            (args.output / f"{stem}.json").write_text(json.dumps(gold, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
