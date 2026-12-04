"""Invented Hebrew regulations with margin headings, plus label/amount controls.

Use an open Hebrew font with Pillow's RAQM support. Each specimen yields the
raster and a reference with the locations and order of its lines.
"""

from __future__ import annotations

import argparse
import json
from math import cos, radians, sin
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw, ImageFont


BODY = (
    "הוועדה תפרסם הודעה מסודרת באתר ותשלח העתק לרשות המקומית",
    "המבקש ימסור פרטים מלאים על הפעילות שהתבצעה במשך השנה",
    "התכנית תכלול מועדים קבועים לבדיקת התאמה לכללים המעודכנים",
    "הגורם האחראי יעביר חוות דעת מנומקת לפני קבלת החלטה",
    "העובדים יקבלו הודעה בכתב על כל שינוי הנוגע להפעלת השירות",
    "הבקשות ייבדקו במרכז האזורי לפי סדר הגעתן אל המשרד",
    "המסמכים יעמדו לעיון הציבור במשך התקופה שנקבעה בהודעה",
    "הוראות הסעיף יחולו בכל מקום שהוכר בהחלטה של הוועדה",
    "הרשם רשאי לבקש אסמכתאות נוספות לשם בירור פרטי הבקשה",
    "הפרסום יפרט את זכויות המשתתפים ואת הדרכים להגשת ערר",
    "כל תיקון בפרטים יירשם בפנקס בידי הגורם שהוסמך לכך",
    "הרשות תודיע מראש על שינוי שעות הקבלה במרכז השירות",
)
NOTES = (
    ("הגשת בקשה", "לרשות המקומית", "במועד שנקבע", "באופן מקוון"),
    ("בדיקה נוספת", "של המסמכים", "לפי תקנה 7", "במרכז האזורי"),
    ("מסירת הודעה", "לכל העובדים", "ולגורם המפקח", "בכתב"),
    ("תיקון פרטים", "לאחר ההחלטה", "בפנקס הבקשות", "של המבקשים"),
    ("סדרי פרסום", "לציבור הרחב", "לפי תקנה 12", "בעת חירום"),
    ("תחילת ההוראות", "במרכז החדש", "בתום החודש", "ללא דיחוי"),
)


def specimen(split: str, index: int, font_path: Path):
    rng = Random({"open": 261204031, "closed": 261204032, "controls": 261204033}[split] + 1024 * index)
    control = split == "controls"
    right = index % 2 == 0 and not control
    dpi = rng.choice((150, 180, 200, 240, 300))
    scale = dpi / 72
    angle = rng.choice((0, 0, -.7, -.35, .4, .75))
    regular_size = rng.uniform(10, 12)
    body_font = ImageFont.truetype(str(font_path), round(regular_size * scale))
    note_font = ImageFont.truetype(str(font_path), round(regular_size * scale * rng.choice((.78, .88, 1))))
    gap = rng.choice((6, 9, 13, 18, 25))
    full_width = rng.randint(310, 355)
    pitch = rng.uniform(14, 17)
    note_pitch = rng.uniform(10, 14)
    n_sections = rng.randint(4, 6)
    margin = 29
    note_width = 89
    b_left = margin if right else margin + note_width + gap
    b_right = b_left + full_width
    rail = rng.choice((0, 0, 13))
    width = b_right + margin + rail + (note_width + gap if right else 0)
    groups = []
    y = 44
    active = set(rng.sample(range(n_sections), rng.randint(1, n_sections)))
    for i in range(n_sections):
        lines = rng.sample(BODY, rng.randint(3, 5))
        note = NOTES[(i + index) % len(NOTES)][:rng.randint(1, 4)] if i in active else ()
        if control:
            note = (f"{rng.randint(10, 300)}.50 ₪", rng.choice(("המבקש", "השולח", "הרשות")))
        groups.append((i + 1, y, lines, note))
        y += max(len(lines) * pitch, len(note) * note_pitch + 3) + rng.choice((2, 4, 7, 11))
    size = (round(width * scale), round((y + 24) * scale))
    raster = Image.new("L", size, 255)
    draw = ImageDraw.Draw(raster)
    expected = []
    sections = []

    def text(x, y, words, font, anchor="rt"):
        at = (round(x * scale), round(y * scale))
        options = dict(font=font, anchor=anchor, direction="rtl")
        draw.text(at, words, fill=22, **options)
        return draw.textbbox(at, words, **options)

    for n, y, body, heading in groups:
        note_lines = []
        for i, line in enumerate(heading):
            line_y = y + i * note_pitch + rng.choice((0, .5, 1.2, 2))
            box = text(width - margin if right else margin, line_y, line, note_font, "rt" if right else "lt")
            note_lines.append({"text": line, "bbox": box})
        body_lines = []
        for i, line in enumerate(body):
            label = f"{n}."
            line_y = y + i * pitch
            visible = line.split()
            if i == len(body) - 1:
                visible = visible[:rng.randint(4, len(visible) - 1)]
            if i != 0 or rail:
                numbered = visible
            else:
                numbered = [label, *visible]
            lengths = [draw.textlength(word, font=body_font, direction="rtl") / scale for word in numbered]
            space = (full_width - sum(lengths)) / (len(lengths) - 1) if i < len(body) - 1 else 3.5
            words, x = [], b_right
            for word, length in zip(numbered, lengths, strict=True):
                words.append(text(x, line_y, word, body_font))
                x -= length + space
            if i == 0 and rail:
                words.append(text(b_right + rail, line_y, label, body_font))
            visible = ([label, *visible] if i == 0 else visible)
            body_lines.append({"text": " ".join(visible), "bbox": [min(w[0] for w in words), min(w[1] for w in words),
                                                                   max(w[2] for w in words), max(w[3] for w in words)]})
        sections.append({"body": body_lines, "heading": note_lines})
        expected.extend(line["text"] for line in (note_lines + body_lines if right else body_lines + note_lines))

    if angle:
        raster = raster.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
        c, s = cos(radians(angle)), sin(radians(angle))
        cx, cy = size[0] / 2, size[1] / 2
        for section in sections:
            for line in section["body"] + section["heading"]:
                x0, y0, x1, y1 = line["bbox"]
                corners = [((x - cx) * c + (y - cy) * s + cx, -(x - cx) * s + (y - cy) * c + cy)
                           for x in (x0, x1) for y in (y0, y1)]
                xs, ys = zip(*corners)
                line["bbox"] = [min(xs), min(ys), max(xs), max(ys)]
    return raster, {"id": f"{split}-{index:02}", "dpi": dpi, "angle": angle, "right": right,
                    "sections": sections, "expected": expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("open", "closed", "controls"))
    parser.add_argument("--font", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    truth = []
    for index in range(20 if args.split == "controls" else 40):
        image, ref = specimen(args.split, index, args.font)
        image.save(args.out / (ref["id"] + ".png"), dpi=(ref["dpi"], ref["dpi"]))
        truth.append(ref)
    (args.out / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
