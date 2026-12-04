"""Invented Hebrew budget tables with separately seeded open and closed halves."""

from __future__ import annotations

import argparse
import json
from math import ceil
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont


NAMES = (
    ("פרטי התכנית", "לשירות אזורי", "במרכז השכונה", "בשעות הבוקר", "ובימי החופשה", "לפי בקשה", "ולפי תור"),
    ("מספר העובדים", "במשרה מלאה", "בתחילת השנה", "בכל מרכז", "ובהתאם לתקן", "בתום התקופה", "לאחר הביקורת"),
    ("הוצאות הדרכה", "לצוותי הקהילה", "בכל מחוז", "כולל נסיעות", "וללא ציוד", "מתוך הרזרבה", "לכל הרבעון"),
    ("תחזית ההכנסות", "לאחר העדכון", "לרבעון השני", "לפי ההסכם", "כולל מענקים", "מכל האתרים", "עד סוף השנה"),
    ("יתרת התקציב", "להפעלת השירות", "במסגרת ההקצאה", "לקראת הקיץ", "בסעיף הראשי", "לא כולל שכר", "בניכוי הוצאות"),
    ("מספר הפעילויות", "באתרי התרבות", "לתושבי הרובע", "במימון משותף", "לפי התכנית", "במועדים קבועים", "בימי ראשון"),
)


def specimen(split, index, font_path):
    rng = random.Random({"open": 2026120401, "closed": 2026120402}[split] + index)
    dpi = rng.choice((150, 200, 240, 300))
    scale = dpi / 72
    columns = rng.randint(3, 6)
    ruled = index % 2 == 0
    parent = index % 4 >= 2
    single_row = ruled and index % 4 == 0
    skew = rng.choice((0, 0, -.6, .45, .8))
    header_text = rng.sample(NAMES, columns)
    counts = [rng.randint(2, 7) if index % 3 == 0 else rng.choice((1, 1, 2, 4, 7)) for _ in header_text]
    counts[index % columns] = max(2, counts[index % columns])
    font = ImageFont.truetype(str(font_path), round(rng.uniform(9.6, 11) * scale))
    sample = ImageDraw.Draw(Image.new("L", (1, 1)))
    widest = max(sample.textlength(fragment, font=font, direction="rtl") / scale
                 for words, count in zip(header_text, counts, strict=True) for fragment in words[:count])
    column_width = max(rng.randint(65, 81), ceil(widest + rng.randint(12, 18)))
    left = 24
    width = column_width * columns + 2 * left
    centre = [left + (n + .5) * column_width for n in range(columns)]
    pitch = 14
    parent_lines = 2 if parent and index % 8 < 4 else 1
    top = 62 + (pitch * parent_lines + 3 if parent else 0)
    last_header = top + pitch * (max(counts) - 1)
    first_rule = last_header + 10
    body_count = 1 if single_row else rng.randint(3, 5)
    body_spacing = rng.randint(19, 24)
    last_rule = first_rule + body_spacing * body_count
    height = last_rule + 64
    img = Image.new("L", (round(width * scale), round(height * scale)), 255)
    draw = ImageDraw.Draw(img)

    def text(x, y, words):
        draw.text((round(x * scale), round(y * scale)), words, font=font, fill=22, anchor="mm", direction="rtl")

    def rule(y):
        draw.line((round(left * scale), round(y * scale), round((width - left) * scale), round(y * scale)),
                  fill=20, width=max(1, round(.65 * scale)))

    title, note = "דוח פעילות והוצאות לשנת העבודה", "הנתונים בטבלה מעוגלים לשקלים שלמים"
    text(width / 2, 24, title)
    expected = [title]
    if parent:
        groups = [(i, ("תקציב השירותים" if i % 4 == 0 else "התאמות והפרשות"))
                  for i in range(0, columns - 1, 2)]
        for i, name in groups:
            x = (centre[i] + centre[i + 1]) / 2
            text(x, top - pitch * parent_lines - 3, name)
            if parent_lines == 2:
                text(x, top - pitch - 3, "במימון משותף")
        expected.extend(name + (" במימון משותף" if parent_lines == 2 else "") for _, name in reversed(groups))
    headers = []
    for x, words, count in zip(centre, header_text, counts, strict=True):
        fragments = words[:count]
        for y, fragment in enumerate(reversed(fragments)):
            text(x, last_header - y * pitch, fragment)
        headers.append(" ".join(fragments))
    expected.extend(reversed(headers))

    values = rng.sample(range(110, 9899), columns * body_count)
    for row in range(body_count):
        if ruled:
            rule(first_rule + row * body_spacing)
        cells = [str(n) for n in values[row * columns:(row + 1) * columns]]
        for x, cell in zip(centre, cells, strict=True):
            text(x, first_rule + row * body_spacing + body_spacing / 2, cell)
        expected.extend(reversed(cells))
    if ruled:
        rule(last_rule)
    text(width / 2, last_rule + 37, note)
    expected.append(note)
    if skew:
        img = img.rotate(skew, resample=Image.Resampling.BICUBIC, fillcolor=255)
    return img, {"id": f"{split}-{index:02}", "dpi": dpi, "skew": skew, "ruled": ruled, "parent": parent,
                 "columns": columns, "rows": body_count, "expected": expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("open", "closed"))
    parser.add_argument("--font", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    truth = []
    for index in range(20):
        image, ref = specimen(args.split, index, args.font)
        image.save(args.out / (ref["id"] + ".png"), dpi=(ref["dpi"], ref["dpi"]))
        truth.append(ref)
    (args.out / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
