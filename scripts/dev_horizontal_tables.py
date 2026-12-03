#!/usr/bin/env python3
"""Validate horizontal-rule tables and non-table controls with invented scans."""
import argparse
import io
import json
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from PIL import Image, ImageDraw, ImageFont
from rapidfuzz.distance import Levenshtein

import heocr


SUBJECTS = ("אחסון ארגזים", "אספקת נייר", "בניית מדף", "גידול ירקות",
            "הדפסת דפים", "הזזת ציוד", "חידוש לוחות", "חלוקת כלים",
            "כביסת בדים", "מיון תיקים", "ניקוי החלון", "סידור כיסאות",
            "עטיפת נרות", "פינוי שולחן", "צביעת הדלת", "קליטת משלוחים",
            "רישום החבילות", "שטיפת רצפה", "תחזוקת המדפסת", "תיקון הידית")
AREAS = ("חדר ישיבות", "משרד ראשי", "כניסה צדדית", "מחסן מערבי", "חצר פנימית")


def make(seed, fonts, kind):
    rng = random.Random(seed)
    dpi = (150, 200, 240)[seed % 3]
    scale = dpi / 72
    font_size = rng.choice((10, 11, 12, 13))
    font = ImageFont.truetype(fonts[seed % len(fonts)], round(font_size * scale))
    ink = rng.randint(15, 38)
    image = Image.new("L", (round(595 * scale), round(842 * scale)), rng.randint(240, 254))
    draw = ImageDraw.Draw(image)
    left, right = rng.randint(42, 65), rng.randint(530, 556)
    tracks = right - 12, rng.randint(267, 338), rng.randint(163, 214)
    thickness = max(1, round(rng.choice((0.35, 0.6, 0.8)) * scale))
    y = rng.randint(100, 156)
    count = rng.randint(8, 17)
    table = []

    def rule(y, start=left, end=right):
        draw.line((round(start * scale), round(y * scale), round(end * scale), round(y * scale)),
                  fill=ink, width=thickness)

    def text(value, x, y):
        draw.text((round(x * scale), round(y * scale)), value, font=font, fill=ink, anchor="rs", direction="rtl")

    heading = ("תיאור העבודה", "כמות", "מדור") if kind != "prose" else ("תדריך עבודה למחסן",)
    if kind == "box":
        rule(y - 4)
    for label, x in zip(heading, tracks):
        text(label, x, y + font_size)
    y += 2 * font_size
    rule(y)
    table.append(heading)
    top, bottom = y - 2 * font_size - 4, y
    for i, task in enumerate(rng.sample(SUBJECTS, count)):
        if kind == "prose":
            row = (f"{task} לפי הרשימה המצורפת לחוברת שנמסרה לכל עובדי הסדנה",)
        else:
            amount = "" if kind == "horizontal" and rng.random() < .16 else str(rng.randrange(12, 980))
            row = (task, amount, rng.choice(AREAS))
        wrap = kind == "horizontal" and (i % 6 == 2 or i == count - 2 and seed % 2)
        for value, x in zip(row, tracks):
            text(value, x, y + font_size + 3)
        if wrap:
            more = "לפי רשימת הבוקר"
            text(more, tracks[0], y + 2 * font_size + 5)
            row = (row[0] + " " + more, *row[1:])
        table.append(row)
        y += (font_size + 4) * (2 if wrap else 1) + rng.randint(5, 12)
        if kind != "plain":
            rule(y)
        bottom = y
    if kind == "box":
        for x in (left, 224, 369, right):
            draw.line((round(x * scale), round(top * scale), round(x * scale), round(bottom * scale)),
                      fill=ink, width=thickness)
    foot = "הדו״ח נכתב לצורך תרגול בלבד"
    text(foot, right - 8, y + 37)
    expected = " ".join(word for row in [*table, (foot,)] for word in row)
    png = io.BytesIO()
    image.save(png, format="PNG", dpi=(dpi, dpi))
    return png.getvalue(), expected, len(table)


def letters(text):
    return "".join(ch for ch in text if ch.isalnum())


def score(task):
    png, expected, rows = make(*task)
    doc = heocr.extract(png, join_paragraphs=False)
    a, b = letters(expected), letters(doc.text)
    sizes = [len(block.cells) for block in doc.blocks if block.cells]
    return dict(pages=1, table_pages=bool(sizes), complete=sizes == [rows],
                wrong=Levenshtein.distance(a, b), length=len(a),
                missing=sum((Counter(a) - Counter(b)).values()),
                extra=sum((Counter(b) - Counter(a)).values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("develop", "closed"))
    parser.add_argument("--font", action="append", required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    start = time.monotonic()
    first = {"develop": 21546, "closed": 66621}[args.split]
    def study(mapper):
        for offset, (kind, count) in enumerate((("horizontal", 20), ("plain", 4), ("prose", 4), ("box", 2))):
            outcome = Counter()
            tasks = ((first + 500 * offset + index, args.font, kind) for index in range(count))
            for result in mapper(score, tasks):
                outcome.update(result)
            print(json.dumps({"kind": kind, **outcome}), flush=True)

    if args.jobs == 1:
        study(map)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            study(pool.map)
    print(json.dumps({"seconds": round(time.monotonic() - start, 2)}))


if __name__ == "__main__":
    main()
