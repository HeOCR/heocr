#!/usr/bin/env python3
"""Validate ordered column lists and paired-table controls with invented scans."""
import argparse
import io
import json
import random
import time
from collections import Counter

from PIL import Image, ImageDraw, ImageFont
from rapidfuzz.distance import Levenshtein

import heocr


ITEMS = (
    "אבקה", "אגוז", "אדמה", "אורן", "אזוב", "ביצה", "בקבוק", "ברוש",
    "גבעול", "גזע", "גרגיר", "דבש", "דגן", "דקל", "הדס", "ורד", "זית",
    "חבל", "חיטה", "חרוב", "חלון", "טיפה", "יער", "ירק", "כלנית", "לימון",
    "לפת", "מגבת", "מלח", "משמש", "נייר", "נוצה", "נר", "סבון", "סירה",
    "ספל", "עלה", "ענף", "עציץ", "פנס", "פרח", "צבע", "צמר", "קמח",
    "קש", "רוזמרין", "רימון", "שיבולת", "שקד", "תאנה", "תבלין", "תמר",
)
FINAL = str.maketrans("ךםןףץ", "כמנפצ")


def make(seed, fonts, kind):
    rng = random.Random(seed)
    dpi = (150, 200, 225)[seed % 3]
    scale = dpi / 72
    font = ImageFont.truetype(fonts[seed % len(fonts)], round(rng.choice((11, 12, 13)) * scale))
    image = Image.new("L", (round(595 * scale), round(842 * scale)), rng.randint(245, 253))
    draw = ImageDraw.Draw(image)

    def put(text, x, y):
        draw.text((round(x * scale), round(y * scale)), text, font=font,
                  fill=rng.randint(12, 35), anchor="rs", direction="rtl")

    count = rng.randint(8, 13)
    ordered = sorted(rng.sample(ITEMS, count * 2), key=lambda word: word.translate(FINAL))
    columns = [ordered[:count], ordered[count:]]
    if kind == "numbered":
        rng.shuffle(ordered)
        columns = [[f"({1 + col * count + row}) {word}" for row, word in enumerate(words)]
                   for col, words in enumerate((ordered[:count], ordered[count:]))]
    elif kind == "amounts":
        columns[1] = [str(rng.randint(120, 990)) for _ in range(count)]
    elif kind == "pairs":
        rng.shuffle(columns[1])

    right = rng.randint(478, 548)
    left = right - rng.randint(152, 218)
    title = "רשימת ציוד למחסן"
    subtitle = "הפריטים המופיעים להלן מיועדים לשימוש בקורס"
    foot = "הטופס לדוגמה נועד לתרגול בלבד"
    y = rng.randint(125, 170)
    put(title, right - 95, y - 60)
    put(subtitle, right, y - 38)
    pitch = rng.randint(15, 22)
    for row, cells in enumerate(zip(*columns, strict=True)):
        for x, text in zip((right, left), cells, strict=True):
            put(text, x, y + row * pitch)
    put(foot, right, y + count * pitch + 35)
    body = ([word for column in columns for word in column] if kind in ("alpha", "numbered")
            else [word for row in zip(*columns, strict=True) for word in row])
    expected = " ".join([title, subtitle, *body, foot])
    png = io.BytesIO()
    image.save(png, format="PNG", dpi=(dpi, dpi))
    return png.getvalue(), expected


def letters(text):
    return "".join(ch for ch in text if ch.isalnum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("develop", "closed"))
    parser.add_argument("--font", action="append", required=True)
    args = parser.parse_args()
    start = time.monotonic()
    first = {"develop": 31820, "closed": 79381}[args.split]
    for kind, count in (("alpha", 14), ("numbered", 6), ("amounts", 6), ("pairs", 4)):
        outcome = Counter()
        for index in range(count):
            png, expected = make(first + index, args.font, kind)
            doc = heocr.extract(png, join_paragraphs=False)
            a, b = letters(expected), letters(doc.text)
            outcome.update(pages=1, tables=bool(any(block.cells for block in doc.blocks)),
                           wrong=Levenshtein.distance(a, b), length=len(a),
                           missing=sum((Counter(a) - Counter(b)).values()),
                           extra=sum((Counter(b) - Counter(a)).values()))
        print(json.dumps({"kind": kind, **outcome}), flush=True)
        first += 500
    print(json.dumps({"seconds": round(time.monotonic() - start, 2)}))


if __name__ == "__main__":
    main()
