#!/usr/bin/env python3
"""Reproduce the synthetic scan form and digit-bearing table heading study."""
from __future__ import annotations

import argparse
import io
import json
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BIDI = str.maketrans("", "", "\u200e\u200f\u202a\u202b\u202c\u2066\u2067\u2068\u2069")
ITEMS = ("ציוד", "גינון", "חשמל", "הדפסה", "אריזה", "ניקיון", "אחסון", "תחזוקה")


def clean(text):
    return " ".join(text.translate(BIDI).split())


def cases(split):
    first = {"develop": 53200, "closed": 83200}[split]
    for i in range(50):
        yield first + i, (150, 200, 300)[i % 3], "fields" if i % 2 else "header", (0, 0, 0, -.5, .5)[i // 2 % 5]


def generate(case, fonts):
    seed, dpi, kind, tilt = case
    rng = random.Random(seed)
    scale = dpi / 72
    font_size = rng.choice((10, 11, 12))
    regular = ImageFont.truetype(fonts[seed % len(fonts)], round(font_size * scale))
    paper = rng.randint(246, 252)
    image = Image.new("L", (round(210 * dpi / 25.4), round(297 * dpi / 25.4)), paper)
    pen = ImageDraw.Draw(image)

    def text(s, x, y):
        pen.text((round(x * scale), round(y * scale)), s, font=regular, fill=rng.randint(15, 35),
                 anchor="rs", direction="rtl")

    x = rng.randint(530, 563)
    y = rng.randint(95, 125)
    pairs, heading = [], ()
    if kind == "fields":
        value_x = rng.choice((125, 175, 225, 280, 335, 390))
        labels = rng.sample(("טלפון לחזרה:", "טלפון במשרד:", "תאריך הרישום:", "תאריך מסירה:"), 4)
        text("טופס פרטי הבקשה", x, y - 32)
        text("נא לבדוק את הפרטים לפני שליחת העותק", x, y)
        for label in labels:
            y += rng.randint(26, 41)
            if label.startswith("טלפון"):
                value = f"000-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"
            else:
                value = f"{rng.randint(11, 28)}/{rng.randint(10, 12)}/{rng.randint(2020, 2028)}"
            text(label, x, y)
            text(value, value_x, y)
            pairs.append((label, value))
        text("אפשר לשמור עותק של הטופס לעיון נוסף", x, y + 31)
        text("השדות שלעיל נכתבו לצורך הדוגמה בלבד", x, y + 48)
    else:
        spans = (x, x - rng.randint(157, 175), rng.randint(67, 140))
        heading = (("סעיף", "2024", "2025"), ("פריט", "רבעון 1", "רבעון 2"),
                   ("תיאור", "תכנון", "2025"), ("סעיף", "רבעון 3", "בפועל"))[seed % 8 // 2]
        text("סיכום חיובים לפי פריט ולפי תקופה", x, y - 65)
        text("להלן החיובים שנרשמו במשך התקופה לפי הפריטים שהוזמנו והעבודות שבוצעו", x, y - 45)
        text("הסכומים מפורטים לפי טורי התקופות, כדי שאפשר יהיה להשוות אותם לכל פריט", x, y - 27)
        for label, edge in zip(heading, spans, strict=True):
            text(label, edge, y)
        for item in rng.sample(ITEMS, rng.randint(4, 7)):
            y += font_size * rng.uniform(2.25, 2.85)
            for value, edge in zip((item, *(str(rng.randrange(70, 999)) for _ in range(2))), spans, strict=True):
                text(value, edge, y)
        text("כל הסכומים נרשמו לצורך הדוגמה", x, y + 36)
    if tilt:
        image = image.rotate(tilt, resample=Image.Resampling.BICUBIC, fillcolor=paper)
    noise = np.random.default_rng(seed).integers(-4, 5, size=(image.height, image.width), dtype=np.int16)
    image = Image.fromarray(np.clip(np.asarray(image) + noise, 0, 255).astype("uint8"))
    return image, pairs, heading


def score(args):
    import heocr

    case, fonts = args
    image, pairs, heading = generate(case, fonts)
    buf = io.BytesIO()
    image.save(buf, format="PNG", dpi=(case[1], case[1]), compress_level=0)
    start = time.perf_counter()
    doc = heocr.extract(buf.getvalue(), ocr_model="heocr_modern_measured", ocr_tick_boxes=True)
    seconds = time.perf_counter() - start
    grids = [[[clean(cell.text) for cell in row] for row in block.cells] for block in doc.blocks if block.cells]
    lines = [clean(line.text) for block in doc.blocks for line in block.lines or []]
    rows = [row for block in doc.blocks for row in
            ([" ".join(clean(cell.text) for cell in cells) for cells in block.cells] if block.cells
             else [clean(line.text) for line in block.lines or []])]

    def contains(text, row):
        return bool(re.search(r"(?<![\w/.-])" + re.escape(text) + r"(?![\w/.-])", row))

    field_hits = [any(contains(label.rstrip(":"), row) and contains(value, row) for row in rows) for label, value in pairs]
    digit_cells = [index for index, label in enumerate(heading) if any(char.isdigit() for char in label)]
    names = max((sum(i < len(grid[0]) and heading[i] == grid[0][i] for i in digit_cells) for grid in grids), default=0)
    complete = " ".join(heading)
    at = next((i for i, row in enumerate(rows) if row == complete), None)
    data_at = next((i for i, row in enumerate(rows) if row.split() and row.split()[0] in ITEMS
                    and any(char.isdigit() for char in row)), None)
    return dict(case=case, pairs=pairs, field_hits=field_hits, expected_heading=heading, names=names,
                heading_in_order=bool(heading) and at is not None and data_at is not None and at < data_at,
                digit_cells=len(digit_cells), full_heading=any(grid[0] == list(heading) for grid in grids),
                grids=grids, lines=lines, scan_turn=doc.pages[0].signals.get("deskew_degrees", 0), seconds=seconds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("develop", "closed"))
    p.add_argument("--font", action="append", required=True)
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    start = time.perf_counter()
    tasks = ((case, a.font) for case in cases(a.split))

    def emit(results):
        for output in results:
            print(json.dumps(output, ensure_ascii=False), flush=True)

    if a.jobs == 1:
        emit(map(score, tasks))
    else:
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            emit(pool.map(score, tasks))
    print(json.dumps(dict(wall_seconds=time.perf_counter() - start)), flush=True)
