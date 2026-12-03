#!/usr/bin/env python3
"""Generate and read a seeded A4 scan study. All text and numbers are invented (CC0).

Use the same Hebrew font files and stock Tesseract build for every arm. Install
rapidfuzz in the study environment. The 100 new seeds are read only after choice
of repair. Each split covers every angle and DPI; each page has one angle/DPI.
Read each arm against its own checkout. The original raster comparison is
reproducible at commit 4d184741, which retains the experimental switch.
Use --jobs 1 for a sequential run. On a dedicated host set OMP_THREAD_LIMIT=1
and pass its allotted process count with --jobs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rapidfuzz.distance import Levenshtein

ANGLES = tuple(i / 4 for i in range(-6, 7))
DPIS = (150, 200, 300)
CHARGES = ("חניה", "ביקור", "משלוח", "גינון", "ניקיון", "תאורה", "תחזוקה", "ציוד", "הדפסה", "אחסון")
FIELDS = ("טלפון ראשי", "שם הנמען", "טלפון נוסף", "שם הפונה", "טלפון למשרד",
          "שם המבקש", "טלפון חלופי", "שם למשלוח", "מספר הזמנה")
NAMES = ("ציפור נייר", "ענן סגול", "ירח נחושת", "שקד כחול", "ברוש זהב", "סלע רוח")
PROSE = (
    "השער נפתח בבוקר ואור קל נפל על שביל הגינה",
    "על יד החלון עמדה קערה קטנה מלאה בעלי נענע",
    "הרוח עלתה מעל המים ושינתה את כיוון הענפים",
    "בקצה הדרך נשאר עץ אחד ישר וגבוה מכל השאר",
    "בכל פעם שהגשם פסק ראינו את קו הגבעות מרחוק",
    "עוד מעט נצא אל החצר ונראה מה צמח בפינה",
    "האור בחדר נשאר רך עד סוף היום",
    "מחוץ לבית נשמעו הצעדים על האבן הרטובה",
    "לצד השביל מצאנו ענף קטן ועליו כמה עלים חדשים",
    "ריח האדמה הגיע מן הגן מיד לאחר הגשם",
)
FIGURE = re.compile(r"(?<!\d)\d+(?:[,.\-]\d+)*(?!\d)")
NOISE = str.maketrans("", "", "\u200e\u200f\u202a\u202b\u202c\u2066\u2067\u2068\u2069")


def cases(split):
    seed_base = {"develop": 41000, "closed": 76000}[split]
    # Each angle has two charge lists, two forms, a mixed form and prose
    # controls. Rotate DPI assignments across successive angle buckets.
    for i in range(100):
        angle_index, replica = i % len(ANGLES), i // len(ANGLES)
        kind = ("charges", "form", "letter", "charges", "mixed", "form", "letter", "mixed")[replica]
        yield seed_base + i, ANGLES[angle_index], DPIS[(angle_index + replica) % 3], kind


def render(case, fonts):
    seed, angle, dpi, kind = case
    rng = random.Random(seed)
    fontfile = fonts[(seed + seed // 7) % len(fonts)]
    size = rng.choice((9.0, 10.0, 11.0, 12.0))
    font = ImageFont.truetype(fontfile, round(size * dpi / 72))
    scale = dpi / 72
    paper = rng.randint(244, 253)
    image = Image.new("L", (round(210 * dpi / 25.4), round(297 * dpi / 25.4)), paper)
    pen = ImageDraw.Draw(image)
    xright, xleft, y = rng.randint(538, 563), rng.randint(30, 90), rng.randint(108, 155)
    gap = rng.uniform(1.45, 1.95) * size if kind in ("form", "mixed") else rng.uniform(1.7, 2.5) * size
    pairs, truth = [], []

    def put(text, x, y, *, left=False):
        pen.text((round(x * scale), round(y * scale)), text, font=font,
                 fill=rng.randint(12, 35), anchor="ls" if left else "rs", direction="rtl")

    if kind == "letter":
        for line in rng.sample(PROSE, rng.randint(7, 10)):
            put(line, xright, y)
            truth.append(line)
            y += gap
    else:
        labels = CHARGES if kind == "charges" else FIELDS
        for label in rng.sample(labels, rng.randint(7, len(labels))):
            if kind == "charges":
                value = f"{rng.randrange(12, 9999):,}" + (f".{rng.randrange(100):02d}" if rng.random() < .35 else "")
            elif label.startswith("טלפון"):
                value = f"000-{rng.randrange(100, 1000)}-{rng.randrange(1000, 10000)}"
            elif label.startswith("שם"):
                value = NAMES[len(pairs) % len(NAMES)]
            else:
                value = str(rng.randrange(600000, 999999))
            put(label, xright, y)
            put(value, xleft, y, left=True)
            pairs.append((label, value))
            truth.append(f"{label} {value}")
            y += gap * rng.uniform(.93, 1.07)
        if kind == "mixed":
            y += gap
            for label, mark in zip(("בקשה דחופה", "עותק נוסף", "תשובה בכתב"), ("☐", "☑", "☒")):
                put(label, xright, y)
                x = xright - pen.textlength(label, font=font) / scale - 15
                left, top, side = round(x * scale), round((y - size * .72) * scale), round(size * .72 * scale)
                pen.rectangle((left, top, left + side, top + side), outline=30, width=max(1, round(scale * .7)))
                if mark != "☐":
                    pen.line([(left + 2, top + side // 2), (left + side // 3, top + side - 2),
                              (left + side - 2, top + 2)], fill=20, width=max(1, round(scale)))
                if mark == "☒":
                    pen.line((left + 2, top + 2, left + side - 2, top + side - 2), fill=20, width=max(1, round(scale)))
                truth.append(f"{label} {mark}")
                y += gap
    if angle:
        image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=paper)
    noise = np.random.default_rng(seed).integers(-4, 5, size=(image.height, image.width), dtype=np.int16)
    image = Image.fromarray(np.clip(np.asarray(image) + noise, 0, 255).astype("uint8"))
    return image, pairs, truth


def clean(text):
    return " ".join(text.translate(NOISE).split())


def read(case, fonts, arms, model):
    import heocr
    from heocr.pdf import reader

    arm_for_checkout = "geometry" if hasattr(reader, "shallow_skew") else "main"
    if tuple(arms) != (arm_for_checkout,):
        raise RuntimeError(f"This checkout supports only --arm {arm_for_checkout}")
    image, pairs, truth = render(case, fonts)
    buf = io.BytesIO()
    image.save(buf, format="PNG", dpi=(case[2], case[2]), compress_level=0)
    start = time.perf_counter()
    doc = heocr.extract(buf.getvalue(), ocr_model=model, ocr_tick_boxes=True)
    secs = time.perf_counter() - start
    if not doc.pages or doc.pages[0].route != "ocr":
        raise RuntimeError(f"Seed {case[0]} has no OCR page: {doc.unread}")
    lines = [clean(" ".join(c.text for c in row)) for b in doc.blocks for row in b.cells or ()]
    lines += [clean(line.text) for b in doc.blocks for line in b.lines or ()]
    observed = clean(doc.text.replace(" | ", " "))
    target = clean(" ".join(truth))
    gold = Counter(FIGURE.findall(target))
    figures = Counter(FIGURE.findall(observed))
    def paired(label, value):
        return any(clean(label) in line and re.search(r"(?<!\w)" + re.escape(value) + r"(?![\w.,-])", line)
                   for line in lines)

    hits = sum(paired(label, value) for label, value in pairs)
    phones = [(label, value) for label, value in pairs if label.startswith("טלפון")]
    check_rows = [line.rsplit(maxsplit=1) for line in truth if line[-1] in "☐☑☒"]
    result = doc.to_json().encode() + b"\0" + doc.text.encode()
    output = dict(paired=hits, pairs=len(pairs), figures=sum((gold & figures).values()),
                  numbers=sum(gold.values()), edits=Levenshtein.distance(target, observed),
                  chars=len(target), seconds=secs, output=hashlib.sha256(result).hexdigest(),
                  angle=doc.pages[0].signals.get("deskew_degrees", 0),
                  phones=sum(paired(*pair) for pair in phones), phone_rows=len(phones),
                  checks=sum(paired(*pair) for pair in check_rows), boxes=len(check_rows))
    return case, {arm_for_checkout: output}


def task(args):
    return read(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("develop", "closed"))
    parser.add_argument("--font", type=Path, action="append", required=True)
    parser.add_argument("--arm", action="append", choices=("main", "geometry"))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--model", default="heb")
    parser.add_argument("--generate", type=Path, help="Write PNGs and per-page truth instead of running OCR")
    args = parser.parse_args()
    if args.split == "closed" and args.arm is None and not args.generate:
        parser.error("open the second split with explicit arms after selecting the repair")
    cases_ = list(cases(args.split))[:args.limit]
    fonts = [str(font.resolve()) for font in args.font]
    headers = {"split": args.split, "model": args.model,
               "font_sha256": [hashlib.sha256(Path(font).read_bytes()).hexdigest() for font in fonts]}
    if args.generate:
        args.generate.mkdir(parents=True, exist_ok=False)
        for case in cases_:
            image, pairs, truth = render(case, fonts)
            name = args.generate / str(case[0])
            image.save(name.with_suffix(".png"), dpi=(case[2], case[2]))
            name.with_suffix(".json").write_text(json.dumps(dict(case=case, pairs=pairs, lines=truth),
                                                           ensure_ascii=False) + "\n", encoding="utf-8")
        return
    start = time.perf_counter()
    from heocr.pdf import reader

    arm_for_checkout = "geometry" if hasattr(reader, "shallow_skew") else "main"
    arms = args.arm or (arm_for_checkout,)
    if tuple(arms) != (arm_for_checkout,):
        parser.error(f"this checkout supports only --arm {arm_for_checkout}")
    print(json.dumps(headers), flush=True)
    tasks = ((case, fonts, arms, args.model) for case in cases_)

    def emit(results):
        for case, outputs in results:
            print(json.dumps(dict(case=case, arms=outputs)), flush=True)

    if args.jobs == 1:
        emit(map(task, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            emit(pool.map(task, tasks))
    print(json.dumps(dict(wall_seconds=time.perf_counter() - start)), flush=True)


if __name__ == "__main__":
    main()
