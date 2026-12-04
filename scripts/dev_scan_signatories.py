"""Compare scanned signature blocks on invented development and closed pages."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from io import BytesIO
import json
import random
import unicodedata

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from rapidfuzz.distance import Levenshtein

import heocr


PEOPLE = ("ליה נווה", "הדר עופר", "אדם ורדי", "נגה שחר", "עדי חורש", "אלה פלג", "עומר להב", "גילי ברק")
OFFICES = ("מנהלת המחלקה", "ראש הוועדה", "ממונה על הבדיקות", "מנהל אגף הרישום",
           "יושבת ראש המועצה", "סגנית מנהלת האגף", "ראש צוות הבדיקה", "מנהלת משאבי אנוש")
PARAGRAPH = (
    "לאחר בדיקת הטפסים והמסמכים הוחלט לאשר את מסירת ההודעה לכל המשתתפים.",
    "כל פנייה שהגיעה לפני המועד נבדקה באופן עצמאי ונשלחה לעיון חברי הוועדה.",
    "המחלקה תאסוף את ההערות ותפרסם לציבור את סדרי העבודה המעודכנים באתר.",
    "החברים קיבלו את המסמך המתוקן וביקשו להשאיר עותק נוסף לשימוש עובדי האגף.",
)


def letters(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalpha())


def render(seed, control, font_path):
    rng = random.Random(seed)
    dpi = rng.choice((150, 200, 300))
    scale = dpi / 72
    image = Image.new("L", (round(595 * scale), round(842 * scale)), 255)
    draw = ImageDraw.Draw(image)
    size = rng.uniform(9.5, 11.5)
    font = ImageFont.truetype(font_path, round(size * scale))
    title_font = ImageFont.truetype(font_path, round((size + 2.5) * scale))
    expected = []

    def put(text, x, y, *, anchor="rt", face=font):
        draw.text((x * scale, y * scale), text, fill=20, font=face, anchor=anchor, direction="rtl")

    title = "הודעה לציבור על סיום הבדיקה"
    put(title, 298, 79, anchor="mt", face=title_font)
    expected.append(title)
    y = 116
    for paragraph in rng.sample(PARAGRAPH, len(PARAGRAPH)):
        for text in (paragraph, "תשובה מפורטת תימסר לכל מי שביקש אותה במועד."):
            put(text, 518, y)
            expected.append(text)
            y += size * 1.45
        y += size * .65

    pairs = []
    if control == "amounts":
        for label, amount in (("דמי רישום", "21"), ("הוצאות משלוח", "42"), ("בדיקת מסמכים", "68"),
                              ("הפקת עותק", "34"), ("סכום כולל", "165")):
            put(label, 501, y)
            put(amount, 216, y)
            expected.extend((label, amount))
            y += size * 1.8
    else:
        for n in range(1 if control else rng.choice((1, 2, 2))):
            names = rng.sample(PEOPLE, 2)
            jobs = rng.sample(OFFICES, 2)
            right = rng.uniform(330, 430)
            left = right - rng.uniform(110, 185)
            y += rng.uniform(16, 30)
            signers = list(zip((right, left), names, jobs, strict=True))
            if control == "letter":
                signers = signers[:1]
            for x, name, job in signers:
                put(name, x, y, anchor="mt")
                put(job, x, y + size * 1.38, anchor="mt")
                expected.extend((name, job))
                if not control:
                    pairs.append(name + job)
            y += size * 2.1
    end = "אפשר לפנות למזכירות לקבלת פרטים נוספים."
    put(end, 518, y + 35)
    expected.append(end)
    image = image.filter(ImageFilter.GaussianBlur(.38 * dpi / 150)).point(lambda value: 12 + round(value * .94))
    png = BytesIO()
    image.save(png, "PNG", dpi=(dpi, dpi), compress_level=1)
    return png.getvalue(), "\n".join(expected), pairs


def score(case):
    seed, control, font = case
    image, truth, pairs = render(seed, control, font)
    doc = heocr.extract(image)
    if (not doc.pages or "ocr_failed" in doc.pages[0].flags
            or doc.components.get("tesseract:lang") != "heocr_modern_measured"):
        raise RuntimeError("The pinned OCR model did not read the synthetic page")
    want, read = letters(truth), letters(doc.text)
    a, b = Counter(want), Counter(read)
    bag = max(sum((a - b).values()), sum((b - a).values()))
    return dict(seed=seed, control=control, pairs=len(pairs), together=sum(letters(pair) in read for pair in pairs),
                ordered=Levenshtein.distance(want, read), bag=bag,
                flagged="reading_order_ocr_signatories" in doc.pages[0].flags,
                text=hashlib.sha256(doc.text.encode()).hexdigest(),
                record=hashlib.sha256(json.dumps(doc.to_dict(), sort_keys=True).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("develop", "closed"))
    parser.add_argument("--font", required=True, action="append")
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 17))
    args = parser.parse_args()
    start = 37600 if args.split == "develop" else 99330
    suites = [None] * 20 + ["letter", "amounts"] * 5
    cases = [(start + i, control, args.font[i % len(args.font)]) for i, control in enumerate(suites)]

    def emit(results):
        for row in results:
            print(json.dumps(row), flush=True)

    if args.jobs == 1:
        emit(map(score, cases))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as worker:
            emit(worker.map(score, cases))


if __name__ == "__main__":
    main()
