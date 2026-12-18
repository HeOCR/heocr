"""Manual CLI smoke test with an invented, raster-only Hebrew document."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

TITLE = "מסע בין הרים ובין שדות"
RIGHT = [
    "בבוקר יצאנו אל הדרך הארוכה",
    "השמש עלתה מעל ההרים",
    "רוח קלה נשבה בין עצי היער",
    "לצד השביל פרחו פרחים לבנים",
    "חלפנו על פני בתים קטנים",
    "בעמק מצאנו מעיין מים צלולים",
    "שתינו מעט והמשכנו ללכת",
    "מעלינו עפו ציפורים בשמים",
    "נערה קראה לנו מן הגבעה",
    "והראתה לנו את הדרך לכפר",
    "הילדים חיכו ליד השער הגדול",
    "וכולם שמחו לראות אותנו",
]
LEFT = [
    "בצהריים הגענו לשדה הפתוח",
    "ראינו שם קבוצה של מטיילים",
    "יחד ישבנו בצל עץ הזית",
    "הוצאנו לחם וגבינה מן התיק",
    "לאחר הארוחה נחנו מעט",
    "מולנו נפרש נוף ירוק ומרהיב",
    "לקראת הערב חזרנו בשביל",
    "הפעם בחרנו בדרך הקצרה",
    "אורות העיר נראו מרחוק",
    "לאט ירד הלילה על הבתים",
    "סגרנו בשקט את הדלת",
    "ומיד נרדמנו אחרי יום נפלא",
]


def make_scan(pdf, font_path):
    font = ImageFont.truetype(str(font_path), 54)
    title = ImageFont.truetype(str(font_path), 76)
    image = Image.new("RGB", (2200, 2480), "white")
    draw = ImageDraw.Draw(image)
    draw.text(
        (1100, 175), TITLE, font=title, anchor="mm", fill="black", direction="rtl"
    )
    for x, lines in [(2060, RIGHT), (970, LEFT)]:
        for i, text in enumerate(lines):
            draw.text(
                (x, 390 + i * 91 + 70 * (i // 4)),
                text,
                font=font,
                anchor="ra",
                fill="black",
                direction="rtl",
            )
    image.save(pdf, resolution=250)


def check(font_path):
    with TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "columns.pdf"
        make_scan(pdf, font_path)
        subprocess.run(
            [
                "docling",
                "--allow-external-plugins",
                "--ocr-engine",
                "heocr",
                "--device",
                "cpu",
                "--num-threads",
                "1",
                pdf.name,
            ],
            check=True,
            cwd=tmp,
        )
        result = " ".join(pdf.with_suffix(".md").read_text(encoding="utf-8").split())
        position = 0
        for line in [TITLE, *RIGHT, *LEFT]:
            start = result.find(line, position)
            if start < 0 or result.count(line) != 1:
                raise ValueError(f"Missing, duplicated or out of order: {line!r}")
            position = start + len(line)
        print("Heading, 12 right-column lines and 12 left-column lines in order.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "font", type=Path, help="Path to a Hebrew-capable TrueType font"
    )
    check(parser.parse_args().font)
