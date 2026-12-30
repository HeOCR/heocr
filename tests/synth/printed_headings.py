"""Invented lines from a Hebrew scan, in page points."""

from heocr.contract import Block, Line, Page

TITLE = "הצמחים לאורך הנחל"
BODY = ("בגדה המזרחית של הנחל צומחים עצי ערבה רבים",
        "וליד השביל אפשר לראות פרחים בין הסלעים",
        "המטיילים חוזרים דרך השער הצפוני של השמורה")


def block(lines):
    box = [fn(line.bbox[i] for line in lines) for i, fn in enumerate((min, min, max, max))]
    return Block("text", "\n".join(line.text for line in lines), source="ocr", page=0, lines=lines, bbox=box,
                 direction="rtl", flags=["ocr_unverified"],
                 ocr={"engine": "crnn", "status": "unverified", "layout_words": sum(len(l._words) for l in lines),
                      "layout_confidence": 90.0})


def scan(separate=False, title=TITLE):
    page = Page(0, 600, 800, "T5", "ocr")
    lines = [Line(title, [190, 80, 410, 100])]
    lines.extend(Line(text, [130, 105 + 16 * i, 470, 115 + 16 * i]) for i, text in enumerate(BODY))
    for line in lines:
        line._words = tuple((word, 90.0) for word in line.text.split())
    return page, [block(lines[:1]), block(lines[1:])] if separate else [block(lines)]
