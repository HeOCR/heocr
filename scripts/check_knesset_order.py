"""Offline reading-order checks for the 3 December 1951 and 12 November 1963 sittings.

Use the 0.4.17 bundled OCR models, Tesseract and the source checkout. Render
1951 pages 1 and 8 and 1963 page 1 at 300 dpi as grayscale PNGs without their text layers.

    PYTHONPATH=src python -m scripts.check_knesset_order k2-01.png k2-08.png k5-01.png

Source: https://fs.knesset.gov.il/2/Plenum/2_ptm_250390.pdf
PDF SHA-256: d2acc4eccccecb51623d1e801f3c99b589b33c75fdc092fa5be585b802528692

Source: https://fs.knesset.gov.il/5/Plenum/5_ptm_252058.pdf
PDF SHA-256: f3a90116b7cfccd10919f78c51c2dfce87bd3868bb952f2f2249ad27fa2aa985
"""

import argparse
from pathlib import Path

import heocr


def check(page, text, tables):
    if tables:
        raise AssertionError(f"Page {page} turned running prose into a table")
    text = " ".join(text.split())
    if page == "1963/1":
        # The left continuation belongs to the announcement above item B.
        phrases = ("כי היום הונח על שולחן הכנסת", "חוק הבחירות", "הצעת חבר-הכנסת",
                   "שאילתות ותשובות", "אבקש את סגן שר הפנים", "רישום נישואין",
                   "לפיזור האוכלוסיה בעשרים")
    elif page == 1:
        phrases = ("והודעת", "הממשלה על", "עשרה דקות", "חילופי", "בוועדות הכנסת", "לפני שנעבור")
    else:
        phrases = ("כי ביטול עונש-המוות מפחית", "המשפטית של חנינה", "דין של מוות")
    start = 0
    for phrase in phrases:
        pos = text.find(phrase, start)
        if pos < 0:
            raise AssertionError(f"Page {page} missing or out of order: {phrase}")
        start = pos + len(phrase)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opening", type=Path)
    parser.add_argument("continuation", type=Path)
    parser.add_argument("later_opening", type=Path, nargs="?", help="First page of the 1963 sitting")
    args = parser.parse_args()
    pages = [(1, args.opening), (8, args.continuation)]
    if args.later_opening:
        pages.append(("1963/1", args.later_opening))
    for page, path in pages:
        doc = heocr.extract(path, vlm=None)
        check(page, doc.text, any(block.kind == "table" for block in doc.blocks))
        print(f"Page {page} passed")


if __name__ == "__main__":
    main()
