"""Offline check on the opening page and page 8 of the 3 December 1951 sitting.

Use the 0.4.17 bundled OCR models, Tesseract and the source checkout. Render
PDF pages 1 and 8 at 300 dpi as grayscale PNGs without their text layer.

    PYTHONPATH=src python -m scripts.check_knesset_order k2-01.png k2-08.png

Source: https://fs.knesset.gov.il/2/Plenum/2_ptm_250390.pdf
PDF SHA-256: d2acc4eccccecb51623d1e801f3c99b589b33c75fdc092fa5be585b802528692
"""

import argparse
from pathlib import Path

import heocr


def check(page, text, tables):
    if tables:
        raise AssertionError(f"Page {page} turned running prose into a table")
    text = " ".join(text.split())
    if page == 1:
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
    args = parser.parse_args()
    for page, path in ((1, args.opening), (8, args.continuation)):
        doc = heocr.extract(path, vlm=None)
        check(page, doc.text, any(block.kind == "table" for block in doc.blocks))
        print(f"Page {page} passed")


if __name__ == "__main__":
    main()
