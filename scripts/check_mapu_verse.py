"""Check the inset on printed page 205 of Mapu's Ahavat Tsiyon (Warsaw, 1902).

Supply PDF page 10 rendered as a 300 dpi grayscale PNG, without its text
layer. Use the 0.4.17 models and Tesseract. No download is made here.

    PYTHONPATH=src python -m scripts.check_mapu_verse mapu-205.png

Source: https://archive.org/download/ahavattsiyon00mapuuoft/ahavattsiyon00mapuuoft.pdf
PDF SHA-256: 7d40d422971d3673041642e9efc1c872a092d6db8440caece26a6e4ea8bfd16b
"""
import argparse
from pathlib import Path

import heocr


def check(doc):
    """Each verse should occur on its own row, once, above the returning prose."""
    rows = ["".join(c for c in line.text if "א" <= c <= "ת") for block in doc.blocks for line in block.lines or ()]
    # Stable fragments in print order. Do not require error-free spelling,
    # vowel marks, or a specific fallback if the first read improves.
    anchors = ("עלראשך", "אמרותטהורות", "דבראל", "מראשצורים", "ויכבדוהו", "יביאולך",
               "הרנינו", "יחדהריעו", "אמרולבתציון", "גויםעריצים", "בניםעלאבות", "וכלהעדי", "ותמרהתעוררה")
    previous = None
    for anchor in anchors:
        hits = [i for i, row in enumerate(rows) if anchor in row]
        if len(hits) != 1 or (previous is not None and hits[0] != previous + 1):
            raise AssertionError(f"Missing, duplicated or misplaced row containing {anchor!r}")
        previous = hits[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    check(heocr.extract(parser.parse_args().page, vlm=None))
    print("Mapu p. 205 passed")
