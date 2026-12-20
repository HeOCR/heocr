"""Why ``line_crop.text_band`` refuses an image of one line, with the numbers behind each test.

    python -m heocr.ocr.band_reason IMAGE [IMAGE ...]

prints one JSON object per image: the refusing test (``reason``, empty when a band is found) and the values the tests
look at. It prints no text and no pixels; the values are sizes, shares and counts."""

from __future__ import annotations

import json
import sys


def text_band_reason(image) -> dict:
    """The refusing test of ``line_crop.text_band(image, veto=False)`` and the numbers behind the tests, for one image."""
    import numpy as np
    from PIL import Image

    from heocr.ocr.line_crop import _ruling, band_and_reason
    from heocr.ocr.regions import paper_level

    gray = image.convert("L")
    band, reason = band_and_reason(gray, veto=False)
    out = {"reason": reason, "width": gray.width, "height": gray.height, "aspect": round(gray.width / gray.height, 2)}
    sample = gray.copy()
    sample.thumbnail((1200, 400), Image.Resampling.BOX)
    pixels = np.asarray(sample)
    paper = paper_level(sample)
    ink = pixels < paper - 30
    rows = ink.sum(axis=1)
    out.update(paper=int(paper), darkest=int(pixels.min()), contrast=int(paper - pixels.min()),
               ink_fraction=round(float(ink.mean()), 4), peak=int(rows.max()))
    columns = np.flatnonzero(ink.any(axis=0))
    if columns.size and rows.max() >= 2:
        width = int(columns[-1] - columns[0]) + 1
        peak = int(rows.max())
        occupied = np.flatnonzero(rows >= max(2, .08 * peak))
        groups = np.split(occupied, np.flatnonzero(np.diff(occupied) > max(2, .06 * sample.height)) + 1) if occupied.size else []
        groups = [g for g in groups if rows[g].sum() >= .13 * rows[occupied].sum()]
        out.update(ink_width=width, ink_width_share=round(width / sample.width, 3), peak_over_ink_width=round(peak / width, 3),
                   ruling=bool(peak >= .8 * width and _ruling(rows, width)), occupied_rows=int(occupied.size),
                   groups=len(groups), group_heights=[int(g[-1] - g[0] + 1) for g in groups][:6],
                   margin_top=int(occupied[0]) if occupied.size else None,
                   margin_bottom=int(sample.height - 1 - occupied[-1]) if occupied.size else None, sample_height=sample.height)
    out["band"] = list(band) if band else None
    return out


def main(argv=None) -> int:
    from PIL import Image

    for path in (argv if argv is not None else sys.argv[1:]):
        try:
            with Image.open(path) as image:
                print(json.dumps({"image": path, **text_band_reason(image)}))
        except Exception as exc:
            print(json.dumps({"image": path, "error": type(exc).__name__}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
