"""Whether a scanned page is set as a book, old or literary, or as a modern document, from the shapes of its letters.

A small classifier trained by HeOCR (``models_data/heocr_print_kind.npz``) looks at short pieces of text lines. It runs in numpy, so
it needs no runtime. It answers only when the pieces of the sampled pages agree; anything else stays a modern document."""
from __future__ import annotations

import hashlib
from functools import lru_cache

SHA256 = "dc456220f3e1885f494275340a4cff51031294dfc90cb92268007feb661253f7"
EDGE = 1840  # pixels: the small type of a dense old page is still legible at this size
STRIPS = 7  # the page is cut into this many upright strips, so narrow columns and side notes do not run together
PIECES = 16  # looked at per page
MIN_PIECES = 8  # fewer pieces on a page cannot tell
HEIGHT, MAX_WIDTH = 32, 320  # pixels: every piece is shown to the classifier this high, and at most this wide
CLIP = 4.0  # one piece's score counts for no more than this
# A book page: its mean score, and the share of its pieces that say so. The score is the smallest that switched none of 540 held-out
# modern TRAIN pages with 0.5 to spare (2026-12-24).
BOOK_SCORE, BOOK_SHARE = 1.5, 0.75


def pieces(image, most: int = PIECES) -> list:
    """Short pieces of the page's text lines as gray arrays, spread evenly over the page; none where it has too few."""
    import numpy as np
    from PIL import Image, ImageFilter

    gray = image.convert("L") if image.mode != "L" else image.copy()
    gray.thumbnail((EDGE, EDGE), Image.Resampling.BILINEAR)
    width, height = gray.size
    if min(width, height) < 200:
        return []
    pixels = np.asarray(gray, np.int16)
    ink = pixels < np.asarray(gray.filter(ImageFilter.BoxBlur(14)), np.int16) - 18
    margin = width // 24
    strip = (width - 2 * margin) // STRIPS
    found = []
    for index in range(STRIPS):
        left = margin + index * strip
        density = ink[:, left:left + strip].mean(axis=1)
        dense = np.quantile(density, .95)
        if dense < .06:
            continue
        rows = np.flatnonzero(density >= max(.03, .38 * dense))
        for run in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
            top, bottom = int(run[0]), int(run[-1]) + 1
            if (8 <= bottom - top <= 70 and top >= 4 and bottom <= height - 4
                    and ink[top:bottom, left:left + strip].any(axis=0).sum() >= .45 * strip):
                found.append((top, bottom, left, left + strip))
    if len(found) < 5:
        return []
    middle = np.median([bottom - top for top, bottom, _, _ in found])
    found = [band for band in found if .65 * middle <= band[1] - band[0] <= 1.6 * middle]
    count = min(most, len(found))
    out = []
    for index in range(count):
        top, bottom, left, right = found[index * (len(found) - 1) // max(1, count - 1)]
        around = (bottom - top) * .3
        cut = gray.crop((left, round(top - around), right, round(bottom + around)))
        size = (min(3 * MAX_WIDTH // 2, max(16, round(cut.width * HEIGHT * 1.5 / cut.height))), HEIGHT * 3 // 2)
        out.append(np.asarray(cut.resize(size, Image.Resampling.BILINEAR), np.uint8))
    return out


@lru_cache(maxsize=1)
def load() -> dict:
    """The classifier's weights; OSError where its file is missing or is not the released one."""
    from io import BytesIO

    import numpy as np

    from heocr.models import bundled_dir

    data = (bundled_dir() / "heocr_print_kind.npz").read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise OSError("heocr_print_kind.npz is not the released file")
    with np.load(BytesIO(data), allow_pickle=False) as stored:
        return {name: stored[name].astype(np.float32) for name in stored.files}


def _shown(piece):
    """The piece as the classifier sees it: ink 1 on paper 0, whatever the paper and the ink."""
    import numpy as np
    from PIL import Image

    image = Image.fromarray(piece)
    edge = round(image.height * .1)
    image = image.crop((0, edge, image.width, round(image.height * .9)))
    size = (max(8, int(image.width * HEIGHT / image.height)), HEIGHT)
    pixels = np.asarray(image.resize(size, Image.Resampling.BILINEAR), np.float32)
    dark, paper = np.percentile(pixels, 2), np.percentile(pixels, 90)
    shown = np.clip((paper - pixels) / max(20.0, paper - dark), 0, 1)
    start = max(0, shown.shape[1] - MAX_WIDTH) // 2
    return shown[:, start:start + MAX_WIDTH]


def _forward(shown, weights):
    """Four 3x3 convolutions, each followed by a 2x2 maximum, then the mean and the maximum over the piece and one linear layer."""
    import numpy as np

    maps = shown[None].astype(np.float32)
    for layer in range(4):
        channels, height, width = maps.shape
        around = np.pad(maps, ((0, 0), (1, 1), (1, 1)))
        shifted = np.stack([around[:, y:y + height, x:x + width] for y in range(3) for x in range(3)], axis=1)
        kernel = weights[f"w{layer}"]
        maps = kernel.reshape(len(kernel), -1) @ shifted.reshape(9 * channels, -1)
        maps = np.maximum(maps + weights[f"b{layer}"][:, None], 0).reshape(-1, height, width)
        maps = maps[:, :height // 2 * 2, :width // 2 * 2].reshape(len(kernel), height // 2, 2, width // 2, 2).max(axis=(2, 4))
    features = np.concatenate([maps.mean(axis=(1, 2)), maps.max(axis=(1, 2))])
    scores = weights["w4"] @ features + weights["b4"]
    return scores - np.logaddexp.reduce(scores)


def scores(image) -> list[tuple[float, float]]:
    """For each piece of the page: how much more it looks like book print than like a modern document, and how much more
    like old print than like literature (log odds)."""
    import numpy as np

    found = pieces(image)
    if len(found) < MIN_PIECES:
        return []
    weights = load()
    out, against = [], 0
    for piece in found:
        modern, literature, old = _forward(_shown(piece), weights)
        out.append((float(np.logaddexp(literature, old) - modern), float(old - literature)))
        against += out[-1][0] <= 0
        if len(found) - against < BOOK_SHARE * len(found):  # no book any more, whatever the other pieces say: they count as modern
            return out + [(-CLIP, 0.0)] * (len(found) - len(out))
    return out


def page_kind(found) -> str | None:
    """``book`` or ``modern`` for one page's scores; None where the page has too few pieces."""
    if len(found) < MIN_PIECES:
        return None
    mean = sum(max(-CLIP, min(CLIP, book)) for book, _ in found) / len(found)
    return "book" if mean >= BOOK_SCORE and sum(book > 0 for book, _ in found) >= BOOK_SHARE * len(found) else "modern"


def choose(pages) -> str | None:
    """The document's kind, ``old-print`` or ``modern-literature``, from its sampled pages' scores; None: a modern document."""
    kinds = [page_kind(found) for found in pages]
    books = kinds.count("book")
    if not books or 2 * kinds.count("modern") > books:  # a book may open with a modern title or licence page
        return None
    old = [value for found, kind in zip(pages, kinds) if kind == "book" for _, value in found]
    return "old-print" if sum(max(-CLIP, min(CLIP, value)) for value in old) > 0 else "modern-literature"
