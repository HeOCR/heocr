"""Sample small raster pages and compare two OCR readings when they show vowels."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
import re

from heocr.ocr import pointed

POLICY = {'edge': 920,
 'marks': 0.33,
 'each_density': 0.3,
 'minimum_lexical_gain': -0.02,
 'advantage': 0.0,
 'coverage': 0.92,
 'weights': {'confidence': 0.35, 'lexical': 0.5, 'density': 0.15}}
EDGE = POLICY['edge']
SAMPLE_LINES = 9
MIN_LINES = 7
PROBE_LINES = 8


@dataclass(frozen=True)
class Sample:
    checked: int
    marked: int
    strip: tuple[float, float, float, float] | None
    strip_marks: int


def page_indexes(count: int) -> tuple[int, ...]:
    if count < 3:
        return tuple(range(count))
    return (0, count // 2, count - 1)


def preview_pdf(page, edge):
    """Decode a simple scanned page at preview size when its JPEG covers it exactly."""
    from io import BytesIO
    from itertools import islice
    from PIL import Image
    from pypdfium2 import PdfImage

    if page.get_rotation() == 0:
        objects = tuple(islice(page.get_objects(max_depth=2), 2))
        if len(objects) == 1 and isinstance(image := objects[0], PdfImage):
            matrix = image.get_matrix()
            if (matrix.a > 0 and matrix.d > 0 and matrix.b == matrix.c == 0
                    and all(abs(a - b) < .1 for a, b in zip(page.get_bbox(), image.get_bounds()))
                    and image.get_filters() == ['DCTDecode']):
                try:
                    with Image.open(BytesIO(image.get_data())) as jpeg:
                        scale = min(1.0, edge / max(jpeg.size))
                        jpeg.draft('L', tuple(max(1, round(n * scale)) for n in jpeg.size))
                        return jpeg.copy()
                except (OSError, ValueError, Image.DecompressionBombError):
                    pass
    width, height = page.get_size()
    if min(width, height) <= 0:
        return None  # the PDF reader recovers the page's visible box
    scale = min(2.0, edge / max(width, height))
    return page.render(scale=scale, grayscale=True).to_pil()


def _line_windows(ink):
    """Use the strongest single column if the center of a double page is blank."""
    import numpy as np

    width = ink.shape[1]
    pad = width // 24
    columns = pointed._columns(ink[:, pad:width-pad])
    groups = []
    for left, right in columns:
        left, right = left + pad, right + pad
        bands = []
        for top, bottom in pointed._line_bands(ink[:, left:right]):
            columns_with_ink = np.flatnonzero(ink[top:bottom, left:right].sum(axis=0) >= 2)
            if len(columns_with_ink) < 32 or columns_with_ink[-1] - columns_with_ink[0] < 74:
                continue
            if bottom - top < 5:
                continue
            bands.append((top, bottom, left + int(columns_with_ink[0]), left + int(columns_with_ink[-1]) + 1))
        groups.append(bands)
    return max(groups, key=len, default=[])


def _probe_window(bands, hits, width, height):
    best = None
    for start in range(len(bands) - PROBE_LINES + 1):
        lines = bands[start:start + PROBE_LINES]
        top, bottom = lines[0][0], lines[-1][1]
        center = (top + bottom) / (2 * height)
        if not .23 <= center <= .77:
            continue
        marks = sum(hits.get(i, False) for i in range(start, start + PROBE_LINES))
        key = (marks, -abs(center - .5))
        if best is None or key > best[0]:
            left, right = min(b[2] for b in lines), max(b[3] for b in lines)
            padding = 4
            bbox = (max(0, left-padding)/width, max(0, top-padding)/height,
                    min(width, right+padding)/width, min(height, bottom+padding)/height)
            best = key, bbox
    return (best[1], best[0][0]) if best else (None, 0)


def sample(image, *, edge=EDGE) -> Sample:
    import numpy as np
    from PIL import Image, ImageFilter

    gray = image.convert('L') if image.mode != 'L' else image.copy()
    gray.thumbnail((edge, edge), Image.Resampling.BILINEAR)
    width, height = gray.size
    if min(width, height) < 100:
        return Sample(0, 0, None, 0)
    pixels = np.asarray(gray, dtype=np.int16)
    background = np.asarray(gray.filter(ImageFilter.BoxBlur(8)), dtype=np.int16)
    bands = _line_windows((pixels < background - 18) & (pixels < 215))
    if len(bands) < 3:
        return Sample(0, 0, None, 0)
    n = min(SAMPLE_LINES, len(bands))
    hits = {}
    for index in range(n):
        pos = index * (len(bands)-1) // (n-1)
        top, bottom, left, right = bands[pos]
        height_of_body = bottom - top
        scale = pointed.LINE_HEIGHT / height_of_body
        margin = max(1, round(pointed.LINE_MARGIN / scale))
        left = max(0, left-3, right-round(pointed.WIDTH / scale))
        y0, y1 = max(0, top-margin), min(height, bottom+margin)
        raw = gray.crop((left, y0, right, y1))
        size = (min(pointed.WIDTH, max(1, round(raw.width*scale))),
                min(pointed.LINE_STEP, max(1, round(raw.height*scale))))
        line = raw.resize(size, Image.Resampling.BILINEAR)
        hits[pos] = pointed._marked_line(np.asarray(line, dtype=np.uint8))
    window, local_hits = _probe_window(bands, hits, width, height)
    return Sample(n, sum(hits.values()), window, local_hits)


def crop(image, box):
    from PIL import Image

    left, top, right, bottom = box
    w, h = image.size
    strip = image.crop((round(left*w), round(top*h), round(right*w), round(bottom*h)))
    strip.thumbnail((2200, 1000), Image.Resampling.LANCZOS)
    return strip


_HEBREW = re.compile(r'[א-ת]{2,}')


@lru_cache(maxsize=1)
def dictionary() -> frozenset[str]:
    path = Path(__file__).with_name('pointed_hebrew.txt.gz')
    import gzip

    with gzip.open(path, 'rt', encoding='utf-8') as source:
        return frozenset(line.strip() for line in source if line.strip())


def read_strip(doc, engine, reader, image):
    """Read the strip with the page reader's line crops, repairs and fallback."""
    from heocr.ocr.crnn import read_page_lines
    from heocr.pdf.reader import _ocr_blocks

    doc.blocks.clear()
    doc._crnn = reader
    result = engine.recognize(image, psm=6)
    _ocr_blocks(doc, 0, engine, result, 1.0)
    lines = [line for block in doc.blocks for line in (block.lines or ())]
    original = [line.text for line in lines]
    read_page_lines(doc, doc.blocks, image, 1.0)
    return [(line.text, [word["confidence"] for word in line.words] if line.words else
             [confidence for _, confidence in line._words] if line.text == before else [])
            for line, before in zip(lines, original, strict=True)]


def features(lines, vocabulary):
    from heocr.ocr.routes import _plain, point_density

    confidence = [c for _, scores in lines for c in scores if c >= 0]
    text = ' '.join(text for text, _ in lines)
    words = _HEBREW.findall(_plain(text))
    letters, density = point_density(text)
    return {'confidence': sum(confidence) / len(confidence) / 100 if confidence else 0.,
            'words': len(words), 'letters': letters, 'density': density,
            'lines': sum(bool(_HEBREW.search(_plain(text))) for text, _ in lines),
            'lexical': sum(w in vocabulary for w in words) / len(words) if words else 0.}


def choose(evidence, policy):
    """Require enough visual evidence and a better bounded specialist reading."""
    edge = policy['edge']
    factors = evidence['marks']
    marks = factors.get(edge, factors.get(str(edge)))
    if not marks or marks['checked'] < MIN_LINES or marks['marked'] / marks['checked'] < policy['marks']:
        return False
    probes = evidence['witness']
    comparison = probes.get(edge, probes.get(str(edge)))
    if comparison is None:
        return False
    ordinary, pointed_print = comparison['pair']
    if min(ordinary['words'], pointed_print['words']) < 12:
        return False
    if pointed_print['letters'] < policy['coverage'] * ordinary['letters']:
        return False
    for first, second in comparison['strips']:
        if (second['density'] < policy['each_density'] or second['lines'] < first['lines']
                or second['letters'] < policy['coverage'] * first['letters']):
            return False
    if pointed_print['lexical'] - ordinary['lexical'] < policy['minimum_lexical_gain']:
        return False
    advantage = sum(weight * (pointed_print[key] - ordinary[key])
                    for key, weight in policy['weights'].items())
    return advantage > policy['advantage']
