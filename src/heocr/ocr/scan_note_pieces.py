"""Use the photo pieces when they separate a verified right margin from scan prose."""
from collections import Counter
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from statistics import median

from heocr.models import cache_dir
from heocr.ocr import hardphoto, pieces
from heocr.ocr.layout import _HEBREW
from heocr.ocr.tesseract import OcrResult, OcrUnavailable, Tesseract


def _possible_margin(lines, width, height):
    body = [l for l in lines if .065 * height < l.bbox[1] < .88 * height
            and l.bbox[2] - l.bbox[0] >= .41 * width and len(_HEBREW.findall(l.text)) >= 20]
    if len(body) < 7:
        return False
    line_height = median(l.bbox[3] - l.bbox[1] for l in body)
    if line_height <= 0 or max(l.bbox[1] for l in body) - min(l.bbox[1] for l in body) < .30 * height:
        return False
    right = median(l.bbox[2] for l in body)
    if right < .63 * width or right > .86 * width:
        return False
    if sum(abs(l.bbox[2] - right) <= line_height for l in body) < .65 * len(body):
        return False
    rail = right + .5 * line_height
    anchors = []
    for line in lines:
        if not .065 * height < line.bbox[1] < .88 * height:
            continue
        words = [word for word in line.words if word.bbox[0] > rail]
        if words and sum(len(_HEBREW.findall(word.text)) for word in words) >= 3:
            anchors.append(line.bbox[1])
    return len(anchors) >= 2 and max(anchors) - min(anchors) >= .055 * height


MODEL_SHA256 = "8656e1ebec48c9ce584ad67b09d35d338428da8124c1f2c61122992d8efdc518"


@lru_cache(maxsize=1)
def _forest(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise OSError("The scan note model does not match its pin")
    return json.loads(data)


def _letters(lines):
    return Counter(ch for line in lines for ch in line.text if ch.isalnum())


def read(doc, engine, image, result, *, running):
    """Re-read when a note and prose are distinct in both readings and learned swaps agree."""
    width, height = image.size
    if not isinstance(engine, Tesseract) or engine.psm != 3 or not _possible_margin(result.lines, width, height):
        return None
    try:
        forest = _forest(cache_dir() / "scan_note_order.json")
        from heocr.ocr.scan_note_order import gated_order, item, margin_candidates

        detector = pieces.detector_for(doc, report=False)
        if detector is None or not running():
            return None
        found = detector.find(image)
        if not pieces.upright(found):
            return None
        crop_engine = replace(engine, hebrew_page=True, _ahead={})
        read = hardphoto.read(crop_engine, image, found, 300, more=running)
        if not read or not running():
            return None
        lines = [line for line, _ in read]
        if (OcrResult(lines).mean_confidence or 0) < max(72, (result.mean_confidence or 0) - 5):
            return None
        a, b = _letters(result.lines), _letters(lines)
        if max((a - b).total(), (b - a).total()) > .065 * a.total():
            return None
        ordered = [line for block in pieces.in_order([l.bbox + [l] for l in lines])
                   for group in block for line in group]
        indices = [i for i, line in enumerate(ordered) if line.bbox[1] < .914 * height]
        rows = [item(ordered[i].bbox, ordered[i].text, width, height,
                     .85 * (ordered[i].bbox[3] - ordered[i].bbox[1])) for i in indices]
        movable = margin_candidates(rows)
        if not any(movable):
            return None
        order = gated_order(rows, forest, movable)
    except (OcrUnavailable, OSError, ImportError):
        return None
    if order == list(range(len(indices))):
        return None
    new = ordered[:]
    for old, rank in zip(indices, order, strict=True):
        new[old] = ordered[indices[rank]]
    return [replace(line, paragraph=("scan_margin", str(i))) for i, line in enumerate(new)]
