"""Immich v3 OCR response from HeOCR's two bundled CPU models."""

import io
import math

import numpy as np
from PIL import Image, ImageDraw
from starlette.exceptions import HTTPException

from heocr import models
from heocr.ocr import pieces
from heocr.ocr.crnn import CrnnReader


def detection_score(probabilities, polygon):
    """Mean detector probability on text pixels inside this oriented box."""
    xs, ys = zip(*polygon)
    left, top = max(0, math.floor(min(xs))), max(0, math.floor(min(ys)))
    region = probabilities[top:math.ceil(max(ys)) + 1, left:math.ceil(max(xs)) + 1]
    if not region.size:
        return None
    mask = Image.new("L", region.shape[::-1])
    ImageDraw.Draw(mask).polygon([(x - left, y - top) for x, y in polygon], fill=1)
    foreground = region[(np.asarray(mask) != 0) & (region > pieces.PROBABILITY)]
    return float(foreground.mean()) if foreground.size else None


def options(entry):
    try:
        detector = entry["detection"].get("options", {})
        recognizer = entry["recognition"].get("options", {})
        size = detector.get("maxResolution", pieces.LONG_SIDE)
        scores = detector.get("minScore", 0), recognizer.get("minScore", 0)
        if type(size) is int and size > 0 and all(type(s) in (int, float) and 0 <= s <= 1 for s in scores):
            return min(size, 4096), *scores
    except (KeyError, AttributeError, TypeError):
        pass
    raise HTTPException(422, "Invalid OCR options")


class Reader:
    def __init__(self):
        # locate() and each ONNX loader verify the 0.4.17 release digests.
        detector, reader = models.PHOTO_DETECTOR, models.LINE_READER
        self.detector = pieces.Detector(models.locate(detector), detector.sha256, threads=1)
        self.reader = CrnnReader(models.locate(reader), reader.sha256)

    def __call__(self, data, entry):
        size, min_box, min_text = options(entry)
        try:
            with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as image:
                width, height = image.size
                if width * height > 32_000_000:
                    raise HTTPException(413, "Preview exceeds pixel limit")
                image.thumbnail((size, size))
                preview = image.convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(422, "Invalid preview") from None

        found, scale = self.detector.probabilities(preview)
        candidates = []
        for piece in pieces.pieces_in(found, scale):
            corners = piece.corners()
            score = detection_score(found, [(x / scale[0], y / scale[1]) for x, y in corners])
            if score is None or score < min_box:
                continue
            box = [min(1.0, max(0.0, c / edge)) for point in corners for c, edge in zip(point, preview.size)]
            candidates.append((piece, box, score))

        result = {"box": [], "boxScore": [], "text": [], "textScore": []}
        gray = preview.convert("L")
        for start in range(0, len(candidates), 16):
            batch = candidates[start:start + 16]
            crops = [pieces.cut(gray, piece)[0] for piece, _, _ in batch]
            for (_, box, score), line in zip(batch, self.reader.read_many(crops), strict=True):
                if line is None or not line.text.strip() or line.confidence is None:
                    continue
                if not min_text <= line.confidence <= 1:
                    continue
                result["box"].extend(box)
                result["boxScore"].append(score)
                result["text"].append(line.text.strip())
                result["textScore"].append(float(line.confidence))
        return {"imageWidth": width, "imageHeight": height, "ocr": result}
