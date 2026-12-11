"""Resolve a printed Hebrew pointing convention from provenance or first-pass OCR."""

CONVENTIONS = ("modern", "biblical", "liturgical")


def infer_convention(text: str) -> str:
    """Classify the mark evidence in a first-pass reading of a crop.

    Cantillation is stronger evidence than meteg alone. A Bible without
    recognized cantillation needs source metadata to distinguish it from
    other pointed print.
    """
    if any("\u0591" <= char <= "\u05af" for char in text):
        return "biblical"
    return "liturgical" if "\u05bd" in text else "modern"


CANTILLATION_FEATURES = 32


def cantillation_features(crop):
    """Shape frequencies of detached accent-sized marks near the Hebrew letter body."""
    import numpy as np
    from PIL import Image

    from heocr.ocr.pointed_hint import _components

    width = max(1, min(2048, round(crop.width * 48 / crop.height)))
    pixels = np.asarray(crop.convert("L").resize((width, 48), Image.Resampling.BILINEAR))
    paper = max(32.0, float(np.percentile(pixels[::8, ::8], 85)))
    ink = np.maximum(0.0, 1.0 - pixels.astype(np.float32) / paper)
    level = max(.13, min(.30, float(np.quantile(ink, .96)) * .46))
    boxes = list(_components(ink >= level))
    body = [b for b in boxes if b[1] - b[0] >= 15 and 4 <= b[3] - b[2] <= 105 and b[4] >= 45]
    if len(body) < 5:
        return None
    letters = np.asarray(body)
    cap, baseline = np.median(letters[:, :2], axis=0)
    height = baseline - cap
    if height < 13:
        return None
    result = np.zeros((2, 4, 4))
    for top, bottom, left, right, area in boxes:
        dx, dy = (right - left) / height, (bottom - top) / height
        if not (.075 <= dx <= .53 and .075 <= dy <= .53 and area >= 4):
            continue
        x, y = (right + left) / 2, (top + bottom) / 2
        if cap - .48 * height <= y <= cap + .02 * height:
            zone = 0
        elif baseline - .02 * height <= y <= baseline + .63 * height:
            zone = 1
        else:
            continue
        if not ((letters[:, 2] - 2 <= x) & (x <= letters[:, 3] + 2)).any():
            continue
        result[zone, min(3, int(dx * 9)), min(3, int(dy * 9))] += 1
    return result.ravel() / len(body)


class CantillationRouter:
    """Versioned model metadata for the optional visual cantillation cue."""

    def __init__(self, metadata: str):
        import json

        config = json.loads(metadata)
        if not isinstance(config, dict) or config.keys() != {"weights", "bias", "threshold"}:
            raise ValueError("invalid CRNN cantillation router metadata")
        weights = config["weights"]
        if (not isinstance(weights, list) or len(weights) != CANTILLATION_FEATURES
                or any(type(value) not in (int, float) or not -1e6 <= value <= 1e6
                       for value in [*weights, config["bias"], config["threshold"]])):
            raise ValueError("invalid CRNN cantillation router coefficients")
        self.weights = tuple(weights)
        self.bias = config["bias"]
        self.threshold = config["threshold"]

    def classify(self, crop, text: str) -> str:
        tag = infer_convention(text)
        if tag == "biblical":
            return tag
        features = cantillation_features(crop)
        if features is not None and float(features @ self.weights) + self.bias > self.threshold:
            return "biblical"
        return tag
