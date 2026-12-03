"""Optional document routing from pixels. This preflight never runs a text recognizer."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
from pathlib import Path

KINDS = ("modern-documents", "pointed", "old-print")
HEIGHT, WIDTH = 96, 384
MAX_MODEL_BYTES = 3_000_000
MAX_SAMPLE_EDGE = 1400
MAX_PAGES = 5
MIN_CROPS = 3
CONFIDENCE = 0.95


def page_indexes(pages: int) -> tuple[int, ...]:
    """Sample the ends and evenly spaced pages in between."""
    if pages <= MAX_PAGES:
        return tuple(range(pages))
    return tuple(i * (pages - 1) // (MAX_PAGES - 1) for i in range(MAX_PAGES))


def _line_bands(ink):
    import numpy as np

    density = ink.mean(axis=1)
    rows = np.flatnonzero((density >= 0.022) & (density < 0.65))
    if not len(rows):
        return []
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 3) + 1)
    return [(int(run[0]), int(run[-1]) + 1) for run in runs if 3 <= run[-1] - run[0] + 1 <= 70]


def _columns(ink):
    """Split only on a genuine central gutter. Keep an unsplit page otherwise."""
    import numpy as np

    width = ink.shape[1]
    left, right = width // 3, 2 * width // 3
    empty = np.flatnonzero(ink[:, left:right].mean(axis=0) < 0.006) + left
    if not len(empty):
        return [(0, width)]
    runs = np.split(empty, np.flatnonzero(np.diff(empty) > 1) + 1)
    gutter = max(runs, key=len)
    if len(gutter) >= max(12, width // 42):
        return [(0, int(gutter[0])), (int(gutter[-1]) + 1, width)]
    return [(0, width)]


def crops(image):
    """Find disjoint strips of three to five adjacent text lines by ink geometry."""
    import numpy as np
    from PIL import Image, ImageFilter

    gray = image.convert("L")
    gray.thumbnail((MAX_SAMPLE_EDGE, MAX_SAMPLE_EDGE), Image.Resampling.BILINEAR)
    width, height = gray.size
    if width < 100 or height < 100:
        return []
    # A local brightness comparison tolerates dull and uneven backgrounds.
    pixels = np.asarray(gray, dtype=np.int16)
    background = np.asarray(gray.filter(ImageFilter.BoxBlur(14)), dtype=np.int16)
    ink = (pixels < background - 19) & (pixels < 210)
    pad_x = max(3, width // 36)
    windows = []
    for x0, x1 in _columns(ink[:, pad_x:width - pad_x]):
        x0, x1 = x0 + pad_x, x1 + pad_x
        column = ink[:, x0:x1]
        bands = _line_bands(column)
        if len(bands) < 3:
            continue
        # Avoid combining isolated titles, footers and separated panels.
        steps = [b[0] - a[0] for a, b in zip(bands, bands[1:])]
        regular = max(12, float(np.median(steps)) * 2.1)
        groups = [[]]
        for band in bands:
            if groups[-1] and band[0] - groups[-1][-1][0] > regular:
                groups.append([])
            groups[-1].append(band)
        for group in groups:
            for offset in range(0, len(group), 4):
                lines = group[offset:offset + 4]
                if len(lines) < 3:
                    continue
                top = max(0, lines[0][0] - 4)
                bottom = min(height, lines[-1][1] + 4)
                cols = np.flatnonzero(column[top:bottom].sum(axis=0) >= 2)
                if len(cols) < 45 or int(cols[-1] - cols[0]) < 90:
                    continue
                xl = max(x0, x0 + int(cols[0]) - 5)
                xr = min(x1, x0 + int(cols[-1]) + 6)
                windows.append((top, xl, gray.crop((xl, top, xr, bottom))))
    # Cap work while covering the first, middle and last text on the page.
    windows.sort(key=lambda window: window[:2])
    if len(windows) > 9:
        windows = [windows[i * (len(windows) - 1) // 8] for i in range(9)]
    return [cut for _, _, cut in windows]


def tensor(cuts):
    import numpy as np
    from PIL import Image

    return np.stack([
        1.0 - np.asarray(cut.convert("L").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR),
                         dtype=np.float32) / 255.0
        for cut in cuts
    ])[:, None]


@lru_cache(maxsize=2)
def _session(data: bytes):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return onnxruntime.InferenceSession(data, options, providers=["CPUExecutionProvider"])


def predictor(path: Path, expected_sha256: str):
    """Return a function from crops to probabilities for a hashed local ONNX file."""
    import numpy as np
    import onnxruntime

    with path.open("rb") as stream:
        data = stream.read(MAX_MODEL_BYTES + 1)
    if len(data) >= MAX_MODEL_BYTES or hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("print classifier size or SHA-256 differs")
    # The optional file is a locally trusted artifact. A digest checks identity, not author trust.
    try:
        session = _session(data)
    except (onnxruntime.capi.onnxruntime_pybind11_state.InvalidArgument,
            onnxruntime.capi.onnxruntime_pybind11_state.InvalidGraph,
            onnxruntime.capi.onnxruntime_pybind11_state.InvalidProtobuf,
            onnxruntime.capi.onnxruntime_pybind11_state.Fail,
            onnxruntime.capi.onnxruntime_pybind11_state.RuntimeException) as exc:
        raise ValueError("invalid print classifier") from exc
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1 or list(inputs[0].shape[1:]) != [1, HEIGHT, WIDTH]:
        raise ValueError("unexpected print classifier input or output")

    def predict(cuts):
        try:
            logits = session.run(None, {inputs[0].name: tensor(cuts)})[0]
        except (onnxruntime.capi.onnxruntime_pybind11_state.InvalidArgument,
                onnxruntime.capi.onnxruntime_pybind11_state.Fail,
                onnxruntime.capi.onnxruntime_pybind11_state.RuntimeException) as exc:
            raise ValueError("print classifier inference failed") from exc
        if logits.shape != (len(cuts), len(KINDS)) or not np.isfinite(logits).all():
            raise ValueError("unexpected print classifier output")
        probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    return predict


def decide(pages, predict):
    """Require confident agreement across every sampled page and distinct strip."""
    total = Counter()
    page_counts = []
    consensus = None
    for image in pages:
        cuts = crops(image)
        page_counts.append(len(cuts))
        if len(cuts) < MIN_CROPS:
            return KINDS[0], "too_few_strips", page_counts, dict(total)
        votes = [KINDS[row.argmax()] if row.max() >= CONFIDENCE else "unsure" for row in predict(cuts)]
        total.update(votes)
        if len(set(votes)) != 1 or votes[0] == "unsure" or (consensus is not None and votes[0] != consensus):
            return KINDS[0], "uncertain_or_mixed", page_counts, dict(total)
        consensus = votes[0]
        if consensus == KINDS[0]:
            return KINDS[0], "ordinary_print", page_counts, dict(total)
    return consensus or KINDS[0], "visual_agreement" if consensus else "no_pages", page_counts, dict(total)


def route(doc, read_page, page_count):
    """Choose one recognizer before any OCR engine is initialized."""
    from heocr.contract import time_up
    from heocr.models import ModelError, resolve
    from heocr.ocr.routes import DEFAULT_DOMAIN, model_for

    settings = doc._ocr_settings
    if settings is None or "visual_print" not in settings:
        return
    path, sha256 = settings["visual_print"]
    sample = page_indexes(page_count)
    domain, reason, page_counts, votes = DEFAULT_DOMAIN, "classifier_unavailable", [], {}

    def pages():
        for index in sample:
            if time_up(doc):
                raise TimeoutError
            yield read_page(index)

    try:
        domain, reason, page_counts, votes = decide(pages(), predictor(path, sha256))
        if time_up(doc):
            raise TimeoutError
        if domain != DEFAULT_DOMAIN:
            try:
                resolve(model_for(domain))
            except ModelError:
                domain, reason = DEFAULT_DOMAIN, "specialist_unavailable"
    except TimeoutError:
        domain, reason = DEFAULT_DOMAIN, "preflight_time_limit"
    except (ImportError, OSError, ValueError):
        domain, reason = DEFAULT_DOMAIN, "classifier_unavailable"
    settings["model"] = model_for(domain)
    doc.options["ocr"]["print_route"] = {
        "domain": domain, "reason": reason, "classifier_sha256": sha256,
        "sampled_pages": list(sample[:len(page_counts)]), "strips": page_counts, "votes": votes,
    }
