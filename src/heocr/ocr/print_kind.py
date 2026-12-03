"""Optional document routing from pixels. This preflight never runs a text recognizer."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
from pathlib import Path

KINDS = ("modern-documents", "pointed", "old-print")
HEIGHT, WIDTH = 320, 576
LINE_HEIGHT = 48
LINE_MARGIN = 6
LINE_STEP = LINE_HEIGHT + 2 * LINE_MARGIN
MAX_MODEL_BYTES = 3_000_000
MAX_SAMPLE_EDGE = 1400
MAX_PAGES = 5
MIN_CROPS = 3
CONFIDENCE = 0.80
SINGLE_PAGE_CONFIDENCE = 0.95
MIN_PAGE_AGREEMENT = 2 / 3
MIN_DOCUMENT_AGREEMENT = 0.80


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


def _pack_lines(original, x0, x1, lines, scale_x, scale_y, spans=None):
    """Map layout coordinates back to source pixels and preserve line aspect ratio."""
    import numpy as np
    from PIL import Image

    samples = []
    paper_samples = []
    for (top, bottom), (left, right) in zip(lines, spans or [(x0, x1)] * len(lines)):
        left, right = round(left * scale_x), round(right * scale_x)
        top, bottom = round(top * scale_y), round(bottom * scale_y)
        size = bottom - top
        if size <= 0 or right <= left:
            return None
        scale = LINE_HEIGHT / size
        extra = max(1, round(LINE_MARGIN / scale))
        y0, y1 = max(0, top - extra), min(original.height, bottom + extra)
        # Keep the rightmost text on long Hebrew lines. Limit the crop before
        # resizing rather than squashing an entire wide line into the input.
        x0 = max(left, right - round(WIDTH / scale))
        raw = original.crop((x0, y0, right, y1))
        width = max(1, min(WIDTH, round(raw.width * scale)))
        height = max(1, min(LINE_STEP, round(raw.height * scale)))
        resized = raw.resize((width, height), Image.Resampling.LANCZOS)
        paper_samples.append(float(np.percentile(np.asarray(resized), 80)))
        samples.append((resized, max(0, LINE_MARGIN - round((top - y0) * scale))))
    paper = round(float(np.median(paper_samples)))
    canvas = Image.new("L", (WIDTH, HEIGHT), paper)
    origin = (HEIGHT - len(samples) * LINE_STEP) // 2
    for i, (image, offset) in enumerate(samples):
        canvas.paste(image, (WIDTH - image.width, origin + i * LINE_STEP + offset))
    canvas.info['line_slots'] = tuple(origin + i * LINE_STEP for i in range(len(samples)))
    return canvas


def crops(image, *, body_only=False):
    """Find disjoint strips of three to five adjacent text lines by ink geometry."""
    import numpy as np
    from PIL import Image, ImageFilter

    original = image.convert("L")
    gray = original.copy()
    gray.thumbnail((MAX_SAMPLE_EDGE, MAX_SAMPLE_EDGE), Image.Resampling.BILINEAR)
    width, height = gray.size
    scale_x, scale_y = original.width / width, original.height / height
    if width < 100 or height < 100:
        return []
    # A local brightness comparison tolerates dull and uneven backgrounds.
    pixels = np.asarray(gray, dtype=np.int16)
    background = np.asarray(gray.filter(ImageFilter.BoxBlur(14)), dtype=np.int16)
    ink = (pixels < background - 19) & (pixels < 210)
    if body_only:
        ink = _without_rules(ink)
    pad_x = max(3, width // 36)
    columns = [(x0 + pad_x, x1 + pad_x) for x0, x1 in _columns(ink[:, pad_x:width - pad_x])]
    windows = _strip_windows(original, ink, columns, scale_x, scale_y, body_only)
    if len(windows) < MIN_CROPS and width >= 300:
        # In a commentary layout, different columns have different baselines
        # and no uninterrupted gutter. Sampling narrow, disjoint bands recovers
        # lines that merge in a full-width projection.
        usable = width - 2 * pad_x
        columns = [(pad_x + i * usable // 3, pad_x + (i + 1) * usable // 3) for i in range(3)]
        alternate = _strip_windows(original, ink, columns, scale_x, scale_y, body_only)
        if len(alternate) > len(windows):
            windows = alternate
    # Cap work while covering the first, middle and last text on the page.
    windows.sort(key=lambda window: window[:2])
    if len(windows) > 9:
        windows = [windows[i * (len(windows) - 1) // 8] for i in range(9)]
    return [cut for _, _, cut in windows]


def upright_body_crops(image, strips):
    """Repack a page if the bundled line orientation model can turn it upright."""
    from PIL import Image

    from heocr.ocr import wayup

    if len(strips) < 3:
        return strips
    sample = [strips[i * (len(strips) - 1) // 3] for i in range(4)] if len(strips) >= 4 else strips
    lines = [strip.crop((0, top, WIDTH, top + LINE_STEP)) for strip in sample
             for top in strip.info['line_slots'][1:3]]
    if wayup.vote(lines) == -1:
        return crops(image.transpose(Image.Transpose.ROTATE_180), body_only=True)
    return strips


def _without_rules(ink):
    import numpy as np

    def ruled_rows(pixels):
        length = max(28, pixels.shape[1] // 9)
        sums = np.pad(np.cumsum(pixels, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
        return ((sums[:, length:] - sums[:, :-length]) >= 0.84 * length).any(axis=1)

    return ink & ~ruled_rows(ink)[:, None] & ~ruled_rows(ink.T)[None, :]


def _body_span(column, band):
    import numpy as np

    top, bottom = band
    height = bottom - top
    occupied = np.flatnonzero(column[top:bottom].sum(axis=0) >= max(2, height // 7))
    if not len(occupied):
        return None
    # A page number, rule or ornament can sit on the same rows as the text.
    blocks = np.split(occupied, np.flatnonzero(np.diff(occupied) > max(12, height * 3)) + 1)
    body = max(blocks, key=len)
    span = int(body[-1] - body[0] + 1)
    if len(body) < max(20, height * 2) or span < max(40, height * 4):
        return None
    return max(0, int(body[0]) - 5), min(column.shape[1], int(body[-1]) + 6)


def _line_groups(group, body_only):
    offset = 0
    while len(group) - offset >= 3:
        count = 3 if body_only and len(group) - offset in (6, 9) else 4
        yield group[offset:offset + count]
        offset += count


def _strip_windows(original, ink, columns, scale_x, scale_y, body_only):
    import numpy as np

    height = ink.shape[0]
    windows = []
    for x0, x1 in columns:
        column = ink[:, x0:x1]
        bands = _line_bands(column)
        spans = {band: span for band in bands if (span := _body_span(column, band))} if body_only else {}
        if body_only:
            bands = list(spans)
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
            for lines in _line_groups(group, body_only):
                top = max(0, lines[0][0] - 4)
                bottom = min(height, lines[-1][1] + 4)
                cols = np.flatnonzero(column[top:bottom].sum(axis=0) >= 2)
                if len(cols) < 45 or int(cols[-1] - cols[0]) < 90:
                    continue
                xl = max(x0, x0 + int(cols[0]) - 5)
                xr = min(x1, x0 + int(cols[-1]) + 6)
                bounds = [(x0 + spans[line][0], x0 + spans[line][1]) for line in lines] if body_only else None
                packed = _pack_lines(original, xl, xr, lines, scale_x, scale_y, bounds)
                if packed is not None:
                    windows.append((top, xl, packed))
    return windows


def tensor(cuts):
    import numpy as np

    if any(cut.size != (WIDTH, HEIGHT) for cut in cuts):
        raise ValueError("visual strips need the resolution-preserving line pack")
    return np.stack([ink_plane(np.asarray(cut, dtype=np.uint8)) for cut in cuts])[:, None]


def ink_plane(pixels):
    """Measure darkness relative to the paper, even on yellow and grey scans."""
    import numpy as np

    paper = max(32.0, float(np.percentile(pixels[::8, ::8], 85)))
    return np.clip(1.0 - pixels.astype(np.float32) / paper, 0.0, 1.0)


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
    """Require agreement across the document, with a stricter single-page rule."""
    total = Counter()
    page_counts = []
    support = Counter()
    first_page = Counter()
    for image in pages:
        cuts = crops(image)
        page_counts.append(len(cuts))
        if len(cuts) < MIN_CROPS:
            return KINDS[0], "too_few_strips", page_counts, dict(total)
        evidence = [(KINDS[row.argmax()], row.max()) for row in predict(cuts)]
        if len(page_counts) == 1:
            first_page.update(kind if confidence >= SINGLE_PAGE_CONFIDENCE else "unsure"
                              for kind, confidence in evidence)
        votes = Counter(kind if confidence >= CONFIDENCE else "unsure" for kind, confidence in evidence)
        total.update(votes)
        support.update(kind for kind in KINDS
                       if votes[kind] >= MIN_CROPS and votes[kind] / len(cuts) >= MIN_PAGE_AGREEMENT)
    if not page_counts:
        return KINDS[0], "no_pages", page_counts, {}
    if len(page_counts) == 1:
        total = first_page
        accepted = [kind for kind in KINDS if total[kind] == page_counts[0]]
    else:
        strips = sum(page_counts)
        accepted = [kind for kind in KINDS if total[kind] / strips >= MIN_DOCUMENT_AGREEMENT
                    and support[kind] / len(page_counts) >= MIN_DOCUMENT_AGREEMENT]
    if not accepted:
        return KINDS[0], "uncertain_or_mixed", page_counts, dict(total)
    domain = accepted[0]
    reason = "visual_agreement" if domain != KINDS[0] else "ordinary_print"
    return domain, reason, page_counts, dict(total)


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
