"""Whether a page's lines stand or are on their heads, by a small classifier trained by HeOCR on lines of Hebrew, Latin and figures
(``models_data/orient-v1.onnx``, 255 KB). It looks at a few lines cut out straight and answers only when they agree."""
from __future__ import annotations

import hashlib
from functools import lru_cache

SHA256 = "30fa4ea26ec2f50aee435c9ac90fb4d0ee349488d5e0e52d2be726ea16f96792"
HEIGHT, MAX_WIDTH = 32, 512  # pixels: every line is shown to the model this high, and at most this wide
LINES = 3  # fewer lines cannot tell
SURE = 8.0  # the lines' scores, each kept within CLIP, must add up to this ...
CLIP = 6.0
AGREE, SCORE = 0.8, 1.0  # ... and this share of the lines must each say the same, by this much


@lru_cache(maxsize=1)
def _session():
    from heocr._onnx import runtime
    from heocr.models import bundled_dir

    onnxruntime = runtime()

    data = (bundled_dir() / "orient-v1.onnx").read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise OSError("orient-v1.onnx is not the released file")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.log_severity_level = 3
    return onnxruntime.InferenceSession(data, options, providers=["CPUExecutionProvider"])


def scores(cuts) -> list[float]:
    """For each line image, how much more it looks turned by 180 degrees than standing (log odds)."""
    import numpy as np
    from PIL import Image

    session = _session()
    name = session.get_inputs()[0].name
    out = []
    for image in cuts:
        width = max(8, min(MAX_WIDTH, round(image.width * HEIGHT / image.height)))
        gray = np.asarray(image.convert("L").resize((width, HEIGHT), Image.Resampling.BILINEAR), np.float32)
        standing, turned = session.run(None, {name: (1 - gray / 255)[None, None]})[0][0]
        out.append(float(turned - standing))
    return out


def vote(cuts, *, components: dict[str, str] | None = None) -> int:
    """1: the lines stand. -1: they are on their heads. 0: they do not say, or the model cannot run."""
    if len(cuts) < LINES:
        return 0
    try:
        found = scores(cuts)
    except (ImportError, OSError):
        return 0
    if components is not None:
        components["orientation:orient-v1.onnx"] = f"sha256:{SHA256}"
    total = sum(max(-CLIP, min(CLIP, score)) for score in found)
    for answer, sign in ((-1, 1), (1, -1)):
        if sign * total > SURE and sum(sign * score > SCORE for score in found) >= AGREE * len(found):
            return answer
    return 0
