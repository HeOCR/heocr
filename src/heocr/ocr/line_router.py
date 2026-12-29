"""The line router: a tiny classifier (186 KB, heocr-hw-models router v1) that tells a handwritten single line from print
or from several lines. It decides which crops the handwriting reader is weighed on; the reader still competes on its
own confidence. The file is optional: without it, or with a file of another sha256, the router says nothing."""

from __future__ import annotations

import hashlib
import threading

ROUTER_FILE = "heocr_line_router.onnx"
ROUTER_SHA256 = "42b37399a75233a8d4bfe89f1dbad5fd1a864047c7cdbd21e99d10bab4545095"
HANDWRITING_AT_LEAST = 0.9
MULTI_LINE_BELOW = 0.5
PRINT_BELOW = 0.05  # under this handwriting score the crop is plainly print (TRAIN lines, 12-24)
_HEIGHT, _WIDTH = 64, 384

_lock = threading.Lock()
_session: dict = {}


def _load(path=None):
    key = str(path)
    with _lock:
        if key not in _session:
            session = None
            try:
                from heocr._onnx import runtime
                from heocr.models import bundled_dir

                ort = runtime()

                file = path or (bundled_dir() / ROUTER_FILE)
                data = file.read_bytes()
                if hashlib.sha256(data).hexdigest() == ROUTER_SHA256:
                    options = ort.SessionOptions()
                    options.log_severity_level = 3  # errors only: its warnings are about the model file, not the document
                    options.intra_op_num_threads = 1
                    session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
            except Exception:  # no file, no onnxruntime: no opinion
                session = None
            _session[key] = session
        return _session[key]


def _prepare(image):
    import numpy as np
    from PIL import Image

    grey = image.convert("L")
    width = max(1, round(grey.width * _HEIGHT / max(1, grey.height)))
    array = np.asarray(grey.resize((width, _HEIGHT), Image.BILINEAR), dtype=np.float32) / 255.0
    if width > _WIDTH:
        start = (width - _WIDTH) // 2
        array = array[:, start:start + _WIDTH]
    elif width < _WIDTH:
        padded = np.full((_HEIGHT, _WIDTH), float(np.median(array)), np.float32)
        padded[:, _WIDTH - width:] = array
        array = padded
    return array[None, None]


def scores(image, path=None):
    """(handwriting, multi_line) probabilities of a crop, or None when the router is not available."""
    session = _load(path)
    if session is None:
        return None
    import numpy as np

    logits = session.run(None, {"image": _prepare(image)})[0][0]
    hand, multi = (1.0 / (1.0 + np.exp(-float(value))) for value in logits)
    return hand, multi


def handwritten_line(image, path=None) -> bool:
    """True when the router calls the crop one line of handwriting."""
    found = scores(image, path)
    return found is not None and found[0] >= HANDWRITING_AT_LEAST and found[1] < MULTI_LINE_BELOW


def plainly_print(image, path=None) -> bool:
    """True when the router finds next to no sign of handwriting in the crop. False also when it is not available."""
    found = scores(image, path)
    return found is not None and found[0] < PRINT_BELOW
