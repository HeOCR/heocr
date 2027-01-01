"""Private, data-only encoding of unfinished PDF pages.

The public record deliberately omits layout evidence still needed by later
passes. Preserve it here, including tuple keys, counters and dict order.
Never load executable objects or import a class named by a cache file.
"""
from __future__ import annotations

import base64
import json
import zlib
from collections import Counter
from dataclasses import fields

from heocr.contract import Block, Cell, Line, Page, Unread
from heocr.pdf.fontdigits import DigitFont, DigitFonts

_RECORDS = {c.__name__: c for c in (Block, Cell, Line, Page, Unread, DigitFont, DigitFonts)}


def _encode(x):
    if x is None or type(x) in (str, int, float, bool):
        return x
    if type(x) is list:
        return [_encode(v) for v in x]
    if type(x) in (dict, Counter):
        return {type(x).__name__: [[_encode(k), _encode(v)] for k, v in x.items()]}
    if type(x) in (tuple, set):
        return {type(x).__name__: [_encode(v) for v in x]}
    name = type(x).__name__
    if type(x) is _RECORDS.get(name):
        return {name: _encode({f.name: getattr(x, f.name) for f in fields(x)})}
    if name == "Raised":
        return {"raised": _encode(list(x))}
    if type(x).__module__.startswith("numpy"):
        if not x.ndim:
            return _encode(x.item())
        return {"array": [x.dtype.str, x.tolist()]}
    if type(x).__module__.startswith("PIL.") and x.mode in ("L", "RGB", "1"):
        return {"image": [x.mode, x.size, base64.b64encode(x.tobytes()).decode("ascii")]}
    raise TypeError(f"unsupported page evidence: {name}")


def _decode(obj):
    (tag, data), = obj.items()
    if tag in _RECORDS:
        return _RECORDS[tag](**data)
    if tag in ("dict", "Counter"):
        return dict(data) if tag == "dict" else Counter(dict(data))
    if tag in ("tuple", "set"):
        return tuple(data) if tag == "tuple" else set(data)
    if tag == "raised":
        from heocr.ocr.note_marks import Raised

        return Raised(*data)
    if tag == "array":
        import numpy as np

        dtype, values = data
        if np.dtype(dtype).kind in "fiub":
            return np.array(values, dtype=dtype)
    if tag == "image":
        from PIL import Image

        mode, size, raw = data
        if mode in ("L", "RGB", "1"):
            return Image.frombytes(mode, tuple(size), base64.b64decode(raw))
    raise ValueError("unexpected page evidence")


def pack(page) -> bytes:
    return zlib.compress(json.dumps(_encode(page), ensure_ascii=False, separators=(",", ":")).encode(), 1)


def unpack(payload: bytes):
    return json.loads(zlib.decompress(payload), object_hook=_decode)
