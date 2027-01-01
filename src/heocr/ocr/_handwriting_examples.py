"""Private, local snapshots of the lines used to compare two handwriting readers."""

from __future__ import annotations

import base64
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path

from PIL import Image


def _picture(image):
    # Store the full-resolution pixels the reader sees. Discard source metadata.
    gray = image.convert("L")
    gray.info.clear()
    data = io.BytesIO()
    gray.save(data, format="PNG")
    return base64.b64encode(data.getvalue()).decode("ascii")


def snapshot(lines):
    rows = [[_picture(row.image), row.text, row.page] for row in lines]
    body = json.dumps(rows, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(body).hexdigest().encode("ascii") + b"\n" + body


def _beside(path):
    return Path(path).with_name(Path(path).name + ".lines")


@contextmanager
def _new(path):
    # Never truncate a pre-existing update or its examples, even on a partial save.
    stream = open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600))
    try:
        with stream:
            yield stream
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def save(path, update, examples):
    with _new(Path(path)) as model, _new(_beside(path)) as lines:
        lines.write(examples)
        model.write(update)
        model.flush()


def restore(path):
    try:
        checksum, _, body = _beside(path).read_bytes().partition(b"\n")
    except FileNotFoundError:
        raise ValueError("No saved lines found beside this file. Teach again from your original corrections.") from None
    if checksum != hashlib.sha256(body).hexdigest().encode("ascii"):
        raise ValueError("The saved corrections are damaged")
    for picture, text, page in json.loads(body):
        with Image.open(io.BytesIO(base64.b64decode(picture, validate=True)), formats=["PNG"]) as image:
            yield image.copy(), text, page
