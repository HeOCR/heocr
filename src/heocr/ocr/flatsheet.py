"""A photographed sheet made flat before it is read: curled, folded or seen from one side, its lines run level and evenly apart again.

On a sheet that bends away, lines stand close together and steeply aslant, and the text detector joins several of them into one
patch or misses them. A small network (UVDoc, MIT licence) tells for a grid of points on the flat sheet where they lie on the photo."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

SIZE = 488, 712  # pixels: the photo as the network sees it
THREADS = 4
AROUND = 4, 3  # rows and columns of the grid added on each side: about a tenth of the sheet
EDGE = 4  # steps of the grid that tell how an edge goes on
BENT = 7.5  # degrees between the steepest rises and falls of the sheet's lines: a flatter one is read as it lies
SPREAD = 3.0  # degrees between the directions of the long lines found as the sheet lies: with less, the network is not asked
SURER = 1.01  # times as much sure text as the photo as it lies: the reading of the flat sheet takes its place


def around(grid):
    """The grid with ``AROUND`` more rows and columns on each side, going on as its edges do: the network's sheet may end a
    little inside the real one, and text at the edge would be cut off."""
    import numpy as np

    for axis, more in enumerate(AROUND):
        grid = np.moveaxis(grid, axis, 0)
        steps = np.arange(1, more + 1).reshape(-1, *[1] * (grid.ndim - 1))
        before, after = (grid[0] - grid[EDGE]) / EDGE, (grid[-1] - grid[-1 - EDGE]) / EDGE
        grid = np.moveaxis(np.concatenate([(grid[0] + steps * before)[::-1], grid, grid[-1] + steps * after]), 0, axis)
    return grid


def bend(grid) -> float:
    """How far apart the directions are that level lines have on the photo, in degrees; a tilt they all share counts for nothing."""
    import numpy as np

    step = np.diff(grid, axis=1)
    angle = np.degrees(np.arctan2(step[..., 1], step[..., 0]))
    angle = angle[:, :angle.shape[1] // 3 * 3].reshape(len(angle), -1, 3).mean(2)  # three steps together: one is only rounding
    low, high = np.percentile(angle, (3, 97))
    return float(high - low)


@dataclass
class Sheet:
    """The flat image, and where its points lie on the photo."""

    image: object
    grid: object  # rows, columns, (x, y) in the photo's pixels

    def back(self, x: float, y: float) -> tuple[float, float]:
        rows, columns = self.grid.shape[:2]
        u = min(max(x / max(self.image.width - 1, 1), 0.0), 1.0) * (columns - 1)
        v = min(max(y / max(self.image.height - 1, 1), 0.0), 1.0) * (rows - 1)
        i, j = min(int(v), rows - 2), min(int(u), columns - 2)
        v, u = v - i, u - j
        point = (self.grid[i, j] * (1 - u) + self.grid[i, j + 1] * u) * (1 - v) + (self.grid[i + 1, j] * (1 - u) + self.grid[i + 1, j + 1] * u) * v
        return float(point[0]), float(point[1])

    def box_back(self, box) -> list[float]:
        """The box on the photo around a box of the flat image."""
        x0, y0, x1, y1 = box
        points = [self.back(x0 + (x1 - x0) * k / 8, y) for k in range(9) for y in (y0, y1)]
        xs, ys = zip(*points)
        return [min(xs), min(ys), max(xs), max(ys)]


def may_bend(pieces) -> bool:
    """Whether the lines found on the photo run in directions far enough apart for the sheet to bend: a cheap look first."""
    import math

    import numpy as np

    angles = [math.degrees(piece.angle) for piece in pieces if piece.width > 4 * piece.height]
    if len(angles) < 3:
        return False
    low, high = np.percentile(angles, (5, 95))
    return float(high - low) >= SPREAD


def sure_text(lines) -> float:
    """How much was read, and how surely: the letters and digits of all words, each counted by its confidence."""
    return sum(sum(ch.isalnum() for ch in word.text) * word.confidence / 100 for line in lines for word in line.words)


def flattener_for(doc) -> Flattener | None:
    """The document's flattener, loaded once; None, with a document flag, when it cannot run here."""
    from heocr.models import SHEET_FLATTENER, ModelError, locate

    key = ("sheet_flattener",)
    if key not in doc._ocr_engines:
        try:
            doc._ocr_engines[key] = Flattener(locate(SHEET_FLATTENER), SHEET_FLATTENER.sha256)
            doc.components[f"sheet_flattener:{SHEET_FLATTENER.name}"] = f"sha256:{SHEET_FLATTENER.sha256}"
        except (ModelError, ImportError, ValueError):
            doc._ocr_engines[key] = None
            doc.flags.append("sheet_flattener_unavailable")
    return doc._ocr_engines[key]


class Flattener:
    def __init__(self, path: Path, sha256: str, threads: int = THREADS):
        import os

        from heocr._onnx import runtime, use_arena

        onnxruntime = runtime()

        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError("the flattening model's file is not the pinned one")
        options = onnxruntime.SessionOptions()
        options.enable_cpu_mem_arena = use_arena()
        options.intra_op_num_threads = min(threads, os.cpu_count() or 1)
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.log_severity_level = 3
        self._session = onnxruntime.InferenceSession(data, options, providers=["CPUExecutionProvider"])

    def grid(self, image):
        """Where the points of the flat sheet lie on the photo: rows, columns, (x, y)."""
        import numpy as np
        from PIL import Image

        from heocr._onnx import release_workspace

        source = image if image.mode in ("L", "RGB") else image.convert("RGB")
        small = source.resize(SIZE, Image.Resampling.BILINEAR)
        if small.mode == "L":
            small = small.convert("RGB")
        pixels = (np.asarray(small, np.float32) / 255).transpose(2, 0, 1)[None]
        grid = self._session.run(None, {self._session.get_inputs()[0].name: np.ascontiguousarray(pixels)})[0][0].transpose(1, 2, 0)
        release_workspace()
        return (grid + 1) / 2 * np.array([image.width - 1, image.height - 1])

    def flat(self, image, *, max_pixels: int | None = None) -> Sheet | None:
        """Flatten a bent sheet, or return None if already flat. Check any pixel limit before allocating the output."""
        from PIL import Image

        grid = self.grid(image)
        if bend(grid) < BENT:
            return None
        rows, columns = grid.shape[:2]
        size = round(image.width * (1 + 2 * AROUND[1] / (columns - 1))), round(image.height * (1 + 2 * AROUND[0] / (rows - 1)))
        if max_pixels is not None and size[0] * size[1] > max_pixels:
            raise ValueError("flattened sheet exceeds the pixel limit")
        grid = around(grid)
        rows, columns = grid.shape[:2]
        across = [round(k * size[0] / (columns - 1)) for k in range(columns)]
        down = [round(k * size[1] / (rows - 1)) for k in range(rows)]
        mesh = [((across[j], down[i], across[j + 1], down[i + 1]),
                 [float(v) for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)) for v in grid[a, b]])
                for i in range(rows - 1) for j in range(columns - 1)]
        paper = image.convert("L").resize((32, 32)).getextrema()[1]
        return Sheet(image.transform(size, Image.Transform.MESH, mesh, Image.Resampling.BICUBIC,
                                     fillcolor=paper if image.mode == "L" else (paper,) * 3), grid)
