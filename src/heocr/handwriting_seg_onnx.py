"""The handwriting segmenter (heocr-seg-handwriting v1) on ONNX Runtime: the network's forward pass in ONNX and Kraken's
baseline and polygon post-processing (vendored in ``heocr.handwriting_blla``). No PyTorch and no Kraken at inference.

It reproduces ``kraken-own`` (Kraken 7.2 running the same weights): the same input scaling, the same heat-map vectorising
and the same repairs afterwards. ``tests/test_handwriting_segmenter_onnx.py`` and the parity table in the pull request
compare the two."""
from __future__ import annotations

import hashlib
from pathlib import Path

HEIGHT = 1800  # the network's input height; the width follows the aspect ratio
# Classes of the heat maps: start separator, end separator, baseline, paragraph region.
START, END, BASELINE, REGION = 0, 1, 2, 3
THRESHOLD_LINE = 0.17
LOOK_EDGE = 600  # pixels of a page's long edge in ``lines_across``: a third of the network's own height


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class OnnxBllaSegmenter:
    """``name`` is ``kraken-own``: the automatic routes treat it as the same segmenter, with ``runtime`` ``onnx``."""

    name = "kraken-own"
    runtime = "onnx"

    def __init__(self, model, sha256: str, session=None, height: int = HEIGHT):
        """``session``: an object with ``run(None, {"image": array})`` that serves the network (the phone apps' native
        runtime); without it the model runs in ONNX Runtime for Python."""
        if _sha256(model) != sha256:
            raise ValueError(f"{Path(model).name}: sha256 does not match its pin")
        self.height = height  # the network's input height (the width follows the aspect ratio)
        if session is not None:
            self.session, self.sha256, self.version = session, sha256, "onnxruntime native"
            return
        from heocr._onnx import runtime, use_arena

        ort = runtime()
        options = ort.SessionOptions()
        options.log_severity_level = 3  # errors only: its warnings are about the model file, not the document
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._ort = ort
        self._arena = options.enable_cpu_mem_arena = use_arena()
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.sha256 = sha256
        self.version = "onnxruntime " + ort.__version__

    # ---- the network ------------------------------------------------------------------------------------------------

    def _maps(self, image, target: int | None = None):
        """Sigmoid heat maps of ``image`` (RGB), upsampled to the network's input size, and that size's grey image.
        ``target``: another input height than the network's own."""
        import numpy as np
        from PIL import Image

        from heocr._onnx import release_workspace

        width, height = image.size
        target = target or getattr(self, "height", HEIGHT)
        source = image if image.mode in ("L", "RGB") else image.convert("RGB")
        scaled = source.resize((int(width * target / height), target), Image.LANCZOS)
        if scaled.mode == "L":
            scaled = scaled.convert("RGB")
        del source
        grey = np.asarray(scaled.convert("L"))
        x = np.asarray(scaled, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        del scaled
        x = np.ascontiguousarray(x.max() - x)  # Kraken inverts: ink is high
        # Hand the network's working memory (about a gigabyte at this size) back before the post-processing starts.
        ort = getattr(self, "_ort", None)
        extra = ()
        if ort is not None and getattr(self, "_arena", True):
            run_options = ort.RunOptions()
            run_options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")
            extra = (run_options,)
        if ort is not None:
            release_workspace()
        try:
            out = self.session.run(None, {"image": x}, *extra)[0][0]
        except Exception as exc:
            # The automatic handwriting route can recover by using the print reading.
            # Say why this pass failed without exposing a model path or document text.
            from heocr._onnx import allocation_failed

            if allocation_failed(exc):
                import logging

                logging.getLogger(__name__).warning("heocr: Not enough memory to locate handwritten lines on this page.")
            raise
        del x
        if ort is not None:
            release_workspace()
        # torch.nn.functional.interpolate(size=..., mode="nearest"): source index = floor(target index * in / out)
        rows = (np.arange(grey.shape[0]) * out.shape[1] // grey.shape[0]).astype(np.intp)
        cols = (np.arange(grey.shape[1]) * out.shape[2] // grey.shape[1]).astype(np.intp)
        up = out[:, rows][:, :, cols]
        return 1.0 / (1.0 + np.exp(-up)), grey

    # ---- lines ------------------------------------------------------------------------------------------------------

    def lines_across(self, image, share: float) -> int | None:
        """About how many lines reach over ``share`` of the page's width, by a look at the page made small: baselines only,
        no polygons. It costs a tenth of ``segment``, or less. None where the network runs outside this process
        (the phone apps), whose input size is set there."""
        from heocr.handwriting_blla import vectorize_lines

        if getattr(self, "_ort", None) is None:
            return None
        height = max(32, round(LOOK_EDGE * image.height / max(image.size)))
        heat, _ = self._maps(image, height)
        lines = vectorize_lines(heat[(START, END, BASELINE), :, :], text_direction="horizontal", threshold=THRESHOLD_LINE)
        across = [[point[0] for point in line] for line in lines]
        return sum(max(xs) - min(xs) >= share * heat.shape[2] for xs in across)

    def segment(self, image):
        """Lines of one page as ``TextLine``s, as ``KrakenBllaSegmenter.segment`` returns them for ``kraken-own``."""
        import numpy as np
        from PIL import ImageOps

        from heocr.handwriting_blla import (
            is_in_region,
            gaussian,
            line_polygon,
            scale_polygonal_lines,
            scale_regions,
            sobel,
            vectorize_lines,
            vectorize_regions,
        )
        from heocr.handwriting_page import TextLine, _manuscript_order, _separate_manuscript_lines

        view = image
        if image.width > image.height:
            view = ImageOps.expand(image, (0, 0, 0, image.width - image.height), fill="white")
        heat, grey = self._maps(view)
        scale = np.divide(view.size, grey.shape[::-1])
        regions = scale_regions(vectorize_regions(heat[REGION]), scale)
        regions = scale_regions(regions, 1 / scale)  # Kraken hands the polygons back at network scale
        baselines = vectorize_lines(heat[(START, END, BASELINE), :, :], text_direction="horizontal", threshold=THRESHOLD_LINE)
        features = gaussian(sobel(grey), 0.5)
        kept = []
        for index, baseline in enumerate(baselines):
            others = baselines[:index] + baselines[index + 1:] + [r for r in regions if is_in_region(baseline, r)]
            polygon = line_polygon(baseline, others, features)
            if polygon is not None:
                kept.append((baseline, polygon))
        scaled = scale_polygonal_lines(kept, scale)
        detected = [TextLine(tuple(map(tuple, b)), tuple(map(tuple, p))) for b, p in scaled]
        return _manuscript_order(_separate_manuscript_lines(detected, image.size), preserve_columns=True)
