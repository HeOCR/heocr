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


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class OnnxBllaSegmenter:
    """``name`` is ``kraken-own``: the automatic routes treat it as the same segmenter, with ``runtime`` ``onnx``."""

    name = "kraken-own"
    runtime = "onnx"

    def __init__(self, model, sha256: str):
        import onnxruntime as ort

        if _sha256(model) != sha256:
            raise ValueError(f"{Path(model).name}: sha256 does not match its pin")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.sha256 = sha256
        self.version = "onnxruntime " + ort.__version__

    # ---- the network ------------------------------------------------------------------------------------------------

    def _maps(self, image):
        """Sigmoid heat maps of ``image`` (RGB), upsampled to the network's input size, and that size's grey image."""
        import numpy as np
        from PIL import Image

        width, height = image.size
        scaled = image.convert("RGB").resize((int(width * HEIGHT / height), HEIGHT), Image.LANCZOS)
        grey = np.asarray(scaled.convert("L"))
        x = np.asarray(scaled, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        x = x.max() - x  # Kraken inverts: ink is high
        out = self.session.run(None, {"image": np.ascontiguousarray(x)})[0][0]
        # torch.nn.functional.interpolate(size=..., mode="nearest"): source index = floor(target index * in / out)
        rows = (np.arange(grey.shape[0]) * out.shape[1] // grey.shape[0]).astype(np.intp)
        cols = (np.arange(grey.shape[1]) * out.shape[2] // grey.shape[1]).astype(np.intp)
        up = out[:, rows][:, :, cols]
        return 1.0 / (1.0 + np.exp(-up)), grey

    # ---- lines ------------------------------------------------------------------------------------------------------

    def segment(self, image):
        """Lines of one page as ``TextLine``s, as ``KrakenBllaSegmenter.segment`` returns them for ``kraken-own``."""
        import numpy as np
        import shapely.geometry as geom
        from PIL import ImageOps

        from heocr.handwriting_blla import (
            calculate_polygonal_environment,
            gaussian_filter,
            is_in_region,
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
        heat, grey = self._maps(view.convert("RGB"))
        scale = np.divide(view.size, grey.shape[::-1])
        regions = [r for r in scale_regions(vectorize_regions(heat[REGION]), scale)]
        regions = scale_regions(regions, 1 / scale)  # Kraken hands the polygons back at network scale
        baselines = [(x) for x in vectorize_lines(heat[(START, END, BASELINE), :, :], text_direction="horizontal",
                                                  threshold=THRESHOLD_LINE)]
        features = gaussian_filter(sobel(grey), 0.5)
        reg_polygons = [geom.Polygon(r) for r in regions]
        kept = []
        for index, baseline in enumerate(baselines):
            line = geom.LineString(baseline)
            others = baselines[:index] + baselines[index + 1:]
            others = others + [regions[i] for i, polygon in enumerate(reg_polygons) if is_in_region(line, polygon)]
            polygon = calculate_polygonal_environment(baselines=[baseline], im_feats=features, suppl_obj=others,
                                                      topline=False, raise_on_error=False)
            if polygon[0] is not None:
                kept.append((baseline, polygon[0]))
        scaled = scale_polygonal_lines(kept, scale)
        detected = [TextLine(tuple(map(tuple, b)), tuple(map(tuple, p))) for b, p in scaled]
        return _manuscript_order(_separate_manuscript_lines(detected, image.size), preserve_columns=True)
