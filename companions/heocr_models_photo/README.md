# heocr-models-photo

HeOCR's models for photographed pages: the text detector and the sheet flattener. Data only: no code runs from this package.

[heocr](https://github.com/HeOCR/heocr) requires it at an exact version, so `pip install heocr` installs it, and heocr
reads these files without a download, also offline. You do not need to install it yourself.

| file | model | bytes | licence |
|---|---|---|---|
| `ppocrv5_mobile_det.onnx` | ppocrv5_mobile_det | 4,826,518 | Apache-2.0 |
| `uvdoc_flat_int8.onnx` | heocr-flatten-uvdoc-v1.0 | 7,966,657 | MIT |

heocr checks every file against the sha256 pinned in `heocr.models` before it uses it. `manifest.json` lists the
files with their pins and their sources on Hugging Face. Each file's licence and notice ship next to it.
