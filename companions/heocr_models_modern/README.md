# heocr-models-modern

HeOCR's models for modern documents: the Tesseract recognizer and the line reader. Data only: no code runs from this package.

[heocr](https://github.com/HeOCR/heocr) requires it at an exact version, so `pip install heocr` installs it, and heocr
reads these files without a download, also offline. You do not need to install it yourself.

| file | model | bytes | licence |
|---|---|---|---|
| `heocr_lines_modern.onnx` | heocr-reader-modern-v1.0 | 16,933,302 | Apache-2.0 |
| `heocr_modern_measured.traineddata` | heocr-tess-modern-v1.0 | 5,678,607 | Apache-2.0 |

heocr checks every file against the sha256 pinned in `heocr.models` before it uses it. `manifest.json` lists the
files with their pins and their sources on Hugging Face. Each file's licence and notice ship next to it.
