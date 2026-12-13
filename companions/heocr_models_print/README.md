# heocr-models-print

HeOCR's models for old print and literature: two Tesseract recognizers and the print line reader. Data only: no code runs from this package.

[heocr](https://github.com/HeOCR/heocr) requires it at an exact version, so `pip install heocr` installs it, and heocr
reads these files without a download, also offline. You do not need to install it yourself.

| file | model | bytes | licence |
|---|---|---|---|
| `heocr_lines_print.onnx` | heocr-reader-print-v1.1 | 16,630,109 | Apache-2.0 |
| `heocr_literature.traineddata` | heocr-tess-literature-v1.1 | 5,678,607 | Apache-2.0 |
| `heocr_phist_measured.traineddata` | heocr-tess-oldprint-v1.2 | 5,678,607 | Apache-2.0 |

heocr checks every file against the sha256 pinned in `heocr.models` before it uses it. `manifest.json` lists the
files with their pins and their sources on Hugging Face. Each file's licence and notice ship next to it.
