# heocr-models-pointed

HeOCR's models for pointed print: the Tesseract recognizer and the pointed line reader. Data only: no code runs from this package.

[heocr](https://github.com/HeOCR/heocr) requires it at an exact version, so `pip install heocr` installs it, and heocr
reads these files without a download, also offline. You do not need to install it yourself.

| file | model | bytes | licence |
|---|---|---|---|
| `heocr_lines_pointed.onnx` | heocr-reader-pointed-v1.0 | 17,897,531 | Apache-2.0 |
| `heocr_pointed.traineddata` | heocr-tess-pointed-v1.0 | 5,678,607 | Apache-2.0 |

heocr checks every file against the sha256 pinned in `heocr.models` before it uses it. `manifest.json` lists the
files with their pins and their sources on Hugging Face. Each file's licence and notice ship next to it.
