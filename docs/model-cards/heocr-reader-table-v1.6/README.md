---
license: apache-2.0
language:
- he
tags:
- ocr
- onnx
- table-recognition
---

# HeOCR table cell reader v1.6

This CPU model transcribes a single cropped line of modern Hebrew print, especially figures in a scanned table. HeOCR finds the rows and cells, cuts the lines and compares the readings. The engine can also ask this reader to separate numbers in a list. Use the ordinary page reader for general prose.

## Installation and verification

With a compatible HeOCR release, run `heocr --download-model heocr-reader-table-v1.6` before working offline. HeOCR checks the file size and SHA-256 before using the model. The engine uses the confidence limit calibrated for this export.

| File | SHA-256 |
| --- | --- |
| `heocr-reader-table-v1.6.onnx` | `4fb3c5180915f87da794cb21ad9f674560e025f40b46d40511b386829dc30830` |

## Training material and licences

This reader continues from the Apache-2.0 table reader v1.2. It uses images of printed tables, forms, scanned and photographed print, gazettes and statistical abstracts, historical and pointed Hebrew print, and generated text and figures. Examples include lists with printed spaces, signs, amounts and ranges.

HeOCR releases the weights under Apache-2.0. The underlying material retains its own terms. Sources include public-domain works, material used with permission, Creative Commons material and public documents used under the project's fair-use policy. See [NOTICE](NOTICE) for credits and restrictions. The distribution excludes source pages, crops, labels and fonts.

## Limitations

A clear cell can receive a disagreement warning even when the selected number is correct. Check the alternatives against the page. A number without a warning can also be wrong.

The raw reader can exchange the endpoints of a short range, even with a visible dash. The engine compares the first reading and the image with the model output. Check range direction, missing signs, decimal points and leading digits against the scan. A confidence cutoff can leave a list in the order returned by the first reader. Tight crops and crowded boundaries can remove part of a character before recognition. The model cannot reconstruct missing ink or decide which row a figure belongs to.

Report suspected source or attribution problems through [HeOCR issues](https://github.com/HeOCR/heocr/issues). Keep private documents out of public reports.
