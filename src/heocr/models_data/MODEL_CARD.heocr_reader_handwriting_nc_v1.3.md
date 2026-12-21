# HeOCR handwriting reader NC v1.3 (draft)

**Draft: not released.** The weights are not yet published; `--hw-nc` still loads NC v1.2.

**Non-commercial use only.** This optional Hebrew handwriting reader is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Keep it separate from the Apache reader. HeOCR uses it only on explicit opt-in through `--hw-nc`. The optional download is ungated. Automatic routing and the default distribution must never load these weights.

## Using this bundle

Use a HeOCR release pinned to this revision for `--hw-nc`. For an explicit local install, pass `--hw-nc-bundle DIR` with `model.onnx`, `alphabet.json`, `priors.json.gz` and `PINS.json` in the same directory. The local loader verifies each SHA-256 before inference. This bundle uses HeOCR's own reader format (`"format": "htr-vt-ctc"`). It needs a HeOCR version that reads that format. It does not use the NC v1.2 decoder files.

The reader takes a cropped line of Hebrew handwriting. A page also needs detection and reading order. Uncommon hands, weak contrast and unusual spacing can cause errors. Check transcriptions against the source image.

## What changed from NC v1.2

NC v1.3 starts from HeOCR's own Apache handwriting reader, which HeOCR trained from random initialization. It contains no Mishkefet-v1 weights and no Mishkefet language models. It adds non-commercial training lines from BiblIA (medieval Hebrew manuscripts) and from the HHD handwriting dataset. Its alphabet grows from 54 to 87 symbols, including niqqud, Latin letters and ₪. It is an 8-bit ONNX model of about 45 MB.

## Training

One build of 12,000 updates at batch 32 (384,000 draws) over 181,397 lines:
- generated handwriting: 88,000 lines (Gen1 64,000, Gen3 24,000), 10,000 connected-script lines and 43,588 open-font lines
- 23,998 replay lines
- real handwriting: 557 Pinkas TRAIN crops, 474 lines from HeOCR contributors, 4,797 Vienna lines (British Library Or. 10037), 5,243 BiblIA lines and 4,740 HHD lines

Each source had a fixed share of the draws. HeOCR's TRAIN filters removed every test page, the Pinkas DEV pages and the BiblIA lines held out for evaluation.

## Measured results

<!-- BENCHMARK ROWS: fill from eval's records once the reader/system rows vs NC v1.2 are scored. No DEV figures. -->

## Attribution

See [NOTICE](NOTICE.heocr_reader_handwriting_nc_v1.3) for source credits and licences and `HANDWRITING_NC_V13_FILES` in `heocr.models` for exact file pins.
