<!-- DRAFT of the Hugging Face model card (HeOCR/heocr-reader-table, v1.2). Placeholders: upload revision, held-out rows, category wording (data to confirm). Not published. -->
---
license: apache-2.0
language:
- he
tags:
- ocr
- onnx
- table-recognition
---

# HeOCR table cell reader v1.2

This CPU model reads one printed line in a Hebrew table cell. HeOCR locates the table, segments the text and decides whether to keep each reading. The model cannot locate a table or recover its structure on its own. Use it for modern printed tables, including numeric grids. Keep the usual page reader for surrounding prose.

v1.2 follows v1.0 with the same recipe and architecture. It was retrained from scratch on a training bank that leaves out lines from sources whose terms bar commercial use or copying. It reads like v1.0 on our development scans; it is not a quality upgrade.

## Use

HeOCR versions with the table reader integration fetch the model on the first eligible table. To prepare an offline machine, run `heocr --download-model heocr-reader-table-v1.2` while online, then set `HF_HUB_OFFLINE=1`. The file is 16,933,302 bytes. Its SHA-256 is `86a1fa32c2577c47ef88a48432130165a488af6215089cd29b9843c80f5c1622`.

The ONNX graph stores weights in 16 bits. The HeOCR CRNN loader reads the alphabet, image height and confidence threshold from model metadata and handles bidirectional text. The confidence threshold is 0.944. Verify important figures against the original document.

## Training and scope

The model has 8,435,147 parameters. Training used 14 million sampled examples with augmentation, generated lines and a 704,759-line bank. The bank included 89,279 eligible TT1 table lines, plus modern scans, photographs, forms, historical and pointed print, and synthetic material. The weights are Apache-2.0. See NOTICE and the accompanying credits for source acknowledgements. Training images and transcripts are excluded from this release.

## Development results

We compared v1.2 with v1.0 on the same nine development scans, with the same HeOCR build (0.4.22) and the same scorer; only the table reader file differed. Differences are v1.2 minus v1.0, mean over pages, with a 95% interval from a per-page bootstrap (n = 9, so the interval shows spread, not a calibrated bound). These are development figures, read after per-page feedback to the developers, and not test results.

| Measure | v1.0 | v1.2 | Difference [95%] |
|---|---:|---:|---|
| Page value recall (4,058 values) | 0.945 | 0.945 | −0.0009 [−0.0057, +0.0038] |
| Value precision | 0.945 | 0.945 | −0.0001 [−0.0050, +0.0045] |
| Table structure (GriTS-Con) | 0.776 | 0.775 | −0.0008 [−0.0023, +0.0002] |
| Row-count exact match | 0.111 | 0.111 | 0 |

No measure is worse beyond its interval, and no gain is shown. They do not establish performance on other scans, handwritten tables or arbitrary page layouts. PLACEHOLDER: add the held-out set rows when the gate has run.

## Data safeguards and sources

Training lines were sorted by the terms of their source. Lines from sources with no commercial-use grant or with no-copying terms were left out of this release. Of the 756,052 training images listed for the build (validation sets excluded), 683,629 come from sources that allow commercial reuse or from our own captures, 72,290 from sources that state no licence or only a general rights notice, and 133 (0.018%) from a site that asks for non-commercial use, kept within the project's small fair-use share. The build screened lines for reservations, rights holds and page overlap with the development scans, and a separate capture check.

Memorisation check: we gave the reader only the first third (by ink width, from the reading start) of 300 seeded long lines from public documents and 300 from office documents. Its readings contained no word beyond the visible fragment, after a manual look at the two readings the counter flagged (alignment artefacts of identical words). Reading the whole line instead, the same counter found 1,358 such words, so the counter works. This check cannot rule out memorisation. For source corrections or opt-out requests, contact [HeOCR](https://github.com/HeOCR/heocr/issues) without posting private documents.
