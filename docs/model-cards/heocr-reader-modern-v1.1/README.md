---
license: apache-2.0
language: he
pipeline_tag: image-to-text
library_name: onnx
tags:
- ocr
- hebrew
- onnx
- ctc
- line-recognition
---

# heocr-reader-modern v1.1

A small model that reads one printed line of modern Hebrew, with the numbers, punctuation and English in it. [heocr](https://github.com/HeOCR/heocr) uses it to read scans: Tesseract finds the lines on the page, this model reads them, and Tesseract's text stays where the model is unsure.

**You don't need to download it yourself.** It is part of heocr's own package from version 0.4.25, and on by default for ordinary scans. An install from GitHub gets it with `heocr --download-model heocr_lines_modern`. v1.0, used up to 0.4.24, stays in this repository.

## Why v1.1

v1.0 had been trained on 500 of the 1,087 line images of Rivok Labs' benchmark. That made its score there unfair to other readers. v1.1 has the same design and was trained from scratch without any of the 1,087 images, and without their texts.

**One link to v1.0 remains:** v1.0's readings helped clean two groups of v1.1's training lines, the ones taken from public documents (see "Training data"). They placed punctuation and spaces in corrected labels, and lines whose letters v1.0 read differently from the document's own text were left out.

## What it is

- **File:** `heocr-reader-modern-v1.1.onnx`, 16,933,302 bytes, `sha256:e046c16fda0c3e34742eb8c97c26761621a1771e260a321ff3771068a0fe0a87`.
- **Network:** convolutions and a transformer encoder of 6 layers with a CTC output, 8.4 million parameters, stored in 16 bits. Trained from scratch; it continues no other model.
- **Input:** one line of print in grey, 48 pixels high, with pixel values `1 - pixel/255`, any width, one line or a batch.
- **Output:** characters in the order they stand on the page, from left to right. heocr puts them into reading order.
- **In the file's metadata:** the alphabet (`heocr.crnn.alphabet`) and the confidence limit (`heocr.crnn.min_confidence`, 0.932). heocr keeps Tesseract's text for a line below the limit.
- It runs on an ordinary processor with ONNX Runtime.

## What it is for

- **Good for:** scans and clean copies of modern documents, such as letters, forms, tables, reports and official gazettes.
- **Not made for:** photos, old print, pointed print as a main use, handwriting.
- **Known weak points:** on faint scans and bad copies it mixes up letters that look alike (ח, ה and ת; ו and י; ב and כ). It can read a number wrongly and look sure, and on poor copies it can read the comma in an amount as a dot. heocr flags numbers that this model and Tesseract read differently; check the others against the page too where they matter.

## Results

There is no held-out result for this file on its own. HeOCR publishes figures only from pages that took no part in training or in choosing a model, and for whole systems rather than single files. Those figures are on the [HeOCR benchmarks page](https://heocr.org/en/benchmarks.html).

## Training data

v1.1 was trained on 14 million samples in December 2026, drawn from 594,255 lines and from lines drawn during training.

| Lines | From | Terms |
|---:|---|---|
| 333,672 | Invented documents drawn by HeOCR's generator to look like phone photos | HeOCR's own |
| 123,858 | Printed and scanned statistical tables: Central Bureau of Statistics (58,728), National Insurance Institute (62,417), Bank of Israel (2,713) | CBS: open licence. The other two: no open licence, training only |
| 93,378 | HeOCR's Hebrew print line pairs, from public-domain printings | CC BY-SA 4.0 |
| 26,903 | Knesset plenary records (23,410) and official gazettes (3,493) | Not under copyright in Israel |
| 6,125 | 109 public documents of public bodies, higher education and non-profit organisations | Many have no open licence: training only |
| 4,422 | HeOCR's own printed sheets, photographed and scanned | Images CC0, texts mostly CC BY 4.0 |
| 4,417 | Forms, letters and notices that HeOCR invented | CC0 |
| 1,480 | 17 printed pages of public documents | Partly open licence, the rest training only |

- **No open licence:** these lines were used for training only, under Israeli fair use (section 19 of the Copyright Act, 2007). Neither the documents nor their lines are published. One site, with 100 lines (0.02%), permits non-commercial use only.
- **What was left out:** documents were screened for commercial publishers' articles, private people's details, sites that block crawling or reserve text and data mining, terms that forbid AI training, and terms that forbid both commercial use and copying.
- **Ask to be left out:** a publisher can ask at [HeOCR's issues page](https://github.com/HeOCR/heocr/issues). Please don't post private documents there.

## Does it repeat its training text?

HeOCR checked this file for text learned by heart. It was given 9,416 of its training lines with a piece of the picture cut off or painted over, and the check counted words it wrote that were no longer in the picture. v1.0, which never learned these lines, read the same pictures for comparison.

| Lines from | Lines checked | Words left to judge |
|---|---:|---:|
| Statistical tables | 4,581 | 3 |
| Public documents | 2,987 | 1 |
| Office documents | 958 | 0 |
| Printed public pages | 890 | 0 |

Each of the four words was looked at and judged a misreading, not remembered text. In all four, the edge had cut a character in half. This is a check of a sample: it can't prove that the model never repeats training text.

## Licence

The weights are licensed under the Apache License 2.0: see [LICENSE](LICENSE), [NOTICE](NOTICE) and [CREDITS.heocr_lines_modern.txt](CREDITS.heocr_lines_modern.txt). The training lines keep their own licences, named above.

v1.0, which stays in this repository, was trained on other sources: see [NOTICE.v1.0](NOTICE.v1.0).
