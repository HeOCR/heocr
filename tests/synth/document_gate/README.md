# Open document-format gate

Generate 60 fictional documents, 12 each for Word, Excel, PowerPoint, mail and standalone images. The expectations cover reading order, displayed signed values, structure, OCR and messages for unread content. The authored fixture data is CC0 1.0.

Use Python with Pillow built with RAQM, python-docx 1.2, openpyxl and python-pptx. Supply David Libre if it is installed outside the default path.

```sh
python tests/synth/document_gate/make.py /tmp/heocr-open/fixtures --font /path/to/DavidLibre-Regular.ttf
python tests/synth/document_gate/check.py /path/to/bin/heocr /tmp/heocr-open-results --corpus /tmp/heocr-open
```

The checker writes each CLI record and stderr, then a report of missing text, order, structure and notices. It exits normally when it finds content faults, which appear as `check` results with details. Start with a new results path for each wheel or fixture version. Use `--skip-images` for a faster digital check covering 46 of the files.

The mail cases exercise 11 raw MIME messages and a standalone HTML export. D4 does not include MIME email reading. The full report keeps sign, page and warning checks separate from explicit unsupported-format results.

## Initial results

All 60 fixtures were read with the verified main wheel at `a2dbed56` on macOS. Forty-one passed, and two passed with the expected unread notice for a chart or a picture. Six fixtures exposed five faults. The remaining 11 were the unsupported MIME messages, all with an explicit warning.

| Family | Finding |
| --- | --- |
| Word | Explicit page breaks disappear from the Word export. [#390](https://github.com/HeOCR/heocr/issues/390) |
| Excel | A millisecond timestamp rounds into the next second without a message. A comment-only workbook reports an unread drawing even though the comment was extracted. [#387](https://github.com/HeOCR/heocr/issues/387), [#388](https://github.com/HeOCR/heocr/issues/388) |
| PowerPoint | The record omits the slide inventory, including a trailing blank slide. [#389](https://github.com/HeOCR/heocr/issues/389) |
| Mail | The reader rejects raw MIME files with an explicit message. The standalone HTML export passes. |
| Images | Two separately headed columns in a clean PNG are interleaved one row at a time, without a message. [#392](https://github.com/HeOCR/heocr/issues/392) |
