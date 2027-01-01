# ocrd-heocr

`ocrd-heocr-recognize` runs local Hebrew recognition in an [OCR-D workspace](https://ocr-d.de/en/workflows). It reads one METS input file group and writes a new file group of PAGE-XML with line and word polygons and Unicode transcriptions.

## Install

Use Python 3.11 or newer. Install Tesseract with Hebrew data (`heb`). In the environment that runs OCR-D, install the integration from the HeOCR repository root.

```sh
python -m pip install ./integrations/ocrd-heocr
ocrd-heocr-recognize --help
```

This installs the processor's [ocrd-tool.json](src/ocrd_heocr/ocrd-tool.json) and the HeOCR wheel. Installing HeOCR alone does not register the processor.

## Recognize

From a workspace containing `mets.xml`, use the name of the PAGE file group as `-I`. Choose a new name for `-O`.

```sh
ocrd-heocr-recognize -I OCR-D-SEG -O OCR-D-HEOCR
ocrd workspace validate --page-strictness strict --page-coordinate-consistency both
```

- On unsegmented pages the processor creates text regions, an explicit reading order, lines and words. OCR-D can also supply a blank PAGE template from an image group.
- On segmented input the processor reads leaf text regions. A region without lines gets a region-level read. Existing lines are read individually and retain their IDs, polygons and baselines. Non-text regions and existing region order are preserved.
- Existing text or word annotations are protected by default. To re-recognize them in a separate output group, use `ocrd-heocr-recognize -I OCR-D-HEOCR -O OCR-D-RECHECK -P overwrite true`. This replaces the previous word and glyph annotations in the output. The input files stay unchanged.

HeOCR receives local raster bytes. No GPU, VLM or network service is needed for recognition. Check the processor log for unread regions. Failed OCR calls and unusable text coordinates raise errors.

## Text order and geometry

The output uses the default PAGE namespace. For columns, follow `ReadingOrder` and then each region’s stored lines. A reader that sorts boxes by position can interleave columns.

Read `TextEquiv/Unicode` directly for logical text. A region joins its lines with newlines and a line joins words with spaces. Hebrew characters, combining marks and numbers stay in logical order. For a line with `readingDirection="right-to-left"`, OCR-D traverses the `Word` children from last to first when deriving the line text. Consumers walking raw XML must do the same. Do not reverse characters within words.

The processor maps HeOCR line boxes through the OCR-D workspace transform to the original page. Word boxes are estimates. It splits the ink at whitespace gaps and assigns the resulting boxes using Unicode bidirectional layout. If words touch, it estimates the cuts from token lengths. Review coordinates before using them as ground truth. A table without cell positions falls back to row bands and does not acquire a new table structure.

## Optional models

The default `model=auto` uses HeOCR's locally installed readers. The [OCR-D resource manager](https://ocr-d.de/core/api/ocrd/ocrd.cli.resmgr.html) also lists the modern, old-print, literature and pointed Tesseract models in the HeOCR organization on Hugging Face. The processor metadata gives each download's immutable revision, filename, size and SHA-256. To select one explicitly, run

```sh
ocrd resmgr list-available -e ocrd-heocr-recognize
ocrd resmgr download ocrd-heocr-recognize heocr-tess-modern-v1.0.traineddata
ocrd-heocr-recognize -I OCR-D-SEG -O OCR-D-MODERN -P model heocr-tess-modern-v1.0.traineddata
```

The download is optional and needs network access. An explicit resource must resolve locally and pass HeOCR's SHA-256 check. This mode uses the selected Tesseract model with the neural line reader disabled.

## Tests

After installation, run `python -m unittest discover -s tests -v` from this directory. These offline tests use generated images and PAGE documents, mock recognition and validate both schema and text/coordinate consistency.

For an end-to-end check with local OCR, use a Hebrew-capable font and a Pillow build with RAQM.

```sh
python tests/check_workspace.py "/path/to/Arial.ttf"
```

This creates an isolated METS workspace and an invented five-line scan, runs the processor on a blank template and the resulting segmented PAGE, validates the workspace and checks word positions and logical order. Font or model changes may affect the exact transcription. No fonts, models or scans are included in this package.

The integration is Apache-2.0. Its optional installation brings OCR-D and other dependencies under their own licences, including fpdf2 (LGPL-3.0-only) for bidirectional layout. Core HeOCR has no dependency on this processor.
