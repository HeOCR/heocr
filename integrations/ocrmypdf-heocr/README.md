# ocrmypdf-heocr

Make a Hebrew scan searchable with the local CPU readers in [HeOCR](https://github.com/HeOCR/heocr). This optional package provides an [OCRmyPDF engine plugin](https://ocrmypdf.readthedocs.io/en/latest/plugins.html). It has no effect unless loaded explicitly.

## Install and run

Use Python 3.11 or newer. Install [OCRmyPDF's system prerequisites](https://ocrmypdf.readthedocs.io/en/latest/installation.html) including Tesseract with Hebrew language data and the orientation data for rotation. From the root of the HeOCR checkout, in the same Python environment as OCRmyPDF, run

```sh
python -m pip install ./integrations/ocrmypdf-heocr
ocrmypdf --plugin ocrmypdf_heocr -l heb in.pdf out.pdf
```

Use `--sidecar out.txt` for a UTF-8 transcript. Add `--skip-text` for mixed scanned and searchable documents. Use `--rotate-pages` or `--deskew` for crooked scans. OCRmyPDF handles these operations with its Tesseract helpers before recognition.

Choose `heb` alone and keep the automatic OCR engine. Other language selections (including `heb+eng`) and explicit engine selections leave engine choice to OCRmyPDF. The output PDF's Creator field includes `HeOCR` when this engine ran. Keep the default fpdf2 renderer. The Tesseract-only sandwich renderer is unsupported.

The plugin calls `heocr.extract` on each OCR raster, with the update check, model downloads and VLM disabled. It uses models installed locally. Page OCR runs serially in threaded mode while the plugin temporarily sets offline environment variables. OCRmyPDF's usual worker processes can run in parallel.

## Paperless-ngx

Install the plugin and its dependencies **inside the document worker's Python environment**. For containers, put the install in a derived worker image. Make Hebrew Tesseract data available there too. Set these [Paperless OCR options](https://docs.paperless-ngx.com/configuration/#PAPERLESS_OCR_USER_ARGS) and restart the workers. For example, in Compose use

```yaml
environment:
  PAPERLESS_OCR_LANGUAGE: heb
  PAPERLESS_OCR_LANGUAGES: heb
  PAPERLESS_OCR_USER_ARGS: '{"plugins":["ocrmypdf_heocr"]}'
```

The plural setting installs extra language data in the official Docker image. The singular setting chooses recognition language. Merge the plugin list into any existing JSON options. Paperless decides which pages get OCR. Existing searchable pages can be skipped.

## Text and coordinates

The engine writes hOCR and a plain text sidecar in logical order. Hebrew runs go right to left on the page. Embedded numbers and Latin runs retain their internal order. Line boxes are scaled to the OCR raster and word positions are estimated from Unicode bidirectional layout within each line. Table cells without individual coordinates share a row band. Selection highlights are approximate, especially in proportional type. OCRmyPDF renders the invisible text over the original scan. Extraction tools can differ in punctuation spacing, bidirectional control characters and reading order on complex layouts.

Check the OCRmyPDF log for unread-region warnings. A failed recognition call or text without usable coordinates stops conversion.

## Validation

From this directory after installation, run the offline tests with `python -m unittest discover -s tests -v`. They generate synthetic fixtures and need no OCR executable.

For a manual end-to-end check, download the original PDF of [Israel Chaim Tawiow's public-domain השורר בביתו (1900)](https://commons.wikimedia.org/wiki/File:ישראל_חיים_טביוב._השורר_בביתו._1900.pdf) as `book.pdf` (SHA-256 `ac3a81354a53249e90fa1025e51c5c8d3f956e0befc9ca798ef0344c7c1c9c4f`). Install Poppler's `pdftotext` and run

```sh
python tests/check_scan.py /path/to/book.pdf
```

The check extracts PDF pages 8–9 in file order, verifies the input has no text, runs the CLI, checks the Creator and searches for a Hebrew phrase on each page. It compares every Hebrew, Latin and numeric token from `pdftotext` with the corresponding sidecar sequence, ignoring marks, punctuation and directional controls. This tests text-layer order. OCR accuracy and the two phrase matches can vary with installed models.

The plugin code is Apache-2.0. OCRmyPDF, fpdf2, external programs and the optional Poppler validation tool retain their respective licences. They are separate from the core HeOCR installation.
