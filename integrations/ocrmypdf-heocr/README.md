# ocrmypdf-heocr

Make a Hebrew scan searchable with the local CPU readers in [HeOCR](https://github.com/HeOCR/heocr). This optional package provides an [OCRmyPDF engine plugin](https://ocrmypdf.readthedocs.io/en/latest/plugins.html). It has no effect unless loaded explicitly.

## Install and run

Use Python 3.11 or newer. Install [OCRmyPDF's system prerequisites](https://ocrmypdf.readthedocs.io/en/latest/installation.html) including Tesseract with Hebrew language data and the orientation data for rotation. In the Python environment that runs OCRmyPDF, install the plugin and run it on a scan.

```sh
python -m pip install ocrmypdf-heocr
ocrmypdf --plugin ocrmypdf_heocr -l heb in.pdf out.pdf
```

Use `--sidecar out.txt` for a UTF-8 transcript. Add `--skip-text` for mixed scanned and searchable documents. Use `--rotate-pages` or `--deskew` for crooked scans. OCRmyPDF handles these operations with its Tesseract helpers before recognition.

The plugin targets OCRmyPDF 17.12 and later in the 17.x series. Choose `heb` alone and keep the automatic OCR engine. Other language selections (including `heb+eng`) and explicit engine selections leave engine choice to OCRmyPDF. The output PDF's Creator field includes `HeOCR` when this engine ran. Keep the default fpdf2 renderer. The Tesseract-only sandwich renderer is unsupported.

Each OCR page runs in a child process with the update check, model downloads and VLM disabled. OCRmyPDF can run pages concurrently even in threaded mode. The child reads local weights, including those under `HEOCR_MODELS` or `XDG_CACHE_HOME`. Process startup counts toward `--tesseract-timeout` (180 seconds by default). Zero skips recognition. A timed-out page keeps its image and gets `[skipped page]` in the sidecar.

## Paperless-ngx

From the root of a [HeOCR checkout](https://github.com/HeOCR/heocr), start a local [Paperless-ngx 3.6.2 stack](https://github.com/HeOCR/heocr/blob/main/integrations/ocrmypdf-heocr/paperless/compose.yaml) with Docker Compose v2. Generate the secret once and keep it with the deployment.

```sh
cd integrations/ocrmypdf-heocr/paperless
(umask 077; set -C; printf 'PAPERLESS_SECRET_KEY=%s\n' "$(openssl rand -hex 48)" > .env)
docker compose up -d --build
# Once the web service is ready
docker compose exec webserver python manage.py createsuperuser
```

Sign in at [localhost:8000](http://localhost:8000) and upload an image-only Hebrew PDF. Paperless can skip pages with existing text. The worker selects `PAPERLESS_OCR_LANGUAGE=heb` and passes `{"plugins":["ocrmypdf_heocr"]}` through [`PAPERLESS_OCR_USER_ARGS`](https://docs.paperless-ngx.com/configuration/#PAPERLESS_OCR_USER_ARGS). The image installs Hebrew data and uses `OCRMYPDF_HEOCR_PYTHON` to run each page in a separate Python environment, keeping Paperless's barcode library intact. The first build compiles a dependency and can take several minutes.

To reproduce the search check, use `book.pdf` from [Validation](#validation) and Poppler. Run `pdfseparate -f 8 -l 9 book.pdf 'p%d.pdf'` and `pdfunite p8.pdf p9.pdf scan.pdf`. Upload `scan.pdf`, then search separately for `כחפצך` and `מבין` after processing. Both should find the same document. The archived PDF's Creator should include `HeOCR`.

Run `docker compose down` to stop. The database, documents and index persist in named volumes.

## Text and coordinates

The engine writes hOCR and a plain text sidecar in logical order. Hebrew runs go right to left on the page. Embedded numbers and Latin runs retain their internal order. Line boxes are scaled to the OCR raster and word positions are estimated from Unicode bidirectional layout within each line. Table cells without individual coordinates share a row band. Selection highlights are approximate, especially in proportional type. OCRmyPDF renders the invisible text over the original scan. Extraction tools can differ in punctuation spacing, bidirectional control characters and reading order on complex layouts.

Check the OCRmyPDF log for unread-region warnings. A failed recognition call or text without usable coordinates stops conversion.

## Validation

After installation, from the [integration source directory](https://github.com/HeOCR/heocr/tree/main/integrations/ocrmypdf-heocr), run the offline tests with `python -m unittest discover -s tests -v`. They generate synthetic fixtures and need no OCR executable.

For a manual end-to-end check, download the original PDF of [Israel Chaim Tawiow's public-domain השורר בביתו (1900)](https://commons.wikimedia.org/wiki/File:ישראל_חיים_טביוב._השורר_בביתו._1900.pdf) as `book.pdf` (SHA-256 `ac3a81354a53249e90fa1025e51c5c8d3f956e0befc9ca798ef0344c7c1c9c4f`). Install Poppler's `pdftotext` and run

```sh
python tests/check_scan.py /path/to/book.pdf
```

The check extracts PDF pages 8–9 in file order, verifies the input has no text, runs the CLI, checks the Creator and searches for a Hebrew phrase on each page. It compares every Hebrew, Latin and numeric token from `pdftotext` with the corresponding sidecar sequence, ignoring marks, punctuation and directional controls. This tests text-layer order. OCR accuracy and the two phrase matches can vary with installed models.

The plugin code is Apache-2.0. OCRmyPDF, fpdf2, external programs and the optional Poppler validation tool retain their respective licences. They are separate from the core HeOCR installation.
