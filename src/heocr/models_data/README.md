`orient-v1.onnx` is in the repository and in every install, GitHub included: HeOCR's own classifier of
lines that stand or are upside down (`heocr/ocr/wayup.py`, which pins its sha256), Apache-2.0 like heocr.
Notice: `NOTICE.orient-v1`. It is not fetched at build time.

`scan_tables.onnx` is in the repository and in every install too: HeOCR's own detector of tables on scanned pages
(heocr-scan-table-detector v1.3, 258 kB, int8), which OCR uses unless `--no-ocr-scan-tables` is given (`heocr/pdf/scantables.py`, which
pins its sha256), Apache-2.0 like heocr. Notice: `NOTICE.scan_tables`. Without it the option does nothing and the
page is flagged `scan_tables_unavailable`.

`heocr_line_router.onnx` is in the repository and in every install as well: HeOCR's own line router v1 (186 kB), which names crops
that are one line of handwriting (`heocr/ocr/line_router.py`, which pins its sha256), Apache-2.0 like heocr. Notice:
`NOTICE.heocr_line_router`. Without it nothing changes: the router has no opinion.

The release wheel also includes `numeric_lattice.json`, HeOCR's three linear classifiers for dense
numeric tables (Apache-2.0, see `NOTICE.numeric_lattice`). The release build verifies its size
and SHA-256. A checkout without a valid local copy can fetch just this file from the pinned
[table companion](https://huggingface.co/HeOCR/heocr-table-models) on the first supported grid.
With `HF_HUB_OFFLINE=1`, a time limit or a failed download, the simple grid and grammar remain
available and the page reports `ocr_numeric_lattice_unavailable`.

The separate [modern table cell reader](https://huggingface.co/HeOCR/heocr-reader-table) is
downloaded into the user cache on the first eligible table. It adds no weight to the wheel.
Use `HF_HUB_OFFLINE=1` to prevent this download or prefetch with
`heocr --download-model heocr-reader-table-v1.2`. A time limit disables automatic downloads.

The handwriting line reader before v1.7 (v1.2 of heocr-reader-handwriting) is downloaded the same way on the first line
taken to handwriting, as a second opinion on it; its decoder priors are here
(`heocr_lines_handwriting_v1_2.priors.json.gz`, built from texts of HeOCR's training lines, licence and notice as for
v1.7). Prefetch it with `heocr --download-model heocr-reader-handwriting-v1.2`. Without it every line taken to
handwriting is marked `handwriting_line_unsure` and the document is flagged `handwriting_check_unavailable`.

The release wheel bundles nine more files here. The release build fetches them by their
pinned revision (`scripts/fetch_models.py`), checks their size and sha256 against `heocr/models.py`, and
the repository does not hold them. A GitHub install has none of them.

- `heocr_modern_measured.traineddata`: the default recognizer for Hebrew OCR (HeOCR modern MEASURED, a
  Tesseract model). Licence: `LICENSE.heocr_modern_measured`. Notice: `NOTICE.heocr_modern_measured`.
- `heocr_phist_measured.traineddata`, `heocr_literature.traineddata` and `heocr_pointed.traineddata`: the
  recognizers of old print (heocr-tess-oldprint v1.2), modern literature (heocr-tess-literature v1.1) and pointed
  print (heocr-tess-pointed v1.0), HeOCR's own Tesseract models, which the routes choose for those kinds of page.
  Licences: `LICENSE.heocr_phist_measured`, `LICENSE.heocr_literature`, `LICENSE.heocr_pointed`. Notices:
  `NOTICE.heocr_phist_measured`, `NOTICE.heocr_literature`, `NOTICE.heocr_pointed`.
- `ppocrv5_mobile_det.onnx`: the text detector that reads photographed pages piece by piece, PaddlePaddle's
  PP-OCRv5_mobile_det in its own ONNX release. Licence: `LICENSE.ppocrv5_mobile_det`. Notice:
  `NOTICE.ppocrv5_mobile_det`.
- `uvdoc_flat_int8.onnx`: the network that tells how a photographed sheet lies, so that it can be made flat:
  UVDoc with its weights packed as int8. Licence (MIT): `LICENSE.uvdoc_flat_int8`. Notice:
  `NOTICE.uvdoc_flat_int8`.
- `heocr_lines_modern.onnx`: the line reader of scans, HeOCR's own. Licence: `LICENSE.heocr_lines_modern`.
  Notice: `NOTICE.heocr_lines_modern`. Credits for the texts of its training sheets:
  `CREDITS.heocr_lines_modern.txt`.
- `heocr_lines_handwriting.onnx`: the handwriting line reader, HeOCR's own (heocr-reader-handwriting v1.7), with its
  alphabet and decoder priors, which are in the repository (`heocr_lines_handwriting.alphabet.json`,
  `heocr_lines_handwriting.priors.json.gz`). The decoder files belong to this reader:
  its character model and word prior were built from texts of HeOCR's training lines. Licence of all three files:
  `LICENSE.heocr_lines_handwriting`. Notice: `NOTICE.heocr_lines_handwriting`.
- `heocr_lines_print.onnx`: the line reader of old, pointed and literary print, HeOCR's own (heocr-reader-print v1.1,
  an int8 copy of v1.0). Licence: `LICENSE.heocr_lines_print`. Notice: `NOTICE.heocr_lines_print`. Credits for the
  texts of its training sheets: `CREDITS.heocr_lines_print.txt`.

The cache (`$HEOCR_MODELS`, or the user's cache folder) is looked at first, then these files; the sha256
of each is checked, and a wrong file in the cache does not hide a good one here.

When the default recognizer is missing (an install without the file), heocr falls back to stock
Tesseract and records `routed_model_unavailable` (or `bundled_model_unavailable` when the model was
asked for by name). Without the detector, photos are read the old way and the document is flagged
`photo_detector_unavailable`. Without the flattener, photos are read as the sheet lies and the document is
flagged `sheet_flattener_unavailable`. Without the line reader, Tesseract reads scans alone and the document is
flagged `line_reader_unavailable`. Without the line reader of old print, the modern one reads old print in its place, Tesseract
reads literary and pointed print alone, and the document is flagged `print_line_reader_unavailable`. Without the handwriting reader, one-line images keep their print reading and the document is flagged
`handwriting_reader_unavailable`.

These notices document models that are not in the wheel. They are optional downloads
(`heocr --download-model NAME`), pinned in `heocr/models.py`:

- `heocr_modern_v1.traineddata`: modern and office print. Notice: `NOTICE.heocr_modern_v1`.
- `heocr_oldprint_v1.traineddata`: old and rabbinic print. Notices: `NOTICE.heocr_oldprint_v1`, and
  `NOTICE.heocr_oldprint_v1.r7`, since it continues R7.

Rivok Full and Lite v2.0 int8 are optional downloads from Rivok Labs. See their
[component model card](MODEL_CARD.heb_rivok.md),
[licence](LICENSE.heb_rivok) and [notice](NOTICE.heb_rivok).

The four measured models used by `--ocr-model auto` are all bundled, so `auto` needs no download;
`heocr --download-model auto` still fetches them into the cache. Their immutable revisions, SHA-256 pins, DOIs
and Apache-2.0 licence are in `heocr/models.py`. The Hugging Face releases
include each model's licence and notices.
