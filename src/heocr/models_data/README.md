`orient-v1.onnx` is in the repository and in every install, GitHub included: HeOCR's own classifier of
lines that stand or are upside down (`heocr/ocr/wayup.py`, which pins its sha256), Apache-2.0 like heocr.
Notice: `NOTICE.orient-v1`. It is not fetched at build time.

Since 0.4.15 the bundled model files are not here but in five companion packages on PyPI, which heocr requires
at exact versions (`heocr.models.COMPANIONS`; `pip install heocr` installs them): `heocr-models-modern`,
`heocr-models-print`, `heocr-models-pointed`, `heocr-models-photo` and `heocr-models-handwriting`. The release build
fetches the files by their pinned revision (`scripts/fetch_models.py`), checks their size and sha256 against
`heocr/models.py`, and stages each with its licence, notice and credits in `companions/<package>/`; the repository does
not hold them. The licences and notices stay here too, the source of the companions' copies, and ship with heocr.

- `heocr_modern_measured.traineddata`: the default recognizer for Hebrew OCR (HeOCR modern MEASURED, a
  Tesseract model). Licence: `LICENSE.heocr_modern_measured`. Notice: `NOTICE.heocr_modern_measured`.
- `heocr_phist_measured.traineddata`, `heocr_literature.traineddata` and `heocr_pointed.traineddata`: the
  recognizers of old print (heocr-tess-oldprint v1.1), modern literature (heocr-tess-literature v1.0) and pointed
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
- `heocr_lines_handwriting.onnx`: the handwriting line reader, HeOCR's own (heocr-reader-handwriting v1.2), with its
  alphabet and decoder priors, which are in the repository (`heocr_lines_handwriting.alphabet.json`,
  `heocr_lines_handwriting.priors.json.gz`). Licence: `LICENSE.heocr_lines_handwriting`. Notice:
  `NOTICE.heocr_lines_handwriting`.
- `heocr_lines_print.onnx`: the line reader of old, pointed and literary print, HeOCR's own (heocr-reader-print v1.1,
  an int8 copy of v1.0). Licence: `LICENSE.heocr_lines_print`. Notice: `NOTICE.heocr_lines_print`. Credits for the
  texts of its training sheets: `CREDITS.heocr_lines_print.txt`.
- `heocr_lines_pointed.onnx`: the line reader of pointed print, HeOCR's own (heocr-reader-pointed v1.0, which continues
  heocr-reader-print v1.1; in `heocr-models-pointed` with the print reader's notice and credits). Licence:
  `LICENSE.heocr_lines_pointed`. Notice: `NOTICE.heocr_lines_pointed`.

heocr looks for each file in its companion package first, then here, then in the cache (`$HEOCR_MODELS`, or the
user's cache folder); the sha256 of each is checked, and a wrong file in one place does not hide a good one in another.

When the default recognizer is missing (an install without the file), heocr falls back to stock
Tesseract and records `routed_model_unavailable` (or `bundled_model_unavailable` when the model was
asked for by name). Without the detector, photos are read the old way and the document is flagged
`photo_detector_unavailable`. Without the flattener, photos are read as the sheet lies and the document is
flagged `sheet_flattener_unavailable`. Without the line reader, Tesseract reads scans alone and the document is
flagged `line_reader_unavailable`. Without the line reader of old print, the modern one reads old print in its place, Tesseract
reads literary and pointed print alone, and the document is flagged `print_line_reader_unavailable`. Without the line
reader of pointed print, the print reader reads pointed print and the document is flagged `pointed_line_reader_unavailable`. Without the handwriting reader, one-line images keep their print reading and the document is flagged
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
