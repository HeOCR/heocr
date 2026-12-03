# Official Hebrew print reading order

This development set pairs source URLs and PDF SHA-256 digests with annotated page orders. Its sources are the Israeli Ministry of Justice's *Sefer HaHukkim* and *Kovetz HaTakanot*, and the Knesset's official plenary proceedings. Statutes, regulations and Knesset protocols are excluded from copyright under §6 of Israel's Copyright Act 2007. See the [Gazette catalogue](https://www.gov.il/he/departments/official_gazette/govil-landing-page), the [Knesset archive](https://main.knesset.gov.il/About/Departments/pages/archivecollections.aspx) and the [statute at WIPO](https://www.wipo.int/wipolex/en/legislation/details/5016).

The set has 82 pages from 28 documents. Each half has 25 layout pages and 16 controls. The open and closed manifests contain whole, distinct booklets or proceedings. We fixed the document assignment before acquiring the open PDFs. We screened sources by identity and address before acquisition and by PDF digest before opening them, using the reservation check and pinned decontamination gate from [heocr-ops #992](https://github.com/HeOCR/heocr-ops/pull/992). The Gazette PDF layers are born digital. The Knesset archive PDFs are scans with existing text layers. The repository contains addresses and reference data only.

The block boxes use PDF points with a top-left origin. The block texts come from the embedded text layer. Page inspection establishes the order. A shared title precedes its columns, and columns run right to left. A margin heading precedes the clause it labels. Spanning section headings start fresh flows beneath them. Table rows proceed top to bottom with right-to-left cells where available. Footnotes follow the body, and the page number follows the running imprint. Where a PDF layer omits visible text or combines multiple cells, the reference can carry that limitation. The layer also contains some duplicated text and mixed-direction punctuation artifacts. These affect absolute character error on every arm.

Use the source URLs to fetch the reviewed PDF versions into a temporary directory as the document ID followed by .pdf. Keep the closed documents uninspected during development. The scorer verifies each PDF digest and uses the pinned default modern OCR model. It runs the same ordered character, unordered character and neighbouring-box scores as the magazine fixture.

    PYTHONPATH=/path/to/heocr/src python scripts/official_layout_study.py \
      --manifest tests/synth/official_layout/open-sources.json \
      --truth tests/synth/official_layout/open-truth.json \
      --pdfs /path/to/reviewed-pdfs --split open --workers 4 > /temporary/open.jsonl

    python scripts/official_layout_study.py --summary /temporary/open.jsonl
    python scripts/official_layout_study.py --compare /temporary/before.jsonl /temporary/after.jsonl

Each page runs at 150 and 300 dpi with native and gently blurred lower-contrast renderings. On the Knesset pages, the native rendering retains the archival scan. Use the same versions of Python, PDFium, Pillow and Tesseract for both arms. The full study requires RapidFuzz and runs outside CI.

## Plain Tesseract comparisons

For the two plain arms, pass the pinned `heocr_modern_measured.traineddata`
or [Rivok Full](https://huggingface.co/Rivok/tesseract-heb-rivok) as
`--plain-model /path/to/model.traineddata`. The runner uses raw Tesseract
text and TSV line order at PSM 3 and OEM 1. It runs the same rendering and
scoring path for all arms. Use the same Tesseract executable and verify the
traineddata SHA-256 before running.

    python scripts/official_layout_compare.py main.jsonl branch.jsonl plain.jsonl rivok.jsonl

Each cell shows ordered character error, unordered character error and the
share of adjacent reference blocks in order. The comparison verifies each raster hash. The archived
Knesset scans retain their original scan medium in both render variants.
The Gazette split keeps its digital and simulated-scan renders separate.
The corpus has prose with tables and table pages. The reference labels
contain no confirmed tables between prose columns or side-by-side notices.

Use `--audit` on the comparison command to list individual regressions
against plain Tesseract with HeOCR's model. That report includes edit and
adjacency deltas, agreement with main, and reading-order flags.
