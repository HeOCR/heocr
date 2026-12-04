# Official Hebrew print reading order

This development set pairs source URLs and PDF SHA-256 digests with annotated page orders. Its sources are the Israeli Ministry of Justice's *Sefer HaHukkim* and *Kovetz HaTakanot*, and the Knesset's official plenary proceedings. Statutes, regulations and Knesset protocols are excluded from copyright under §6 of Israel's Copyright Act 2007. See the Official Gazette's pages on [gov.il](https://www.gov.il/), the [Knesset archive](https://main.knesset.gov.il/About/Departments/pages/archivecollections.aspx) and the [statute at WIPO](https://www.wipo.int/wipolex/en/legislation/details/5016).

The set retains 77 pages from 28 documents. The open and closed manifests contain whole, distinct booklets or proceedings. We fixed the document assignment before acquiring the open PDFs. We screened sources by identity and address before acquisition and by PDF digest before opening them, against the project's list of test pages. The Gazette PDF layers are born digital. The Knesset archive PDFs are scanned pages with archive OCR layers. The repository contains addresses and reference data only.

The block boxes use PDF points with a top-left origin. The block texts come from the embedded text layer. Page inspection establishes the order. A shared title precedes its columns, and columns run right to left. A right-margin note comes before the paragraph it labels, and a left-margin note follows its paragraph. Spanning section headings start fresh flows beneath them. Table rows proceed top to bottom with right-to-left cells where available. Footnotes follow the body, and the page number follows the running imprint. A source layer can omit visible text, combine table cells, or misplace mixed-direction punctuation. These limitations affect absolute character error.

## Reference audit

| Half | Retained layouts | Retained controls | Dropped for interleaved text | Spaces restored | Pages with restored spaces | Pages marked for unresolved gaps | OCR-layer pages, order only |
|---|---:|---:|---:|---:|---:|---:|---:|
| Open | 25 | 14 | 2 | 201 | 35 | 34 | 9 |
| Closed | 23 | 15 | 3 | 260 | 34 | 33 | 9 |

The open exclusions are *Sefer HaHukkim* 3538, PDF pages 7 and 13. Each rendered page shows one copy. In the PDF stream, long spans recur and the reference mixes their fragments. The same repeat check excluded three closed pages, including two excluded in the previous oracle. It flags large recurrence in the source stream that is absent from the interleaved reference. The closed audit ran by script and emitted aggregate counts only. Both truth files record the exclusion reason in `excluded`.

We restored gaps when PDFium's glyph-derived words matched an exact sequence in the same annotated block. The audit inserts spaces alone. It leaves letter order and block boxes intact. Open date and regulation references had enough glyph evidence for all reported number-word joins. `unresolved_word_gaps` records reported join patterns that remain and breaks with too little matching context. Character scores can still include spacing errors on these pages.

The Knesset pages have a page-size scan image behind a Times New Roman text layer, with DPMS creator and PDFlib producer metadata. The visible open scans confirm errors in that layer. `ocr_text_layer` keeps each annotated box and order available to the adjacent-block scorer and excludes its text from both character scores. The scorer reports the count of rasters with eligible text separately.

To reproduce the audit, start from the original references at `fae73ec1ad15a765972d0fa64798bb7671fd1cb2`. Verify the same source digests. The program writes refreshed truth files and prints counts for each half.

    python scripts/official_layout_audit.py --fixtures /path/to/original/official_layout \
      --pdfs /path/to/reviewed-pdfs --out /temporary/refreshed

### Left-margin notes

The glyph boxes exposed fused note and body text on six open pages. On the seventh, a separate note precedes its paragraph in the reference. The same script found four fused pages in the closed half and emitted aggregate counts only. Some fused boxes also cover a line of the next body block. We flagged these references as `unreliable_left_note_order` and keep them available for output comparisons. They contribute to neither order nor character scores because the original text and box boundaries need review together.

| Half | Left-note pages flagged | Pages eligible for order |
|---|---:|---:|
| Open | 7 | 32 |
| Closed | 4 | 34 |

To reproduce this check, run the audit on the retained references with `--left-note-order` and the same verified source PDFs.

## Scoring

Use the source URLs to fetch the reviewed PDF versions into a temporary directory as the document ID followed by .pdf. Keep the closed documents uninspected during development. The scorer verifies each PDF digest and uses the pinned default modern OCR model. It runs the same ordered character, unordered character and neighbouring-box scores as the magazine fixture.

    PYTHONPATH=/path/to/heocr/src python scripts/official_layout_study.py \
      --manifest tests/synth/official_layout/open-sources.json \
      --truth tests/synth/official_layout/open-truth.json \
      --pdfs /path/to/reviewed-pdfs --split open --jobs 1 > /temporary/open.jsonl

    python scripts/official_layout_study.py --summary /temporary/open.jsonl
    python scripts/official_layout_study.py --compare /temporary/before.jsonl /temporary/after.jsonl

Each page runs at 150 and 300 dpi with native and gently blurred lower-contrast renderings. On the Knesset pages, the native rendering retains the archival scan. Use the same versions of Python, PDFium, Pillow and Tesseract for both arms. The full study requires RapidFuzz and runs outside CI.
