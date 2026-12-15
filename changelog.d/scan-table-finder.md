- **Tables on scans with an open frame or partial rules (on by default with OCR; `--no-ocr-scan-tables` turns it off).** A small detector that
  comes with heocr (`scan_tables.onnx`, heocr-scan-table-detector v1.3, 258 kB, int8, Apache-2.0) finds each table on
  a scanned page, also where the search for ruled grids finds none or only the inner cells of an open frame. Its
  grid is made from the page's OCR words: columns from vertical rules or from the gaps between words, rows from
  horizontal rules and from the gaps between lines. The tables are flagged `scan_table_detected`, carry
  `checks.scan_table.score`, and their cells have boxes, so `--join-tables` joins a table that goes on over the next
  page by its columns. Where heocr's rules join nothing, the detector's link head joins two such tables at the foot
  of one page and the head of the next when it is sure (`basis: scan_link`, `checks.scan_table.link_logit`).
  Pages are flagged `scan_tables_found`, or `scan_tables_unavailable` when the model file is missing. On scanned pages
  where the detector finds a table, default output changes: such tables now come out as tables, and the record's
  `options.ocr.scan_tables` is true. Changelog entries now go in `changelog.d/` fragments (`scripts/collect_changelog.py`).
