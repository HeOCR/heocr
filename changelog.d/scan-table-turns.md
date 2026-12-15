- **Optional quarter-turn checks for numeric scans.** Pass `ocr_table_turns=True` or
  `--ocr-table-turns` to compare glyph projections and four OCR readings of a dense patch
  before table detection. A clear numeric win turns the page for reading and keeps output
  boxes in the original page coordinates. This adds up to four OCR calls per scan and is off by default.
