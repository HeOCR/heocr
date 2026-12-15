- **Optional dense numerical grid reader.** With local TableFormer configured, pass
  `ocr_numeric_grid=True` or `--ocr-numeric-grid` to infer a printed sheet's rows and
  columns from number positions. Weak evidence keeps the normal TableFormer path.
  Single-cell headers and implicit blank rows still need review.
