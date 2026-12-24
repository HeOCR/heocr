- **Rows and columns that ran together in scanned tables come apart.** A small network (PaddlePaddle's SLANet_plus,
  Apache-2.0, a 7.8 MB download on the first table it is needed for) looks again at the largest table of a scanned or
  photographed page, when heocr made its grid from ruling lines or found it with the scan-table detector. Its rows, columns
  and merged cells are taken only when it sees more rows or columns than heocr did, and fewer of neither; the words are moved into
  them, and heocr's usual number checks then read the new cells. Such tables have the flag
  `table_grid_second_look`. Pages without a table never get one this way, and dense number sheets are left alone. Offline,
  tables keep heocr's own grid and the document has the flag `table_grid_unavailable`. `--no-ocr-table-grid` (Python: `ocr_table_grid=False`) turns it off.
