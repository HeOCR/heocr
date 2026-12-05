# Reading order v1: training and export

The order network in `heocr/models_data/order.onnx` and the code it was made with. heocr uses it through `heocr.ocr.ordernet`.

## What the network sees and says

A page as pieces: Tesseract's lines, cut where a space runs on as white in the lines around (a gutter between columns), or a
text layer's words put together the same way. Each piece is a box and thirteen numbers about its text (`textf` in
`pagenet.py`): no words. For every two pieces the network says which is read first and which follows directly; `decode` takes
the order that agrees best with all of that. Pair features (`pairs`) go into the attention as a bias, so every piece sees the
whole page at once.

## Data

- `netdata2.py OUT FOLDER…` turns page readings into pieces with their true order. A reading is one JSON per page image:
  `objects` (`[rank, box]` of each text object, rank = its place in the document's own order) and `lines` (Tesseract's
  lines with words and boxes), as heocr's Tesseract reader gives them.
- `fixorder.py`: a line over (nearly) the whole text width divides a page; what is above it comes first. Documents' own order
  puts footnotes at their mark, and some tables at the end.
- `dropltr.py`: Hebrew pages whose tables run from left to right in the document's own order are left out.
- The order of real documents comes from their own structure (tagged PDFs, Word); generated pages from an HTML renderer. The
  split is by publisher. Pages kept apart for testing never go into training.

## Training and export

`pagenet.py OUT STEPS TEST.pk2 TRAIN.pk2…` trains on one GPU (settings by environment: `D`, `K`, `AUG`, `HAUG`, `LDROP`,
`SAME_H`, `DROP`, `WD`, `LR`, `GEN`). Version 1: `D=192 K=6 AUG=1.5 HAUG=.15 LDROP=.12 SAME_H=.08 DROP=.12 WD=.05 LR=1.2e-3
GEN=.6`, 24,000 steps, no text model. `export.py MODEL OUT.onnx` writes the ONNX file and its 8-bit version and checks both
against PyTorch on pages given by `CHECK_PAGES`. `nextline_train.py` trains the optional text part (DictaBERT as teacher, small
character models as students) that version 1 does not use.
