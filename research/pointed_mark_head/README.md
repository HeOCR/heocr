# Per-letter niqqud mark head for the pointed line reader (research arm)

The pointed reader (v1.1) writes niqqud as flat CTC symbols: a mark competes with blank and with the letters for a frame.
On the real DEV panels its niqqud errors are mostly dropped marks (Bible phone photos: mark recall .82, dagesh recall
.65, precision .97). This arm keeps the reader's letters exactly as its CTC path writes them and replaces its marks:

- **Letters.** The reader's greedy path with every mark frame counted as blank. A blank still parts two equal letters, so
  the letters, and so letters CER, are exactly the flat reader's.
- **Windows.** Each non-mark symbol looks at the frames from the end of the previous symbol to two frames past its own
  run, at most 24 frames. In a CTC target (visual order) a letter's marks come before it, so they fall in this window.
- **Head** (`src/heocr/ocr/mark_head.py`, numpy only, about 0.15–0.6 M parameters). Frame features are the reader's
  trunk (its encoder output) and its own blank/mark log-probabilities. The head uses attention pooling over the window,
  with frame-offset embeddings, plus a max pool; then a symbol embedding and, in the `ctx2` variant, two small
  transformer layers across the line. It outputs five classifiers per letter: dagesh (yes/no), vowel (13 classes,
  including none), shin/sin dot (none/shin/sin, used only on ש), rafe, meteg.
- **No invented marks as a threshold.** A mark is written only when its probability clears a threshold (default .5 for
  each kind), and illegal classes are masked: no vowel on ם ן ף ץ, only sheva/qamats on ך, no dagesh in ח ע. Partial
  pointing needs nothing special: a bare letter is the class "none".
- **Decoder-only fallback.** `legal_marks=True` keeps the flat reader's marks, but at most one of each kind on a letter
  and only where Hebrew allows them (dropped mark frames become blank).

## Training (`train.py`, `job.sh`)

The reader is frozen. Per training line (and per degraded copy: downscale, blur, JPEG, contrast), the trainer:
1. runs the reader once, exposing its trunk as a second output;
2. builds the head's inputs exactly as inference does;
3. takes targets from the label by matching the decoded symbols to the label's symbols (difflib on the visual strings).
   Unmatched symbols carry no loss, and lines that match under half their letters are skipped.

Rows (TRAIN only, all checked before launch with the protected-works registry, the PDF-D reservations, the partial-pointing
rule and the TEST/DEV work screens):
- the pointed reader v1.1's own two training stages' screened rows: real Bible photos, printed liturgy, modern pointed
  print and synthetic modern pointed lines;
- the print mix's pointed lane;
- 14,000 real unpointed print lines (scans, phone captures, literary print), so that "none" is learned where no mark is
  printed.

No DEV or TEST panel is on the training machine. Selection between variants and thresholds is on DEV only.

The pod copy of `mark_head.py` is byte-identical to the package module for the functions the trainer uses
(`head_inputs`, `forward`, `choose`); the trainer checks that the numpy forward pass matches torch (max abs < 2e-3) and
that the head loads through `MarkHead`.

## Inference

```python
from heocr.ocr.crnn import CrnnReader
from heocr.ocr.mark_head import MarkHead

head = MarkHead("markhead-ctx2.npz", HEAD_SHA256)                 # thresholds=... to trade recall for precision
reader = CrnnReader("reader-with-trunk.onnx", READER_SHA256, convention="biblical", mark_head=head)
```

The reader file is the pointed reader with its trunk exposed as a second output (metadata `heocr.crnn.trunk_output`).
Its weights are unchanged, so its logits and letters are the reader's own.

## DEV (selection only)

`devread.py` reads the two registered pointed DEV panels with one arm. `metrics.py` scores letters and marks separately:
letters CER, mark precision and recall on aligned letters by kind, and marks invented on letters the reference leaves
bare. Deltas are against v1.1, with a 95% paired page bootstrap. Results are in the PR.
