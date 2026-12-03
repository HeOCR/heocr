# Visual print routing development

This draft adds a pixel-only opt-in. It does not enable a default or ship weights.
The bundled up/down model is an Apache-2.0 ONNX model, 255,131 bytes. Its
inference uses a hash check and one CPU thread. The new classifier uses the same
local deployment pattern with a 3 MB cap, three classes, and no text reader in
the preflight.

```sh
heocr scan.pdf --ocr-print-classifier /path/to/print-kind-v1.onnx \
    --ocr-print-classifier-sha256 <trusted-sha256>
```

Sample up to five spaced pages before OCR starts. Find disjoint strips of
three or four lines from ink density and column gutters. Locate lines on a
thumbnail, extract pixels from the original, and scale each detected line to
48 pixels high while preserving its aspect ratio. Normalize darkness against
the paper in each strip. Every sampled page needs at least three strips.
For a one-page document, all strips must agree at 0.95 or above. Across several
pages, at least four fifths of all strips must vote for the same model at 0.80
or above, and at least four fifths of sampled pages must have a two-thirds
majority for that model with at least three confident votes. The ordinary reader handles
weak, sparse, mixed and unavailable evidence. The two specialist choices are
pointed and old print. Unpointed modern literature remains with the ordinary
reader. The route and evidence counts are recorded without paths or text.
Native PDF text is still read by the normal PDF pipeline.

If a later release enables automatic routing, one option is to keep specialist
downloads explicit and let extraction run offline. If a selected specialist is
missing, read with the installed default and give the user one message naming
the missing model and its download command. The draft already records
`specialist_unavailable` in the document. The pinned pointed model is 24.62 MB
and the old-print model is 24.58 MB, about 49.2 MB together.

## Data and training

- Start from the pinned public Hebrew Print Line Pairs index at
  `70ebb7114c3513e162559a674485cc0a0a12b5`. Only read the identity columns
  for preflight. Use the locally approved exclusion gate for candidate books,
  leaf numbers and image hashes. Reject a training page that touches a whole
  study book or known study work. Screen newly acquired bytes before decoding.
- The frozen [first-round roster](../auto_study/FIRST-ROUND-roster.json) contains
  all 95 public phone photos. Keep those photos and the other study sources
  out of training. Use other gazette issues and invented modern documents.
- Source leaves carry the line-pair dataset's public-domain-in-Israel scan
  label. Statutes use Copyright Act section 6. Invented text is CC0.
  For rendering use the OFL fonts named in `imagined.py` from hocrsyngen
  `0d19defda988c691284fde40d52fac85c3da7404`.
- `prepare.py` builds the real crop archive from gated assets and pins.
  `train.py` draws the invented strips with the same line packing. Each
  class has 10,000 views of real scans and 10,000 views of invented strips by
  default. Real views sample source groups uniformly within each class.
  These are 60,000 augmented views of a smaller set of source strips.
  Paper color and lighting vary across classes, alongside hard downsampling,
  blur, tilt and half turns. ONNX Runtime checks the export against PyTorch.
- Stage the real crop archive in the authorized public scan root.
  On the pod, `job.sh` fetches the pinned synthetic fonts, trains, and
  writes the model archive for private detached collection. Keep raw media,
  reference text, gate outputs, crops and model artifacts outside this repository.

## Study

The [expanded specialist roster](EXPANDED-roster.json) replaces the 81 original
specialist pages with 80 pointed and 80 old-print pages. Each half has seven
pointed volumes and six old-print volumes. Old print includes rabbinic
commentary, historical press and prayer books. The original ordinary and
unpointed-literature controls stay in their original halves. The [training
sources](TRAINING-sources.json) identify the separately gated real input leaves.

`study.py` takes one half at a time with an explicit model digest. It groups
the approved pages by physical document and reports document choices and
preflight time. Run A first, freeze the classifier and threshold, then open B.
Run all 30 invented mixed-print pages with the same digest. Hits on
ordinary documents, including mixed examples, count as unwanted switches.

`score_known.py` compares the chosen reader, the fixed documents model and
the named specialist on the same verified line crops. Preserve attached
niqqud in the reference and OCR text. Use line-pair annotations only where
the crop is aligned to the known text. The returned error describes those
lines; it does not measure page layout, unknown text or missing lines outside
the provided crops. Publish coverage alongside error figures.

## Development readback

The initial Apple MPS pilot predates the 48-pixel line pack. A review of 50
failed pilot strips found that the old resize gave each line just 19–32 pixels
including its share of whitespace. Weak niqqud could disappear as a result.
There were 17 upside-down strips among the 20 old-print failures reviewed.
The table gives the historical pilot on the original cohort.

| Half | Pages | Ordinary docs switched | Pointed docs found | Old-print docs found |
| --- | ---: | ---: | ---: | ---: |
| A · local pilot | 155 | 0/84 | 0/7 | 0/3 |
| B · closed | 152 | —/79 | —/7 | —/1 |

Both local variants selected the ordinary model on every A document and all 30
mixed-print cases. A contained seven unpointed literature documents, all
of which stayed with the ordinary reader. The zero-switch result cannot
demonstrate safety for a classifier that detects specialists. In an exploratory
sweep on A with the first pilot, thresholds of 0.60 and 0.70 still found no
specialist documents and caused two to four false switches on the mixed cases,
depending on the agreement rule. Median preflight time was 0.206 s per A
document for the rotation-aware pilot, including local decoding and hash checks.

The crop input contains 2,652 base strips: 402 real strips from 84 CLEAN-cleared
source pages and 2,250 invented strips. Real material includes 191 pointed
strips from one book, 54 old-print strips and 157 ordinary strips. Each pilot
saw 21,000 augmented views. The rotation-aware ONNX is 391,846 bytes. Its exact
digest and the crop input digest are recorded below for reproduction.

| Artifact | SHA-256 |
| --- | --- |
| Local rotation-aware weights | `8b47a7946537c8ecf4af36933d37b5ae7cb46d611e9243aa150555db502a8600` |
| Training crops | `b54c2f1d23571aaf900d847f75f326da7b5148c11f9bd264d09e63d417a8fbf8` |

The available exact-row endpoint returned HTTP 503. Instead, visual alignment
against published Project Ben-Yehuda text gave a small A subset. The pointed
lines come from works 28466, 3486 and 884. The historical-press lines come from
work 31971. Use these as line-crop diagnostics because the newspaper edition
and the online transcription can differ in punctuation and spacing.

| A known lines | Lines | Reference chars | Auto edits | Fixed documents edits | Named specialist edits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pointed | 23 | 1,210 | 338 | 338 | 308 |
| Old print | 8 | 475 | 3 | 3 | 2 |

No registered held-out set was measured. The visual route should remain opt-in.
