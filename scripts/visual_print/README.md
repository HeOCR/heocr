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
three to five lines from ink density and column gutters. Every sampled page
must have at least three usable strips, every strip must vote for the same
specialist, and every vote must be at least 0.95. The ordinary reader handles
weak, sparse, mixed and unavailable evidence. The two specialist choices are
pointed and old print. Unpointed modern literature remains with the ordinary
reader. The route and evidence counts are recorded without paths or text.
Native PDF text is still read by the normal PDF pipeline.

## Data and training

- Start from the pinned public Hebrew Print Line Pairs index at
  `4dd8843d59b3faa8c2629190c148dd3fe612d88a`. Only read the identity columns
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
- `prepare.py` builds a local crop archive from approved assets, pins and
  invented multi-line strips. `train.py` balances the classes and distorts
  resolution, blur, lighting, shade, tilt and half turns. At its default it produces
  58,800 augmented training views. This count is not a count of distinct
  source pages. The export is checked against PyTorch with ONNX Runtime.
- Stage only approved crops and build code in an authorized cloud root.
  `job.sh` prepares the verified private archive for the detached GPU
  launcher. Keep raw media, reference text, gate outputs, crops and model
  artifacts outside this repository.

## Study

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

The detached GPU launch is blocked by the worker's open-root configuration.
The requested GPU run has not started. The table reports an Apple MPS pilot
trained under the local time limit, with half-turn augmentation. B remains closed
for the GPU candidate.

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
