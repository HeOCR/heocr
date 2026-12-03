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
  resolution, blur, lighting, shade and tilt. At its default it produces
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

| Half | Pages in frozen roster | Ordinary documents | Ordinary switches | Pointed found | Old print found |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 155 | 84 | Pending | Pending | Pending |
| B | 152 | 79 | Pending | Pending | Pending |

The draft does not support enabling visual routing by default.
