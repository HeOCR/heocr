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

## Expanded development results

The original pilot classified every open-half document as ordinary. In 50
failed pilot strips, scaling a whole strip to 96 pixels left just 19–32 pixels
per line including whitespace, and weak niqqud could fade. Seventeen of the 20
old-print failures inspected were upside down. With 48-pixel lines and the
commentary cropper, every sampled specialist page in A yielded at least three
usable strips.

The RTX 4090 model saw 60,000 augmented views. Its bases were 644 real strips
(316 ordinary, 199 pointed and 129 old print) and 520 drawn strips per class.
It exported a 477,862-byte ONNX file with SHA-256
`d4f7519cf86febcc2b340ea8673f23a86f4864e406701f74c7911529936ce0cb`.
The input crop archive SHA-256 was
`8f6da90de92363034d2e28f181accbd6bdf665d7b22f672a9aed442a32b35c14`.
The successful detached run had a maximum quote of $0.95. Final provider
billing was pending when the verified archive was collected.

The earlier unanimous 0.95 rule found no specialists in A with these same
weights. I chose the multi-page rule on A while retaining the unanimous 0.95
rule for single pages. A rule that applied the multi-page threshold to single
pages also switched one ordinary phone document. The final model and rule
were frozen before opening B.

| Half | Pages | Ordinary docs switched | Pointed volumes found | Old-print volumes found | Median preflight per document |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · calibration | 195 | 0/84 | 3/7 | 1/6 | 0.292 s |
| B · confirmation | 191 | 0/79 | 2/7 | 0/6 | 0.280 s |

All 19 unpointed literature documents and all 30 invented mixed cases stayed
with the default. Every development document was scored. Other than the six
correct specialist choices in the table, all choices were modern documents.
Book labels describe physical editions. Some pages have mixed typography,
especially historical prayer books. Page and line annotation offsets can differ
between archive images and their source PDFs. The line check uses only crop
and text pairs verified visually against Project Ben-Yehuda. It excludes the
misaligned crops and measures neither page layout nor all text on a page.

| Half and kind | Known lines | Reference characters | Visual auto edits | Fixed documents edits | Named specialist edits |
| --- | ---: | ---: | ---: | ---: | ---: |
| A pointed | 23 | 1,210 | 338 | 338 | 308 |
| A old print | 6 | 416 | 5 | 5 | 5 |
| B pointed | 12 | 720 | 41 | 41 | 17 |
| B old print | 12 | 890 | 10 | 10 | 13 |

The named pointed recognizer made 54 fewer edits across 1,930 characters.
The visual router retained none of that gain on the aligned lines. In these
small samples, the named historical recognizer tied the default on A and
made three more edits on B. The reference works were [884][a1], [3486][a2],
[28466][a3], [31971][a4], [2282][b1] and [45869][b2].

[a1]: https://benyehuda.org/read/884
[a2]: https://benyehuda.org/read/3486
[a3]: https://benyehuda.org/read/28466
[a4]: https://benyehuda.org/read/31971
[b1]: https://benyehuda.org/read/2282
[b2]: https://benyehuda.org/read/45869

The route should remain opt-in because B found 29% of pointed volumes and
none of the old-print volumes.
