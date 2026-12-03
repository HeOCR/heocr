# Where the visual router loses specialist print

The original GPU classifier and the 386-page development roster are unchanged.
The crop audit and all rule choices use half A. B is used once, after freezing
the candidate. Labels in the curves are the development document's kind, so a
crop in the pointed group can contain a title, unpointed text or whitespace.

![Half A cut-out score distributions and low-false-positive curves](half-a-cut-scores.png)

At zero false positives among 727 ordinary cut-outs, the pointed score retrieves
2 of 224 cut-outs from pointed books, and the old-print score retrieves 5 of 232
from old books. At a score of 0.80, the classifier scores 173/224 pointed and
114/232 old-print cut-outs for their expected kind. A single crop's high score
therefore carries little protection against false switches. Even the old-print
volume with the strongest consensus had 32/40 cut-outs over 0.80. Requiring that
share on four fifths of the pages separately makes it easy for one page's
margins or commentary to veto a mostly consistent book.

## Manual review of 80 low-scoring cut-outs

For each specialist, take 40 half-A strips scoring below 0.80 for the book's
kind. Round-robin the books and rank their eligible strips by a fixed hash.
Assign the most visible issue to each strip. The counts describe the review
sample, which deliberately overrepresents some volumes.

| Pointed misses | Count | What appears in the strip |
| --- | ---: | --- |
| Page furniture | 25 | Page numbers, headers, horizontal rules and decorative frames displace pointed lines or move the crop to the edge. |
| Sparse text | 11 | Blank paper, a clipped word or a sliver of several vocalized lines. |
| Unpointed or mixed | 2 | Mostly unpointed prose, sometimes alongside larger title type and a few marked letters. |
| Readable pointed lines | 2 | Clear niqqud over several lines whose pointed scores still fell below the threshold. |

| Old-print misses | Count | What appears in the strip |
| --- | ---: | --- |
| Layout or commentary | 26 | Short fragments, headers, ornaments, and main square letters mixed with much smaller Rashi, Tosafot or marginal notes. |
| Inverted press | 7 | Upside-down lines of 19th-century press, some with blur, numerals or a different alphabet. |
| Pointed prayer | 4 | Genuine niqqud in old prayer type. The classifier generally read the marks correctly, while the book label is old print. |
| Readable old text | 3 | Several lines of coherent historical type with low old-print scores. |

Clean up the crop before asking the classifier to vote. The body cropper removes
long rules from line finding, anchors each line to the main ink block, and
samples three- and four-line strips at the same letter height. A separate arm
tries the bundled orientation model before repacking pages it can turn upright.
The document test pools clipped log odds across cut-outs, with a confidence
limit determined on A. Its independent niqqud signal checks for small,
detached components above or below the letter body, aligned to letters at a
plausible distance. A separate score uses the share of lines with those marks.

No GPU retraining was needed to test the crop and document-rule changes. The
current public line-pair release also falls short of a 200-book old-print
training set. Parts 5 and 7 together list 18 distinct editions dated before
1900. Adding every title listed for the other parts, even newer ones and
duplicates, gives an upper bound of 164 before removing development volumes
and applying the gate. [Public line-pair release](https://huggingface.co/datasets/HeOCR/hebrew-print-line-pairs/tree/4dd8843d59b3faa8c2629190c148dd3fe612d88a)

## Frozen document comparison

Pooling the existing crop scores on A raised old-print detection from one to
four volumes. Cleaner body crops raised the pooled classifier's pointed count
from 3/7 to 6/7 on A. With the independent mark signal it reached 7/7 on A, but
both body-crop methods assigned the 1848 prayer book to pointed. The orientation
pass produced the same document counts as the body cropper on A.

The pod chose the route that made the fewest ordinary, mixed and literature
switches, then the fewest cross-specialist choices, then maximized pointed and
old-print recall on A. That picked pooled classifier scores on the original
crops. It froze the original-crop thresholds for all three arms before the
single B pass. The clipped log-odds means needed 3.263795 for pointed and 0.25
for old print. The marks arm needed at least half of the lines to show marks
under or over at least 18% of their letters. The combined arm added the mark
signal to the pointed odds and needed a score of 2.013795.

| Half | Rule | Ordinary switched | Pointed found | Old print found | Unpointed literature switched |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Pooled classifier, selected | 0/84 | 3/7 | 4/6 | 0/7 |
| B | Pooled classifier, selected | 0/79 | 3/7 | 4/6 | 2/12 |
| A | Marks alone | 0/84 | 7/7 | 0/6 | 0/7 |
| B | Marks alone | 0/79 | 6/7 | 0/6 | 0/12 |
| A | Combined | 0/84 | 6/7 | 4/6 | 0/7 |
| B | Combined | 0/79 | 6/7 | 4/6 | 2/12 |

All three arms kept the default on the 30 invented mixed documents. On A,
the marks and combined arms assigned the genuinely vocalized 1848 prayer
book to pointed, which counts as a miss under its old-print label. Median
preflight with both signals on the 16-vCPU study pod was 0.54 s for A's 195
pages and 0.60 s for B's 191 pages, per document. The run's maximum quote was
$0.74. GPU spend for this round was zero.

The 53 line crops already have fixed-default and named-specialist edit counts
from the earlier run. Mapping their new document choices to those same readings
gives the table below. The marks and combined arms recovered all 54 of the
named pointed model's saved edits on these lines. The pooled-only arm recovered
zero. All arms selected the modern model on the scored old-print lines.

| Half and kind | Lines | Default edits | Named edits | Pooled edits | Marks edits | Combined edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A pointed | 23 | 338 | 308 | 338 | 308 | 308 |
| B pointed | 12 | 41 | 17 | 41 | 17 | 17 |
| A old print | 6 | 5 | 5 | 5 | 5 | 5 |
| B old print | 12 | 10 | 13 | 10 | 10 | 10 |

Keep the current opt-in router. The frozen selection found only 6/14 pointed
volumes and switched two unpointed literature documents. The separate mark
signal found 13/14 pointed and zero old-print volumes. The next decision needs
fresh book-disjoint confirmation, crop labels for genuine niqqud and mixed
text, a routing label for vocalized historical prayer, and many more dated
historical editions with Rashi, ordinary square type and press. Use
same-period unpointed literature and marked passages in ordinary documents as
controls.
