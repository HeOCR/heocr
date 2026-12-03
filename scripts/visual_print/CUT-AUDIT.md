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
