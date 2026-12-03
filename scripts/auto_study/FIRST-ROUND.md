# First automatic print-routing round

Keep automatic print routing opt-in. Across 307 development pages and 163
ordinary documents, the margin reduced ordinary switches from 58 to nine.
Three second-half ordinary pages with comparable references still read worse
than the fixed documents model. Correct literature choices dropped from 13 to
two. The first candidate applies the 0.02
unpointed switch margin from [PR 274](https://github.com/HeOCR/heocr/pull/274).
A close profile can pick a specialist whose own score is lower than the modern
documents score. The margin keeps the modern reader in that case. The current
niqqud rule and the existing page sampling behavior still apply. A next
candidate should require pointing on separate lines, use typeface, layout,
dates and spelling as corroboration, and commit a single model after sampling
across pages. Test the new choice on a separate frozen half.

The first open-half check used 32 generated office pages. The old rule switched
seven pages and the margin switched one. On the seven discordant pages, the
candidate reduced summed character edits from 1,036 to 995 against generated
references (13,272 characters). It improved three pages, worsened three, and
tied one against the old route. Three of the old readings were worse than the
fixed default. None of the candidate readings in this subset were worse than the
fixed default. These are calibration signals on invented pages.

## Sources and procedure

- [Phone photos](https://huggingface.co/datasets/HeOCR/phone-photos/tree/9f5fbdcf1549f455da002ba262cf4ec8ebbacc04),
  95 candidate photographs with per-page licenses and reference pointers. The
  dataset card says HeOCR was trained and tuned on these photos.
- Synthetic office pages use hocrsyngen's `office_pages` renderer at
  `0d19defda988c691284fde40d52fac85c3da7404`, with seed 864203 and invented
  CC0 text. They include running text, numbered forms, tables and front matter,
  with clean, scanner and photocopy variants.
- [Public line-pair index](https://huggingface.co/datasets/HeOCR/hebrew-print-line-pairs/tree/4dd8843d59b3faa8c2629190c148dd3fe612d88a),
  parts p1 and p4 for literature, p4b for pointed, and p2/p6 and p3 for old
  print. Vilna volumes and an 1884 press item supply the old-print slice.
  The 1899 press alternative failed transfer, leaving the final-half old-print
  pages from a single Vilna volume.
  The development labels inherit these source lanes. The first two row groups
  of the first shard in each part supplied source identity and geometric
  metadata. Following [old-det](https://github.com/HeOCR/hocrsyngen/pull/217),
  the index phase reads no image or transcription columns. The study uses
  individual native Archive leaves with public-domain-in-Israel source labels.
- [Knesset national legislation database](https://main.knesset.gov.il/apps-lgs/legislation/main/laws),
  Official Gazette publication PDFs from `KNS_DocumentLaw`, group 9. Official
  statutes fall under Israel's Copyright Act section 6. Sample one rendered
  first page per distinct issue PDF. A native text layer is used for character
  error only when a switch warrants checking it and the layer is usable.

Pre-screen the source metadata with the registered exclusion gate
(`scripts/decontam/exclude_test_pages.py lines`, restricted-eval
`3b3153681e64001c5401a3aedc8e1d1d9d960dd1`), as in
[ops PR 992](https://github.com/HeOCR/heocr-ops/pull/992). Pass the photo's
published hash or the scan's book, leaf, edition, item and hash identifiers.
Re-screen newly acquired Archive and Gazette source hashes before decoding.
Skip active reservation, rights and PDF address matches. Consume the gate's
decisions without opening its protected inputs.

Group photos that share a source PDF and Archive leaves that share a book or
marked work. Assign groups by stable SHA-256 rank before reading their pages.
Target about 20 available specialist leaves per kind per half. Record acquisition
shortfalls. The 60 generated variants use parity of the four-family groups.
Freeze the margin after observing open-half data and keep the second half out
of rule selection.

Measure with HeOCR main `466a834f`, Tesseract 5.5.3 and the four pinned OCR
readers. Use `read_pages.py` from this study with `PYTHONPATH` pointing to the
baseline checkout. Run the runner separately for the two halves, writing its
temporary results outside the repository. Combine the results using
`summarize_routes.py`. Normalize
the selected inputs to at most 1,800 pixels on each axis and pass each rendered
image as one OCR input. Disable number checking in both lanes. On a route
abstention or missing effective OCR output, record the missing read separately.
Record the actual model on OCR blocks and the wall time. The candidate's choice
can be replayed from the old route's scores because its only change is the
margin; verify chosen examples by running the actual candidate. Scanning every
page as its own OCR input reveals page-level choices. It does not establish
one choice across all pages of a multi-page file.

The three additional specialist models total 17,035,821 bytes. Each is 5,678,607
bytes and is verified by SHA-256. The existing `--download-model auto` command
downloads all four OCR readers and the photo detector when the model cache is
empty, 27,540,946 bytes in total. The release wheel already bundles the documents
reader and photo detector. During extraction missing probe weights appear in
`options.ocr.model_route` under `probe_unavailable`. If the selected reader is unavailable,
the CLI warns about the stock Tesseract fallback and records the effective model.
If stock Tesseract cannot read the input, the record reports unread content.

For a future default, offer an explicit specialist-only setup of about 17 MB and
keep extraction offline. When a probe cannot be run, propose a single message
such as “Using Modern MEASURED. Install the optional print models to try automatic
routing again.” Include the relevant setup command. Keep the bundled documents
reader when it is available. Treat this as a proposal for release review.

## Four-way routing choices

Each cell is **existing auto → margin candidate**. Chosen routes use the actual
baseline extraction record with the frozen 0.02 threshold replayed on its
unpointed scores.

| Half | Source kind | Pages | Modern documents | Literature | Pointed | Old print | Unavailable |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | modern-documents | 95 | 60 → 90 | 28 → 4 | 0 → 0 | 7 → 1 | 0 → 0 |
| A | modern-literature | 20 | 12 → 19 | 6 → 1 | 0 → 0 | 2 → 0 | 0 → 0 |
| A | pointed | 20 | 0 → 0 | 0 → 0 | 20 → 20 | 0 → 0 | 0 → 0 |
| A | old-print | 20 | 3 → 13 | 12 → 6 | 0 → 0 | 5 → 1 | 0 → 0 |
| B | modern-documents | 90 | 63 → 85 | 23 → 3 | 0 → 0 | 3 → 1 | 1 → 1 |
| B | modern-literature | 21 | 8 → 18 | 7 → 1 | 0 → 0 | 6 → 2 | 0 → 0 |
| B | pointed | 21 | 1 → 3 | 0 → 0 | 16 → 16 | 3 → 1 | 1 → 1 |
| B | old-print | 20 | 0 → 1 | 18 → 17 | 0 → 0 | 2 → 2 | 0 → 0 |
| Both | modern-documents | 185 | 123 → 175 | 51 → 7 | 0 → 0 | 10 → 2 | 1 → 1 |
| Both | modern-literature | 41 | 20 → 37 | 13 → 2 | 0 → 0 | 8 → 2 | 0 → 0 |
| Both | pointed | 41 | 1 → 3 | 0 → 0 | 36 → 36 | 3 → 1 | 1 → 1 |
| Both | old-print | 40 | 3 → 14 | 30 → 23 | 0 → 0 | 7 → 3 | 0 → 0 |

| Half | Ordinary physical documents | Switched by existing auto | Switched by margin | Baseline median seconds per page |
| --- | ---: | ---: | ---: | ---: |
| A | 84 | 33 | 5 | 6.52 |
| B | 79 | 25 | 4 | 6.88 |
| Both | 163 | 58 | 9 | 6.73 |

| Half | Phone photos | Generated office pages | Gazette pages | Literature leaves | Pointed leaves | Old-print leaves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 48 | 32 | 15 | 20 | 20 | 20 |
| B | 47 | 28 | 15 | 21 | 21 | 20 |

The public source roster records the successfully acquired pages, their raw
hashes and frozen halves. Transfer failures and corpus shortfalls are separate
from model unavailability. Source edition, visual layout, and capture
diversity are limited. No registered held-out set was measured.

## Character error on discordant ordinary pages

Only pages switched by the existing route were checked. The comparison uses NFC
and collapses whitespace. Generated layouts and PDF text layers can differ from
OCR reading order, so character error is a development signal. Phone pages
without a complete trusted reference are omitted from this metric.

| Half | Source | Scored/discordant | Ref chars | Existing auto edits | Fixed default edits | Margin edits | Existing/Margin worse than fixed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | synthetic | 7/7 | 13272 | 1036 | 1010 | 995 | 3/0 |
| A | phone | 1/14 | 4798 | 108 | 105 | 105 | 1/0 |
| A | gazette | 14/14 | 14993 | 3940 | 4039 | 4008 | 0/0 |
| B | synthetic | 4/4 | 8286 | 2959 | 2831 | 2918 | 4/3 |
| B | phone | 0/11 | — | — | — | — | — |
| B | gazette | 11/11 | 12566 | 4100 | 4123 | 4123 | 3/0 |

The changed-page check does not establish the 90% specialist gain target.
The line-pair row endpoint returned errors when asked for exact cleared
specialist rows, so this round has no aligned specialist error figure.
It also lacks complete references for most switched phone photos. Keep the default fixed.
The margin adds no OCR probes and avoids a page reread when it blocks a switch.
Timing includes extraction and probes with number checking off on this Mac.
The changed-page runs time the actual candidate and the fixed default separately.

On the 37 changed pages with comparable references, the median
rerun took 3.03 s with the fixed default and 5.47 s with the margin.
