# First automatic print-routing round

Keep automatic print routing opt-in. The first candidate applies the 0.02
unpointed switch margin from [PR 274](https://github.com/HeOCR/heocr/pull/274).
A close profile can pick a specialist whose own score is lower than the modern
documents score. The margin keeps the modern reader in that case. The current
niqqud rule and the existing page sampling behavior still apply.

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
  parts p1 and p4 for literature, p4b for pointed and p2/p6 for old print.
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
Sample up to 20 available specialist leaves per kind per half. Record acquisition
shortfalls. The 60 generated variants use parity of the four-family groups.
Freeze the margin after observing open-half data and keep the second half out
of rule selection.

Measure with HeOCR main `466a834f` and the pinned four OCR readers. Normalize
the selected inputs to at most 1,800 pixels on each axis and pass each rendered
image as one OCR input. Disable number checking in both lanes. On a route
abstention or missing effective OCR output, record the missing read separately.
Record the actual model on OCR blocks and the wall time. The candidate's choice
can be replayed from the old route's scores because its only change is the
margin; verify chosen examples by running the actual candidate. Scanning every
page as its own OCR input reveals page-level choices. It does not establish
one choice across all pages of a multi-page file.

The three additional models total 17,035,821 bytes. Keep downloads explicit and
report the missing specialist and the installation command before suggesting an
automatic default. Use the bundled document model offline when that policy is
adopted. Model-download policy remains a proposal.
