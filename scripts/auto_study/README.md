# Automatic routing: development study (not run)

Do not make automatic routing the default on the basis of this study alone.
The scorer reports development signals, not held-out performance. No study pages,
references, model outputs, private file paths or results are included here.

Collect 150 ordinary-document pages from letters, forms, tables, invoices, reports
and gazettes (scans and phone photos), plus 60 pages each of unpointed literature,
pointed text and pre-1900 old print. Preserve sources, licences, physical-document
IDs, editions, page IDs, capture type and source years in a separate manifest.
Use public or invented ordinary content; never publish personal information.
Before acquiring or reading candidate pages, run the exclusion gate referenced in
HeOCR/heocr-ops#992 and have CLEAN verify provenance and rights. The public
`HeOCR/phone-photos` Hugging Face dataset is a candidate, not a cleared list.
Do not open protected pages, text, or the gate's protected inputs. If the gate
cannot be run without doing so, stop and ask the gate owner to run it.

Split by physical document, never page or capture, with source/edition grouping
where needed to prevent near-duplicate leakage; freeze assignments before tuning.
Keep B inaccessible until the router, sampling, code and scorer are frozen. The
counts above are targets, not current inventory. Record the achieved counts and
sampling shortfalls separately. An OCR reference must be independently checked
against each page; otherwise error figures are not meaningful.

For each page, capture an independently verified reference and readings from
`auto`, `modern-documents`, and its named kind. Use the effective block/page
routes, not only the eventual document decision: pages read before a switch can
have another model. Record failures and missing models as failures, not empty
successes; rerun only by a predetermined rule. Record wall time per whole
extraction, including model loading and routing; allocate document time to pages
by a stated method and retain document totals. Use the same hardware, settings,
and warm/cold cache policy for each lane. Never download during timing.

Feed the scorer one JSON object per page, one half per file:

```json
{"doc_id":"d1","page_id":"p1","half":"A","kind":"modern-documents","reference":"abc","auto":"abc","fixed_default":"abc","fixed_kind":"abc","auto_routes":["modern-documents"],"seconds":{"auto":1.0,"default":1.0,"kind":1.0}}
```

List every effective route on a page in `auto_routes`. Install `rapidfuzz` for
fast edit distance on long pages; the dependency-free fallback is slow.
Run `python scripts/auto_study/score.py half-a.jsonl --half A`. Repeat once for B
after freeze. It reports per-page character edit counts (NFC only, including
spaces and marks), category pooled CER, wall time, ordinary documents switched
and worsened, and the fraction `(default errors - auto errors) / (default errors -
kind errors)` for each category. A nonpositive denominator has no meaningful gain
fraction and is reported as null. Report the three specialist categories both
separately and combined only with explicit weighting. Document-level harm compares
summed edits across all of that document's pages; it can hide a worse individual
page, so inspect page results too. This tool cannot verify provenance, absence of
split leakage, actual routes, completeness or the quality of references: those are
separate prerequisites. Never mix halves in an input.

## Default and download proposal

**Not ready:** ordinary-document harm, retention of specialist gains and time
have not been measured on the requested development set or an independent
registered held-out set. The current router may decide from the first page, and
prior pages can keep a different reader. A single pointed passage may dominate
its short sample. A future candidate should gather evidence across pages before
reading the document consistently, and default on uncertainty, missing probes
or weak evidence. Its thresholds need real development data, not guesses.

The README estimates about 23 MB for all four pinned models, with hashes checked;
the wheel includes the default recognizer and photo detector, not all specialists.
The three additional specialist files total 17,035,821 bytes (about 17 MB)
when the default model is already bundled. Setup is explicit and extraction offline. Currently an unavailable selected
reader can fall back to stock Tesseract and emit a warning/flag, or report unread
if it is unavailable. For a future default, propose: no implicit network access;
show which optional readers are missing, their pinned download size and a clear
installation command; use the existing default reader when a specialist cannot
be safely selected. Confirm the exact incremental download size and all fallback
paths on the release wheel before making a product decision.
