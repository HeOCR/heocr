# D2 — Every page class has a route: T2, repairs, OCR, coverage, the VLM route

- Status: done, except D2g (the VLM route, waiting for eval's bake-off registration); see "Status" below
- Owner: `pipeline[claude/claude-code#shay-macbook-m4]@heocr/opensource`; the lead reviews and merges (heocr-engine decision 0001)
- Serves: heocr-engine decisions 0019 and 0020, and the proposal `document-pipeline-package.md` §§3.3–3.6
- Builds on: D1 ([d1-foundations.md](d1-foundations.md)), including its "Carried to D2" list
- GitHub: milestone `D2 - Routes`, label `roadmap:D2`

## Goal

**Every class gets a route.** After D2, every PDF page class (T1–T6) and every embedded image has a route, and the record shows which one ran:

- the text layer;
- the text layer with logged repairs;
- OCR;
- or, on request, a VLM.

**Nothing is lost silently.** Where a route is unavailable, because Tesseract is not installed or no VLM was asked for, the record says so per page or region. It never passes the page silently.

## Rules that bind every slice

- **Licences (decision 0020):**
  - The default install stays permissive.
  - Tesseract is an optional external program, called as a subprocess and never bundled.
  - kraken and VLM support are optional extras.
  - No route needs a copyleft library.
- **Models (decision 0014):**
  - Only weights with open terms, with no NC, ND or field-of-use clauses.
  - ~~Nothing is bundled.~~ **Reversed by the lead on 2026-11-18** ([D6](../proposals/d6-model-routing.md), "Lead's decisions", item 1):
    the default OCR models (with their Apache-2.0 notices) and their CC0 word list are bundled in the wheel, pinned by sha256.
    Every other model, and every VLM model, is still not bundled.
  - A download is explicit and pinned by sha256. Nothing is ever downloaded implicitly.
- **Repairs are not normalization** (heocr-engine decision 0002):
  - A repair restores a character the source meant, by a listed rule, logged per block.
  - With repairs off, the output is the extracted text, byte for byte.
  - Folding, spacing and orthography changes stay out of the default output.
- **Tuning (D-bench v0 plan, `heocr-restricted-eval/dbench/PLAN_v0.md`):**
  - Thresholds and repair rules are tuned on D-bench's synthetic documents and on the real corpus's `dev` split only.
  - The `test` split is scored by evaluation, never inspected for fixes.
  - D1's review fixes were made before the split existed. That was disclosed to evaluation on 2026-11-16, with the files inspected.
- **Fixtures:** all fixtures are synthetic, generated in `tests/synth/`. No corpus text appears in PRs, tests or commit messages; PRs carry aggregate figures only.

## Slices

| Slice | Content | Depends on |
|---|---|---|
| **D2a** | T2 route. A visual-order layer is read through the existing line building (D1e already reads it exactly), flagged `text_layer_visual_order`. Its signals stay, for evaluation's check of Word-made PDFs. | D1 |
| **D2b** | Repair framework. A closed rule list in `heocr.repairs`. Each rule has an id, a reason, a synthetic example, the formats it applies to, and the evidence it needs. `extract(..., repairs=True)`, CLI `--no-repairs`. Every application is logged in `block.repairs` with code points and counts. With repairs off, the output is byte for byte the extracted text. The D1 symbol-font bullet mapping (PDF and DOCX) moves into it. | D1 |
| **D2c** | Repair rules from the D1 findings and the volunteer's `scripts/clean.py`, each driven by evidence in the content, never by file names. See "Repair rules" below. | D2b |
| **D2d** | T3 route (the design the lead approved on 2026-11-16). A T3 page whose broken characters D2c's rules repair is read through the layer. Private-use codes that no rule recovers are learned from the page itself (`font_private_use_by_ocr`, `heocr.pdf.fontmap`): the words holding a code are OCR'd one by one (psm 8), and a reading is accepted only when it matches every known letter. A code needs at least 3 accepted words and 90% agreement, and passes the consistency checks: letter absent in regular form, final letters at word ends, no two codes sharing a letter. Maps are learned per font and per document. A page with codes left unresolved, or a font with more than 3 unresolved, goes to whole-page OCR. The record keeps each map and its evidence counts, with no text. | D2c, D2e |
| **D2e** | OCR route, in two PRs. **D2e1**: stock Tesseract `heb` (external; TSV output, word boxes and confidences), on pages rendered at 300 dpi through pypdfium2, for T4 and T5 pages, T2 pages drawn reversed, and T6 image regions. Each run records the Tesseract version, the executable's sha256, each traineddata's sha256, the language list and the PSM. The default is `heb` only and `--psm 3`; `heb+eng` is the user's choice. **D2e2a**: images embedded in DOCX. **D2e2b**: HeOCR's released Tesseract models (R8b, R7) as an option in the same Tesseract engine (`--ocr-model`), run from a private tessdata folder with the installation's `configs`. Each is pinned to its card's sha256 and downloaded only on purpose (`--download-model`). **The default stays stock `heb`** until evaluation shows on D-bench (pages, psm 3, case sets A and B, and real dev) that a HeOCR model beats stock on a document set; then the default switches for that set only (decisions 0018 and 0020). kraken with R3h/R4d/A1 is **deferred** (the lead's decision, 2026-11-16): those models lose to stock Tesseract on real printed pages. OCR text is marked `source: ocr`, with an `ocr` object whose status is `unverified`, plus its confidence. Without Tesseract, the record says `ocr_route_unavailable` with the reason, and the core still runs. | D1 |
| **D2e3** | Prototype a caller-declared capture route for modern unpointed print. Phones use modern_v1. Office scans and issuer renders use the pinned local Rivok Full model. Record the capture and model on OCR blocks. Validate on a fresh carrier-matched development panel before considering adoption. | D2e |
| **D2e4** | Experimental two-model recognition on existing OCR prose lines, using pinned local Rivok Full and v6. Preserve line order, geometry and the original reading when evidence is insufficient. | D2e3 |
| **D2e5** | Package the opt-in capture router in the CLI and Python reader. Use caller declarations, PDF rendering and camera metadata to choose the model and reuse D2e4 on Rivok page prose. Retain the usual route when capture evidence is absent. | D2e4 |
| **D2e6** | Offer explicit grayscale and internal Otsu thresholding for standalone photos. Evaluate the combined route against D2e5 on DEV and calibration. An opt-in 300 DPI retry can recover unread ink on 72 DPI phone JPEGs without changing output coordinates. | D2e5 |
| **D2e7** | Prepare the capture intake and paired comparative run for the DEV215 phone and scanner branch check. | D2e5 |
| **D2e8** | Offer opt-in ordered OCR of independent images with two workers. Verify complete document records against serial extraction. | D2e5 |
| **D2e9** | Offer opt-in batching of Rivok and v6 prose crops within each page. Verify whole-record parity and retry failed groups with individual reads. | D2e4 |
| **D2e10** | Offer explicitly authorized Haiku whole-page OCR for the hybrid candidate. Use image-only transcription for modern print and image plus a pinned R8b draft for declared old print. Cap document spend, provide an offline estimate and fall back to the ordinary local route. | D2e |
| **D2e11** | Extend opt-in capture routing with a conservative historical-print probe. Use a hash-pinned local P-hist v2 model on corroborated historical OCR pages and retain D2e5 on the rest. | D2e5 |
| **D2e12** | Offer local-first Haiku correction of prose line crops below an explicit router v2 confidence threshold. Preserve geometry and local fallback, and measure the routing tradeoff on authorized DEV. | D2e10 |
| **D2e13** | Offer batched Tesseract number-word rereads and extend ordered image extraction to eight workers. Verify exact output and measure the CPU cost on local DEV. | D2e8, D2e9 |
| **D2e14** | Name the opt-in phone specialist profile for decision 0031. Keep the native page model and phone geometry fixed, with a SHA-256-pinned local slot for rectified line recognition. Check nonphone record parity and record the registration inputs. | D2e5, D3c3 |
| **D2e15** | Gate near-phone Latin identifier rereads, oblique line recognition and issuer lane order within an opt-in fast-mix profile. Measure paired DEV changes by capture and register the exact build for PH1 if selected. | D2e14, D3c1 |
| **D2e16** | Compose the fast-mix office route with additive local TableFormer and detached footer order. Pin the opt-in configuration and compare paired C1 DEV CER and UC-W calibration recall. | D2e15, D3c4, D3g8 |
| **D2e17** | Route an OCR page or line by print category and capture stratum with an opt-in table. Fall back to the default reader and validate newly supplied models against the Rivok Full float codec and unicharset. Check paired quality and time on DEV for goal (c). | D2e5, D2e11, D2e14 |
| **D2e18** | Verify the stock mixed Latin reviewer against a HeOCR-based substitute on paired fixtures. Document the product route and its model provenance. | D2e |
| **D2e19** | Route application OCR among four versioned measured Hebrew models with a bounded probe and manual domain overrides. Pin download revisions and bytes, record decisions, and provide a DEV routing audit. Evaluation registers the full automatic route for held-out scoring. | D2e, D2e18 |
| **D2e20** | Replace python-bidi in the CRNN line reader with heocr’s single-line ordering, checked against invented reference lines. | D2e |
| **D2e21** | Expose opt-in CRNN word and letter confidence for proofreading. Compare review signals on public development line pairs. | D2e20 |
| **D2e22** | Recognize a single printed line in a standalone raster crop, with a bounded print-kind probe, manual model overrides and located unread reporting. Keep page routing for page-shaped inputs. | D2e19 |
| **D2e23** | Detect collapsed font mappings and fall back to page OCR. Retry wholly missed lines in PDF image regions, and test page order across native and scanned pages with the synthetic PDF problems suite. | D2e, D2f |
| **D2e26** | Preserve numeric list boundaries and order on Hebrew scans where positioned digits and the printed comma spacing agree. The repair is opt-in. | D2e20, D2e25 |
| **D2e27** | Resolve disputed clause markers, dates and separators on modern scan prose using a bounded reread of positioned OCR words. Require matching anchors and confirmation from page and crop OCR, or two crop readers for a partial clause marker. | D2e20, D2e25 |
| **D2e28** | Separate stacked line boxes and reconnect same-row fragments on modern Hebrew scans. Restore word breaks where both readers agree on the letters and the ink agrees with the positioned word boxes. | D2e20, D2e23 |
| **D2e28a** | Reattach a detached colon on a Hebrew label only when the page reading and the position of both printed dots support the join. | D2e28 |
| **D2e28b** | Preserve space before a separately boxed colon between a Hebrew label and a numeric value when both printed gaps are wide. | D2e28 |
| **D2e28e** | Group a spaced Hebrew prefix and hyphen with a duration count when a second count of the same unit and the printed stroke support it. | D2e28 |
| **D2e28d** | Preserve an isolated colon between a bold Hebrew heading and its lighter repetition at the start of the text. | D2e28 |
| **D2e28c** | Check a weak full stop above an underline against a separate comma printed on the same Hebrew line. | D2e28 |
| **D2e29** | Recover wholly missed clause markers in the established margin of a numbered list on modern scans. Require ink at the aligned marker position and matching digits and words from both crop readers. | D2e27 |
| **D2e29a** | Confirm printed full stops on detached clause numbers and at the ends of Hebrew paragraphs with the existing bounded crop review. | D2e27, D2e29 |
| **D2e30** | Add an opt-in local pointing prior for the convention-aware printed line reader. Preserve base letters and accept competing niqqud only within the line crop's CTC evidence. Evaluate biblical, modern and liturgical development lines separately. | D2e20 |
| **D2e31** | Read raster documents with sustained niqqud with the pointed model when no model is named and it is installed; keep the suggestion when it is not. Check that plain modern, old-print and handwriting development panels do not move and that pointed development pages improve. | D2e30 |
| **D2e31a** | Offer heocr-reader-fullypointed v1.0 after the existing pointed-print checks. Keep the default reader for detection. | D2e31 |
| **D2e32** | Expose a public opt-in Tesseract runner hook for embedding applications, preserving command layout, local output files and stock error handling. Verify with offline synthetic fixtures (#409). | D2e |
| **D2e33** | Use CC0 Hebrew TRAIN frequencies for the bundled handwriting word prior (i18). Keep the v1 interface, character model, recognition weights and beam settings. | D2e |
| **D2e34** | Prefer an installed, SHA-256-verified heocr-reader-pointed v1.1 on the pointed route. Preserve the v1.0 download, print fallback and confidence limit. | D2e31 |
| **D2e35** | Pin the published heocr-reader-pointed v1.1 download. Keep v1.0 usable by exact name and from existing offline caches. | D2e34 |
| **D2e35a** | Fetch the pinned pointed v1.1 reader on first use, with the same offline and deadline policy as table cells. | D2e35 |
| **D2e35b** | Use installed Dicta scores on pointed v1.1 lines, with a confidence vote for ambiguous liturgical marks. | D2e35a |
| **D2e36** | Use a verified installed specialist for modern table cells while keeping the page reader for surrounding prose. | D2e35 |
| **D2e36a** | Check a possible clipped final nun against its neighbouring vav at the bottom of a ruled cell. | D2e36 |
| **D2e37** | Use positioned page words to recover contact field order and email separators on modern Hebrew scans. | D2e36 |
| **D2e38** | Provide Hebrew recognition in OCR-D workspaces with PAGE-XML line and word polygons, logical RTL text and pinned model resources. | D2e, D2f |
| **D2e39** | Export logical Hebrew reading order and pixel boxes as native hOCR and ALTO XML from the CLI and Python. | D2e38 |
| **D2e40** | Read eScriptorium pages locally and write a new Hebrew transcription layer while preserving existing segmentation and text. | D2e, D2e38 |
| **D2e41** | Run the OCRmyPDF engine in a local Paperless-ngx Compose stack and search imported scans in Hebrew. | D2e |
| **D2e41a** | Honor OCRmyPDF page timeouts, isolate offline settings and preserve word spacing and bounds in Hebrew hOCR. | D2e41 |
| **D2e42** | Repair a split Hebrew heading word when two separate lines on the page confirm the intact phrase in both readers. | D2e |
| **D2e42a** | Verify broad strokes in a compact Hebrew heading against narrow letters in the same type and a larger copy of the phrase. | D2e42 |
| **D2e42b** | Retry a fragmented Hebrew heading when the printed letters are very short and wide. | D2e42 |
| **D2e45a** | Check an initial tav against repeated print and the detached leg of a heh. | D2e |
| **D2e43** | Recover detached Hebrew list numbers when the page and number readers confirm the digit separately from its dot. | D2e |
| **D2e44d** | Confirm paired, tapered strokes inside a Hebrew abbreviation against a geresh on the same line. | D2e |
| **D2e44c** | Check a trailing apostrophe against an internal Hebrew geresh on the preceding line using the ink at two thresholds. | D2e |
| **D2e44b** | Check a trailing apostrophe against an isolated raised stroke missed by the word reader. | D2e |
| **D2e44a** | Distinguish slanted gershayim from upright double quotes using a nearby Hebrew printing of the mark. | D2e |
| **D2e46** | Index Hebrew text and display its boxes in Immich through an optional local CPU proxy. | D2e |
| **D2e47a** | Separate a Latin name from the Hebrew dash and mirrored sentence ending around it. | D2e |
| **D2e48** | Finish the left column before a centred section heading and keep dense two-column prose out of unruled scan tables. | D2e |
| **D2e48a** | Keep a short upper-left continuation ahead of an intact heading across two RTL columns. | D2e48 |
| **D2e48b** | Read an isolated recipient column before the paired dates in a Hebrew scan letterhead. | D2e48 |
| **D2e49** | Distinguish a decorative mark from two weakly recognized digits beside a Hebrew heading. | D2e |
| **D2e49b** | Recheck a labeled phone number read from stamp ink on the original pixels. Require agreement between the line reader and an independent Tesseract crop before a one-digit correction. | D2e49 |
| **D2e49a** | Check whether a lone digit left by stamp removal is part of a continuous frame in the original scan. | D2e49 |
| **D2f** | Coverage accounting, per page: characters read from the layer, characters from OCR, and regions left unread. Image regions are accounted on every class read through the text layer (T1, T2, T6), so a T2 page with large images also lists them (the lead's review of D2a). Region accounting: a region whose OCR text is too short for its ink (measured from the rendered image) is flagged `ocr_short_for_ink`, never passed. | D2e |
| **D2f1** | Recover missing inset verse from a second OCR reading between matching Hebrew lines, retaining the coverage warning. | D2f |
| **D2g** | VLM route, off by default (decision 0020 item 7). Opt-in: `extract(..., vlm=ModelSpec)` or `--vlm MODEL`, with a model the user supplies or downloads explicitly, pinned by sha256, under the `[vlm]` extra. It runs only on pages and regions that the other routes could not read, or left flagged, so hard pages are defined by their failure. Every word it writes is checked against the page's text layer where one exists; disagreements are flagged. Its output is marked `vlm: unverified`. The choice of model is made from open-weights models that pass decision 0014. The plan lists candidates with their licences, for the lead's approval before any code calls one. | D2e, D2f |
| **D2h** | DOCX numbering residuals: "%1" that follows a heading from another list, and an off-by-one case in one file. Each is first reproduced as a synthetic case. The model changes only where evaluation's synthetic gold (D-bench §4 b) shows which side is right. | D1 |
| **D2i** | Experimental handwriting OCR. Opt-in Kraken 7.2 segmentation and recognition on image-only pages using local SHA-256-pinned weights. Auto mode needs explicit handwriting tags across the segmented lines. Force mode is for known handwriting. Use path-free OCR provenance and fall back on mixed or incomplete reads. DEV only. | D2e, D2f |
| **D2j** | Opt-in geometry gate for automatic handwriting OCR on whole scan pages. Classify before loading Kraken and keep ordinary OCR for rejected, sparse, or unavailable detections. The tags detector remains the automatic default. DEV only. | D2i |
| **D2k** | Optional CPU ONNX recognition for Hebrew print. Read the same ordered prose boxes produced by Tesseract with local SHA-256-pinned weights. Record recognition provenance per block. | D2e, D2f |
| **D2l** | Whole handwritten pages line by line, opt-in: a line segmenter (Kraken blla through the handwriting extra for probes, or HeOCR's own from a pinned ONNX file) cuts lines as the handwriting reader's training lines were cut, and the bundled handwriting line reader reads each. Line counts in the record; an empty line is unread, never a voided page. No default change until a segmenter cleared for default exists. | D2i, D2j |
| **D2l1** | Let a user teach a local handwriting line reader from corrections, compare on held lines and opt into a per-collection update. | D2l |
| **D2l2** | Suggest a first batch of handwriting lines for correction from their existing readings, on request. | D2l1 |
| **D2m** | Page-level routing to the D2l path, opt-in: the geometry gate before the page is read, then a weak print reading (no text, ink outside its lines, low Tesseract confidence) after it; every other page stays on the ordinary pipeline. Own segmenters only. | D2l, D2j |
| **D2n** | Opt-in direct NC recognition for a single-frame image declared to contain one handwritten line. Preserve the NC licence record and report failures as unread. | D2l |
| **D2o** | Opt-in geometry routing for a single handwritten line. Prefer the selected handwriting reader when a wide single-frame image contains one text band. | D2l |
| **D2q** | Opt-in reduced character language model weight for NC handwriting line recognition. Apply it to line crops and lines cut from handwritten pages. | D2l, D2n |
| **D2r** | Opt-in handwritten response bands on ruled worksheets and confidence-based page routing. Preserve source boxes and report the limited reading scope. | D2l, D2m |
| **D2r1** | Detect regular notebook ruling and read handwritten rows before horizontal table recovery. Honour the selected line reader. | D2r, D2v |
| **D2r2** | Recover clipped short handwriting and separate overlapping manuscript crops with the local Kraken model. | D2r |
| **D2r3** | Keep consecutive manuscript rows separate in RTL order and reattach displaced margin notes to spanning lines. | D2r2 |
| **D2r4** | Read manuscript body rows from top to bottom, fragments right to left and margin notes last. | D2r3 |
| **D2r5** | Recover isolated Hebrew letter omissions when both alternate line readings agree on a manuscript. | D2r4 |
| **D2r6** | Reduce character language model weight for the opt-in NC manuscript reader. | D2r5 |
| **D2r7** | Avoid rewarding extra characters when manuscript letter evidence is weak. | D2r6 |
| **D2r8** | Keep character context while skipping word frequency bonuses on NC manuscript pages. | D2r7 |
| **D2r9** | Reduce the advantage of common Hebrew letters on confident NC manuscript readings. | D2r8 |
| **D2r10** | Recover omitted Hebrew abbreviation marks from alternate manuscript readings. | D2r9 |
| **D2r11** | Read manuscript pages as handwriting by default (#701). | D2r10, D2t |
| **D2r12** | Read a page lying on its side in the handwriting page route: print's turn, else the turn the handwriting segmenter finds long lines in; boxes back in the page's own coordinates. | D2r11 |
| **D2s** | Optional sheet rectification before handwriting line detection, with line boxes mapped to the source. | D2r |
| **D2t** | Guard opt-in handwriting routing against machine-readable codes and dominant print. Require page and line confidence before replacing ordinary OCR. | D2r, D2s |
| **D2u** | Compare ordinary OCR with original and rectified handwriting readings behind an explicit mode. Preserve code checks and report response-only coverage. | D2t |
| **D2v** | Enable competing ruled responses in default Hebrew OCR using the bundled commercial reader. Retain explicit paths, opt-out and print safeguards. | D2u |
| **D2x** | Pin the optional non-commercial handwriting reader to NC3 v1.1. Keep the Apache reader as the default and the NC download explicit. | D2q |
| **D2y** | Expose HeOCR as a local Hebrew OCRmyPDF engine with a searchable RTL text layer and Paperless-ngx configuration. | D2e, D2f |
| **D2z** | Add a local Hebrew OCR engine to Docling with right-first reading order for parallel Hebrew prose columns. | D2e, D2f |

**Order of the PRs:** D2a, D2b and D2h can go first, in parallel. D2e comes next. D2c and D2d follow D2b. D2f follows D2e, and D2g comes last.

**D2e25** adds opt-in punctuation repair on modern raster prose, building on D2b and D2e20. Visible ink and same-crop corroboration must agree at an unambiguous word boundary. The repair preserves signed figures and mixed-script codes.

**D2d1** preserves decoded digits when the embedded subset supplies only a Macintosh Roman byte map. Glyph-based correction uses a Unicode or symbol character map as evidence.

## Repair rules (D2c)

Each rule needs its evidence before it fires, and logs what it changed.

| Rule | Evidence that must be present | Change | PR |
|---|---|---|---|
| `direction_marks` | U+200E LRM, U+200F RLM or U+061C ALM in office XML text | removed (logged) | D2c1 |
| `latin1_eth_nun` | ð next to Hebrew letters, in a font with no נ anywhere in the document (cp1255 0xF0 read as Latin-1). Decided **per font**, not per file, because one file can mix a broken font and a healthy one. | ð → נ | D2c1 |
| `rtl_bracket_order` | In the document's RTL text-layer lines, mirroring every bracket makes the bracket order valid in at least 3 lines, and in more than 3 times as many as reading them as read. Decided per document. Only a line valid one way and not the other votes (D5): a Latin parenthetical reads valid both ways, since mirroring keeps a Latin text's own pair. A paragraph balanced as read and broken when mirrored is left as read. On the dev split, 1.6% of RTL bracket paragraphs were valid as read. | every bracket in RTL lines mirrored | D2c1 |
| `latin_wrap_brackets` | A Latin parenthetical in Hebrew text that a line wrap (in a paragraph or a table cell) splits into one bracket per line: the first line's Latin end and the next line's Latin start each hold exactly one round bracket, hugging the Latin run on its Hebrew side, with a Latin letter or § between them and an even number of round brackets in the rest of each line. Neither line alone can tell its bracket's direction. Applied after `rtl_bracket_order`, whatever it decided. | the first bracket opens, the second closes | D5 |
| `hebrew_comma_spacing` | In an OCR or kept PDF text-layer line, whitespace precedes a comma attached to the next token or at line end, with Hebrew as the nearest letter on at least one side. For commas with spaces on both sides, require a Hebrew letter or closing bracket before the comma and a Hebrew letter after it. A comma between digits stays as read. | attach the comma to the preceding text and leave a space before a following token | D2c |
| `pdf_bidi_punctuation` | A visible glyph in the PDF uniquely matches one of the target marks in its embedded font. In a line or table cell with Latin or numeric runs, round and square bracket witnesses apply when they leave fewer brackets without partners. Any inline single-character ActualText agrees with the observed glyph identity. | restore the logical mark at its original position | D2c3, D2c5 |
| `pdf_inline_brackets` | Opt-in PDF repair. Two witnessed bracket glyphs share one positioned native Latin object with the identifier they enclose in a Hebrew line. | preserve the Latin visual order of the balanced identifier | D2c4 |
| Latin labels and wrapped identifiers | For `Word (ABC)` in Hebrew, separate PDF text objects supply the stream order of the word, brackets and identifier. A slash-delimited pair split across adjacent single-line blocks requires tight line spacing, aligned edges, Hebrew at both ends and only one bracket per Latin fragment. | retain the label in stream order and keep the slash with the first identifier of a wrapped pair (`latin_wrap_brackets`) | D2c5 |
| Native Latin references | An isolated numeric token beside a closed Latin group takes its own direction in an RTL clause. Positioned Latin brackets with a balanced interior and a witnessed outer pair give one run, including nested pairs. | preserve numbers, brackets and logical group order | D2c6 |
| `ocr_date_bracket_order` | An RTL OCR line has only a closing bracket after a day and an opening bracket before its four-digit year, with a Hebrew Gregorian month between them. The date must be valid and moving the pair must balance the OCR block. | move the parentheses to the date's outer edges | D2c |
| `ocr_mark_shape` | In an OCR line, the ink in the box Tesseract gives a bracket, "<" or ">" opens clearly to one side, and the characters before and after it in the text agree on the way the text runs there. A bracket whose shape is unclear may go by its partner in the same word. | the mark that shape stands for in that direction; "≤" or "≥" where a level bar lies under the sign | 0.4.1 |
| `ocr_boundary_punctuation` | Detached punctuation ink lies between two independently matched words, and a reread of the same line crop confirms the mark at that boundary. | insert or replace one period, comma, colon or semicolon | D2e25 |
| `ocr_slanted_quotes` | A missed trailing stroke slopes down to the left at two thresholds, or two raised strokes match nearby Hebrew gershayim in size and slope. A trailing apostrophe can also match a nearby internal geresh in the same block. Two tapered strokes inside a short abbreviation can match a geresh on that line. For a quoted phrase both ends must agree. | restore geresh or gershayim and count each change | D2e44a, D2e44b, D2e44c, D2e44d |
| `ocr_paired_quotes` | A Hebrew phrase has an opening quote inside parentheses. Both ends show matching pairs of raised strokes immediately inside the parentheses. | restore the closing quote in the same form as the opening quote | D2e44 |
| `ocr_heading_letters` | Both readers agree on a larger repetition with the same opening words. An isolated glyph in the heading has a wider roof than a similar-height example of the narrow letter. The lower stroke distinguishes resh from kaf. | restore ו → ר or נ → כ without changing word boundaries | D2e42a |
| `ocr_cell_final_nun` | A Hebrew word ends in two vav shapes in the last line of a ruled cell. Only the left stem extends below the common baseline to the crop boundary. | change the last vav to final nun and flag the cell | D2e36a |
| `ocr_small_heading` | Two smoothed, narrowed crops agree on the Hebrew reading of a weak opening line. It retains the first fragment and matches the number and widths of the printed word groups. | replace the fragmented reading and log the full original line | D2e42b |
| `ocr_header_graphic` | A low-confidence pair of digits in a fallback reading spans two aligned Hebrew heading rows. Two ink thresholds show one dense shape with at least five large holes and no narrow join across its centre. | omit the spurious prefix and record the original reading | D2e49 |
| `ocr_stamp_border` | A weak stack of aligned fragments on a pale stamp leaves only a 1. The original scan shows a continuous frame edge through that box and the adjacent fragments. Cleaning breaks the edge. | omit the stray 1 and retain the original reading in the repair log | D2e49a |
| `ocr_detached_heh` | Two thresholds show a detached left leg. The page reader confirms ה against ח, or two nearby copies support ה against initial ת with one clear printed witness. | restore the disputed ה | D2e45, D2e45a |
| `ocr_contact_separators` | Two positioned field dividers match the ink and adjacent words, or two isolated dots on an RTL address line agree with a single-word reread. | restore the disputed divider or the address dot and sentence stop without changing the host | D2e46 |
| `ocr_latin_parentheses` | The page reader marks the end of a Latin insertion in a Hebrew scan. Positioned words match the text and the scan shows mirrored parentheses on adjacent lines or a separate low dot outside the pair. | place the closing bracket after the wrapped Latin word, restore the printed sentence stop, or isolate a Latin name after a detached dash | D2e47, D2e47a |
| `ocr_rtl_number_commas` | Separately boxed numbers on a Hebrew scan have visible commas near the bottom left of their owning number. Word gaps and both OCR readings agree on the numbers and separator count. | keep the digit strings and write the list in RTL order with a space after each internal comma | D2e26 |
| `ocr_admin_marks` | A positioned crop confirms page OCR on a clause marker, a calendar date or a separator. Two crop readers can identify a margin marker when page OCR missed it, with an aligned list for a wholly missing marker. Nearby Hebrew words match the line reading. A disputed final stop needs a low dot with no tail and a matching reread. For a mixed-case email domain, page OCR and the crop must agree on the entire address, including the uppercase domain. | replace the disputed span or insert the missing mark. For email, restore only the disputed capitals in the domain | D2e27, D2e29, D2e29a, D2e29b |
| `ocr_underlined_comma` | A low-confidence period after a Hebrew word has a single tall stroke above an underline. The stroke and underline position match a separate comma recognized by both readers on that line. | restore the comma in place | D2e28c |
| `ocr_scan_word_boundaries` | Page and line recognition agree on the printed letters. The ink between positioned words confirms the proposed boundary, including a detached colon closer to its Hebrew label or a separately boxed colon with clear space on both sides before a number. A spaced colon can also separate a bold heading from a lighter repetition of its last word. A short hyphen inside a number box can link a prefix to a repeated duration. | remove or restore spaces | D2e28, D2e28a, D2e28b, D2e28d, D2e28e |
| `font_private_use` | **Dropped in D2c2 for lack of evidence.** On the dev split, no font with broken private-use codes names its glyphs. The 2016 David subset (F01A = ם and so on) has no `post` and no `cmap` table; the other David (F8FF for נ) has `post` format 3, which carries no names. Private-use codes from symbol fonts (Wingdings, Symbol, Webdings, Dingbats) are signs, not letters, and no longer count as broken. The remaining T3 pages go to D2d. | — | D2c2 |
| `symbol_font_bullet` | a private-use symbol-font code at line or cell start, before a space | → • (moved from D1) | D2b |

**Digit groups are flagged only.** A token such as `000,005,8` is flagged `digit_groups_suspect`, and the text is not changed. It has two readings: reversing every character gives 8,500,000, and reversing the group order gives 8,005,000. The volunteer saw both. The repair comes in D3, with the number cross-check, and only where an independent reading confirms one of the two.

Codes a rule does not cover stay as they are, and the block is flagged. In particular, font codes left unresolved by the volunteer, such as U+F001, are not guessed.

## Exit criteria

On D-bench v0, measured by evaluation at a pinned commit:

- **Routes:** every case has a route. On the synthetic documents, silent loss is 0, meaning no gold character is outside both the output and an unread region.
- **T2** pages read as well as T1 pages, in CER and WER in reading order.
- **T3** synthetic cases are fully restored by their rules. With repairs off, the output is byte for byte the extracted text.
- **OCR:**
  - T4 and T5 pages go through OCR, with stock Tesseract always reported beside HeOCR's recognizers (the standing rule).
  - Without Tesseract, every OCR-needing page is recorded as `route_unavailable`.
- **VLM:**
  - off by default;
  - when on, it runs only on failed pages or regions;
  - every word is checked against the layer where one exists;
  - no model is bundled.
- **Real corpus:** the reference-free measures on the `dev` split do not get worse than at the end of D1. The `test` figures are reported by evaluation.
- **CI** is green on Linux, macOS and Windows. Tests that need Tesseract or a model are opt-in and skipped in CI.

## Not in D2

- **Reading order:** tables and unresolved columns (D3). `reading_order_unresolved_columns` was set on 3,310 real pages in D1.
- **Number cross-checks** between two independent sources (D3).
- **More formats:** DOC, RTF, ODT, PPTX, XLSX, images as input files, and splitting spreads (D4).
- **Note references** in body text (D3, with tables).

## Status (2026-11-16, main `bfc49e3`)

Dev split, 30 PDFs (2,242 pages) and 19 DOCX, aggregate counts only, end of D1 → end of D2:

- **Pages with no route:** 89 → 12 (the empty pages only). T3 pages: 72 → 1.
- **Text-layer characters read:** 96.7% → 99.9%, plus 17,400 characters by OCR (6 pages by page OCR, 151 with region OCR).
- **RTL paragraphs with valid brackets:** 1.6% → 59% (`rtl_bracket_order`).
- **Repairs:** latin1_eth_nun 1,918, symbol_font_bullet about 1,140, font_private_use_by_ocr 117.
- **DOCX:**
  - multi-level label agreement with LibreOffice went 97.3% → 99.0%;
  - 10 OCR blocks come from embedded images;
  - every unread image has a reason.
- **Unread entries:** every one has a reason (rotated text, image regions with low confidence or no text, regions whose text is already in the layer).
- **Open:** D2g (VLM). R8b/R7 are available through `--ocr-model`; the default stays stock until eval's D-bench result.
