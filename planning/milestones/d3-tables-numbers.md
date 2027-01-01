# D3 — Tables, reading order beyond one column, and numbers checked against a second reading

- Status: done; see "Status" below
- Owner: `pipeline[claude/claude-code#shay-macbook-m4]@heocr/opensource`; the lead reviews and merges (heocr-engine decision 0001)
- Serves: heocr-engine decisions 0019 and 0020; proposal `document-pipeline-package.md` §3.3 (tables, columns), §3.6 (cross-checks), §1 (reversed amounts, silent loss)
- Builds on: D1 and D2 ([d2-routes.md](d2-routes.md)), and D2c's `digit_groups_suspect` flag, whose repair was left to D3
- GitHub: milestone `D3 - Tables and numbers`, label `roadmap:D3`

## Why

On the dev split at the end of D2, 1,222 of 2,219 text-layer pages (55%) are flagged `reading_order_unresolved_columns` (counts only, local):

| Kind of page | Pages | What it needs |
|---|---|---|
| Table-like: 3 or more rows with several side-by-side segments | 870 | table structure |
| Only page furniture side by side: a running header or footer and a page number | 124 | header/footer roles |
| One or two side-by-side rows in the body: forms, "label: value", signatures | about 228 | flagged as now, or table-like pairs |

The comparison that started the package found the same thing. docling reversed the word order in 84% of PDF table cells. Amounts that looked plausible were silently reversed (`000,005,8`). Silent loss is the worst failure.

## Rules that bind every slice

The D2 rules hold:
- licences;
- tuning on D-bench synthetic data and the dev split only;
- synthetic fixtures;
- aggregate figures only in PRs.

Three more apply here:
- **Cell text comes from the page.** Every cell takes its words from the text layer by position, or from OCR of its own region where the layer has none. No word is invented, and a structure detector is never a text source.
- **Ambiguity is flagged, never guessed.** That covers a table whose grid cannot be resolved, an unknown column order, or an unconfirmed number.
- **docling stays optional.** Its table detector may come in only as an optional `[layout]` extra (code MIT, layout weights Apache-2.0 or CDLA-Permissive-2.0, checked against decision 0014 before use), as a detector of regions. It is never a text source, and no default route needs it.

## Slices

Each slice is its own PR from main. None is stacked.

| Slice | Content | Depends on |
|---|---|---|
| **D3a** | **Page furniture.** Running headers, footers and page numbers: text in the top or bottom band of the page that repeats across pages (same text, or a number sequence, at the same place). Detected and given the `header` / `footer` roles, as in DOCX, so it leaves the body flow and no longer creates side-by-side "columns". Also covers repeated site menus in web-printed PDFs. | D2 |
| **D3a1** | **Opt-in margin roles and physical page order. Give supported PDF and OCR margin lines header, footnote and footer roles. Preserve body order and every original line.** | D3a, D3c4 |
| **D3a2** | **Tagged PDF text frames.** With document roles enabled, mark a complete text-layer block as a text box when it agrees with an explicit positioned frame in the PDF structure tree. | D3a1 |
| **D3a3** | **Opt-in cached Word pagination fields.** Record visible PAGE and NUMPAGES results from complete native fields while preserving the ordinary document text. | D1d, D3a |
| **D3b** | **Ruled tables in PDF.** Grid lines from vector paths: horizontal and vertical segments, and thin filled rectangles, merged into a grid. Each cell takes the text-layer characters inside it by position, and its lines are built by the existing RTL line building inside the cell. Columns are ordered right to left in an RTL table, and spanned cells are found from missing grid lines (colspan, rowspan). A grid that cannot be closed is flagged `table_grid_unresolved`, and its text stays as lines. | D2 |
| **D3c** | **Unruled tables and side-by-side text.** Table-like pages without grid lines: column bands from word alignment across 3 or more rows, accepted only when the bands are stable. A clear two- or three-column body layout is ordered by its gutters (RTL: the right column first). The rest stays flagged. | D3a, D3b |
| **D3c1** | **Opt-in OCR layout.** Use supported gutters for RTL prose order, numeric column evidence for unruled cells, source geometry for mixed-script runs, and a corroborated padded retry at clipped edges. | D3c, D3e |
| **D3c3** | **Opt-in phone perspective correction.** Reconstruct supported phone page planes from image edges and native text geometry, then reread isolated prose lines and retain their original image coordinates. | D3c1, D4b |
| **D3c4** | **Detached OCR footer order.** On the opt-in fast-mix office path, finish body columns before a short bottom band with a clear supporting gap. Check paired page CER and whole-document field recall on local calibration. | D3a, D3c1, D2e15 |
| **D3c5** | **Gazette folio order.** Opt in to moving a detached OCR page number after the recognized publication imprint and closing text. Check official scan DEV and verify unchanged outputs on other DEV carriers. | D3a, D3c4 |
| **D3c6** | **Opt-in scan gutter splits.** Preserve physical separation between recognised right-margin notes and numeric table cells. Use repeated geometry, reuse the text already read, and verify controls on paired DEV. | D3c1, D3c5 |
| **D3c7** | **Opt-in separate line crops at note gutters.** Give a corroborated right-margin note and its neighbouring body line separate recognition crops. Keep the detached section marker in the body crop when placement supports it. | D3c6 |
| **D3c8** | **Opt-in ink-verified gap splits.** Separate boxes outside accepted tables at recurring pixel gaps and use matching rules to corroborate closer cell boundaries. | D3c6, D3c7 |
| **D3c9** | **Reading order for detached OCR notes, enabled by default with an opt-out.** Place a numbered footnote at the end of its citing section or an introductory display sidebar before the article. Preserve all physical blocks. On modern DEV require a pooled CER gain of at least 0.70 percentage points with no other source document worse. | D3c4, D3c6 |
| **D3d** | **Numbers checked against a second reading.** For number-bearing tokens in text-layer blocks (amounts, dates, percentages, thousands groups), an independent reading comes from OCR of the token's own region on the rendered page (Tesseract, psm 7 or 8). A disagreement is flagged `number_disagreement`, never resolved by a guess. **The `digit_groups` repair lives here:** a `digit_groups_suspect` token such as `000,005,8` is repaired only when OCR of its region reads exactly one of its two readings (8,500,000 or 8,005,000). It is logged as `reversed_digit_groups`, with the confirming reading recorded. Otherwise the flag stays. | D2e |
| **D3d1** | **Preserve the recognized minus glyph.** When an unsigned reread agrees on the digits and unit, keep the first reading's minus in logical order and retain the normalized sign in the numeric value. | D3d |
| **D3d2** | **Opt-in same-crop numeric alternatives.** Reuse the existing line crop to corroborate a single uncertain digit or the order of a compact unsigned pair. Keep the signs, units and marker roles of numeric values. | D3d, D3d1 |
| **D3d3** | **Retain signed amounts in native PDF cells.** Use the glyph positions of an isolated amount to keep its sign on the drawn side and retain the original cell reading. | D3b, D3d |
| **D3d3** | **Separate raised note markers from native PDF years.** When a small raised digit from a separate text object touches a four-digit year in Hebrew text, preserve a word boundary so the year and note number remain distinct. | D3d |
| **D3d4** | **Preserve native PDF amount decorations.** Retain the position of an isolated amount's currency, percent or per-mille mark where glyphs agree on its value. Apply the existing signed-cell check to borderless tables too. | D3b, D3d |
| **D3d5** | **Raised notes beside figures.** Use glyph boxes and scan ink to keep a raised note separate from the nearby figure in Hebrew prose. Flag uncertain cases only on PDF text layers. | D3d3 |
| **D3e** | **Tables in OCR'd pages.** On T4/T5 pages, the D3b grid detection runs on the rendered image's ruling lines. Each cell is OCR'd by region, so a table row cannot be dropped silently (the OCR route of the original comparison lost a row and marked the page fine). A row whose cells OCR found empty, although they hold ink, is flagged. | D3b, D2f |
| **D3i** | **Paginate editable Word tables.** Keep close captions and source notes with landscape tables, repeat supported leading headers and reserve space for words within measured columns. Preserve the table record and the existing orientation decision. | D3b, D3e |
| **D3g** | **Opt-in learned table structure (`tables` extra).** For tables without rulings (borderless, hairline), a learned proposer (Docling's TableFormer: MIT code; CDLA-Permissive-2.0 / Apache-2.0 weights, fetched by the user at pinned revisions and checked by sha256) proposes the cell structure on text-layer pages. Each proposal becomes a D3b grid with lines midway between cells, and heocr fills its cells from the text layer, so heocr remains the only text source. Native ruled grids have first claim, and proposals run before `arrange`. Pages read by OCR (D3g3): Docling sees the page image exactly as heocr reads it (after any straightening), and the proposed grids retain D3e ruled-grid precedence. Cell gaps are cut from the image's ink, and camera photos are skipped (the phone geometry path reads them). Post-processors so far: empty columns, section rows, margin enumerators. On text-layer pages (D3g5), where the detector's column boxes overlap (wide diagonal labels in a matrix) the cut goes where the fewest characters cross, a word a cut still splits goes whole to the cell holding most of its letters (digits keep their places), and a proposed grid is never rejected for crossing text the way an underline grid is. Grid repairs (D3g6), text layer only: a column the detector merged is split again at a steady gap with numbers on both sides (at most one row's text may cross it), a detector span over numbers in separate columns is split, and all-empty rows of a proposed table are dropped. A label printed across a column line at a row's end (a matrix's diagonal label) is rejoined into one cell (D3g7). Open sides on text-layer pages (D3g8): a ruled grid whose top and bottom rulings both run past its outer vertical to a common end gets that column (`table_open_sides_closed`), and an unruled row in the page's bottom margin band no longer continues a table above it (a running footer). Side-by-side blocks (D3g9, `heocr.pdf.desnake`): a table whose 1-2 header rows repeat with a period across its width, with no span across a period boundary, becomes one logical table, the start block's rows first (0032 convention a; `table_desnaked`, `table_blocks_<k>`). Matrix labels (D3g10, text layer and OCR): a short line a row gap above a proposal's first row and no wider than about one column is a first row the detector left out (`table_top_row_added`, text layer only); a two-line label whose first line the detector made a row of its own joins the row below when the two lines sit closer than the table's rows (`table_label_lines_joined`); and a letter on a column line stays with the word it belongs to. Export (D3g4) preserves table positions in CSV and Excel, with merged cells and RTL sheets in Excel. Excel also carries formatted amounts, review highlights and source information. CSV retains the original text. Later slices: header rows, side-by-side blocks, cross-page stitching. The phase 0 DEV record and decision 0032 (the tables and forms category) give the evidence and measures. | D3b, D3c |
| **D3f** | **Note references in DOCX.** Footnote and endnote references are marked in body blocks (`note_refs`) and rendered as `[^n]` in Markdown, so notes are tied to their place. Carried from D1d. | D2 |
| **D3f1** | **Linked PDF footnotes.** With document roles enabled, attach a margin footnote through reciprocal same-page PDF links on matching numeric markers. Keep the original plain text. | D3a1, D3f |
| **D3e1** | **Opt-in wrapped rows on scans.** Recover multiline cells when matching horizontal rules and aligned heading columns support a single body row. Keep the existing OCR words and check paired page results and controls on DEV. | D3e |
| **D3h** | **Opt-in field label/value associations. Attach supported neighboring OCR or text-layer values to labels without consuming the source blocks, and check exact pairing on local calibration.** | D3c, D3g8 |
| **D3h1** | **Opt-in hdoc_form.v1 export. Promote supported form fields, sections, groups and typed blank and marked values into a scorer-ready form tree.** | D3h |
| **D3h2** | **Opt-in printed mark verification on scans. Use OCR word boxes and scan pixels to recover X-marked checkboxes and choices in the form export.** | D3h1 |
| **D3h3** | **Opt-in grid recovery and continued form sections. Recover OCR label/value rows with corroborated geometry and join explicitly continued sections across adjacent pages.** | D3h1 |
| **D3h4** | **Opt-in whole-document profile. Compose the fast-mix-v3 readers with local TableFormer, page roles, cross-page tables and structured forms.** | D3h3, D3g8 |
| **D3h5** | **Opt-in perspective recovery for ruled phone forms and tables. Use the paper plane and supported rulings to recover isolated cells with source-space boxes.** | D3h3 |
| **D3h6** | **Native PDF field values in document JSON.** Read AcroForm widget values and associate separate native text runs with boxed fields. Keep page coordinates and report static fallback when a PDF carries XFA. | D3h |
| **D3h7** | **Field-level acceptance on known printed forms.** On by default with a local template catalog. Verify each projected field separately, abstain on ambiguous sources and keep OCR text intact. | D3h3, D3h5 |
| **D3g7** | **Fast-mix document integration.** Expose explicit local TableFormer proposals through the CLI and fast-mix profiles, using the existing table readers and exports. Check field recall with paired calibration documents. | D3g, D2e15 |
| **D3g8** | **Additive cell reads on OCR pages.** Preserve the ordinary OCR reading around and under learned table proposals. Append proposed cells after that page's text and keep native grid precedence. Verify paired calibration field recall with no lost baseline values. | D3g3, D3g7 |
| **D3g11** | **Opt-in multi-page table continuation. Link adjoining fragments with aligned columns and an exact repeated header. Join the CSV and XLSX exports while preserving the physical page record.** | D3g4, D3g8 |
| **D3g12** | **Opt-in TableFormer region detection. Use a locally pinned phone-adapted detector to supply page boxes directly to TableFormer, and flag pages where it runs.** | D3g, D3g3 |
| **D3g13** | **Opt-in PP-DocLayout_plus-L table detection. Supply pinned table boxes to stock TableFormer through the D3g12 proposer.** | D3g12 |
| **D3g14** | **Preserve wrapped form questions.** Recover faint closed raster grids that repeat known columns in an OCR text layer. Keep aligned lines of a learned question together when their spacing shows a wrap before the answer. | D3b, D3g |

**Order:** D3a and D3f first, since they are small and independent. Then D3b and D3d in parallel, then D3c and D3e.

**D3g15.** Recover one-row raster form fragments at a page edge when their rules and text agree with a closed grid's columns. Keep later prose in the page flow and make the recovered fragments eligible for D3g11 links.

**D3g16.** Opt-in orientation for dense numerical scans. Compare glyph projections and OCR confidence on
rotated patches before table detection. Keep all coordinates in the original page frame.

**D3g17.** Try a dense numerical scan as repeated row and column tracks, with local TableFormer
as a fallback when configured and the grid evidence is weak.

**D3g18.** Refine a supported numeric grid with pinned separator and reading-order
classifiers, smooth track positions and held-out row prediction. Preserve the simple grid and
TableFormer fallbacks and require an explicit digest for custom models.

**D3g19.** Recover repeated centered titles and multi-row headers above a supported
numeric grid. Use the existing body columns, keep every word and retain the original grid
when the header layout is ambiguous.

**D3g20.** Enable D3g18 and D3g19 by default for dense scanned tables in 0.4.16. Check both
axes before probing orientation. Keep ordinary OCR as the fallback and expose explicit opt-outs.

**D3g21.** Preserve short ruled fields inside broad scan-table detections. Require the same
vertical span for inner columns as for column rules before widening an open frame.

**D3g22.** Keep prose around wide ruled grids out of scan-table proposals, avoid orientation probes on
paragraphs, and verify repeated page furniture when joining adjacent table fragments.

**D3g22a.** Keep the automatic numeric probe available on ruled sheets with long text cells.
Check both orientations for prose outside the grid and retain the numeric and coverage gates.

**D3g22b.** Restore the original numeric-track acceptance for pale or skewed sheets.
Let the orientation and numeric reconstruction checks decide whether to emit a grid.
This supersedes the prose veto in D3g22 and the thumbnail exception in D3g22a.

**D3g23.** Recover pale ruled forms from their stronger borders. Require aligned column tracks for an
open first row across pages. Preserve page evidence when joining a split answer in the logical table.
Skip dense-sheet orientation probes on sparse three-column forms.

**D3g24.** Recover a single open form row at a page edge when its tracks match the grid. Join
split questions, answers and notes by column in logical exports. Batch the number checks for
small three-column scans when the document time limit allows it.

**D3g25.** Batch cell OCR on timed scans by cell count across grids of any width. Batch number
checks on prose pages within the same time reserve. Verify equal serialized records and fewer
OCR processes on synthetic scans.

**D3g26.** Preserve a closed header or footer while reading the surrounding scan table.
Require repeated evidence of filled columns before assigning the remaining words to a table.

**D3g27.** Recover pale dividers in three-column forms under an OCR layer. Require full-height
evidence on every existing column track and preserve row boundaries.

## Measures

Evaluation measures on D-bench, at pinned commits, following the proposal's §5.4. The relevant measures:

- **Table cells:** text and position, per format and class. Docling and markitdown run as baselines, so the 84% reversed-cell finding is checked against our route.
- **Exact numbers and amounts** (each amount, date and percentage a token, exact and in logical order), plus the flag precision of `number_disagreement`.
- **Reading order** on multi-column and table pages (CER/WER in reading order, `line_fold_v1`).
- **Silent loss:** gold characters outside both the blocks and the unread regions.

On the dev split, measured by me (counts only):
- the share of pages flagged `reading_order_unresolved_columns`, from 55% now;
- the share of table-like pages read as tables;
- the number of `digit_groups_suspect` tokens confirmed, against those left flagged. The dev split has none today; set B's number-dense case does.

## Exit criteria

- **Headers and footers:** page furniture is out of the body flow on dev, and the flag rate for unresolved columns drops by at least the 124 furniture pages.
- **Ruled tables:** read as tables on D-bench synthetic cases, with cell text and position exact and columns in RTL order. Real dev table-like pages are no longer flagged unresolved where the grid closes.
- **Numbers:** each number disagreement is flagged, and a digit-group repair is made only with a confirming reading. With repairs off, the output is byte for byte the extracted text.
- **CI** is green on Linux, macOS and Windows. Tests that need Tesseract stay opt-in.

## Not in D3

- **Formats:** DOC, RTF and ODT through LibreOffice, images as input files, PPTX and XLSX, and splitting spreads (D4).
- **The VLM route** (D2g), whose wiring waits for evaluation's registration of the bake-off.

## Status (2026-11-16, main `92f9d9c`)

Dev split, 30 PDFs (2,242 pages), aggregate counts only, end of D2 → end of D3:

- **Pages with `reading_order_unresolved_columns`:** 1,221 → 376. Of the resolved pages, 228 are read row by row, 19 are read as column flows, and 211 were cleared because their side-by-side text was page furniture.
- **Selection-safe pages:** 865 → 1,530.
- **Page furniture:** header/footer blocks on 2,063 pages. They are roles, not deletions.
- **Tables:**
  - 765 ruled tables (vector), 105 unruled tables, 5,122 rows and 19,629 cells;
  - 15% of the text sits in cells, and `coverage_mismatch` is 0;
  - D3e (ruled tables on OCR'd pages) has no case on dev.
- **Characters read:** unchanged from D2. The repair logs are kept in cells and furniture (#30).
- **Numbers (D3d):** the `suspect` scope (the default) found no suspect token on dev. With `all`, 2,476 numbers were checked and 51% agreed. The high-confidence disagreements sampled were Tesseract's own misreads. In table cells, eng's second reading agrees 96.5%, with 0 false disagreements (#31, #33).
- **Open, carried past D4:**
  - the remaining unresolved-columns pages;
  - tables in image regions on text-layer pages (27 grids in 19 regions on dev).

**After D4 (2026-11-18):**

- **Unresolved-columns pages:** 340 → 157 (#45) → 138 (#46) → 134 (#47). #45 narrowed the neighbour guard; #46 kept text in columns flagged and made unruled-table pages never selection-safe; #47 sent text outside the visible box to unread.
- **T6 (#48), ruled tables inside image regions on text-layer pages:** dev has 22 candidate grids, and all 3 real tables among them are kept. A first, looser guard (any text in most inked cells) kept 14 grids, 11 of them chart frames, chart panels or pictures. That is why the guard asks for records: at least two rows with two cells of text each, and few solid cells.
- **Cost, for D5's timing:** every candidate grid is OCR'd cell by cell before the records check. If T6 time shows up, a cheap pre-check (the two widest rows, or text-like cells by ink) can come first.
