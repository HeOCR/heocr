# The record, `heocr_document.v1`: a reference

What `heocr.extract(...)` returns, as `doc.to_dict()` / `doc.to_json()` / `heocr -f json`. The
exact shape is the JSON Schema in
[`src/heocr/schemas/heocr_document.v1.schema.json`](../src/heocr/schemas/heocr_document.v1.schema.json),
and how v1 may change is in [contract-v1.md](contract-v1.md).

## Top level

| Field | What it holds |
|---|---|
| `schema` | `"heocr_document.v1"` |
| `producer` | `name` (`heocr`), `version`, and `components`: every external tool and model used, with its version or hash. `missing_readers`, present only when a reader of table cells or of pointed print was needed but unavailable, gives each reader's `name` and model download command (`install`) |
| `document` | `sha256`, `bytes`, `format` (decided from the content), `format_evidence`, and `page_count` when known. **Never a file name or path.** |
| `options` | The options the record was made with: `repairs`, `ocr`, `convert`, `max_pages`, `check_numbers`, `reading_order` (`by`: `network` with the order network's `model_sha256`, or `rules`), `time_limit` when one is set, `pdf_tagged_headings` (`true`) when `--pdf-tagged-headings` marked headings in a PDF, and `text_form` (`nfc` or `unicode`) when the text was respelled (`--text-form`) |
| `pages` | One entry per page, slide or image frame, in order (below) |
| `blocks` | The text, in reading order (below) |
| `form_fields` | Native PDF label/value records with a zero-based `page` and field `bbox`, when any |
| `unread` | What was not read, and why (below) |
| `flags` | Flags for the whole document |
| `font_maps` | Learned code → letter maps for broken PDF fonts (T3), when any. An entry with `rule` `font_digit_glyphs` is a font whose text map swaps digits: `map` counts its digits by the layer's digit and the digit its glyph shows, `by_ocr` those OCR settled, and `unresolved` those left unmapped |

For renamed HeOCR models, `producer.components` includes the versioned name beside the former name with the same value. For example, `tesseract:heocr-tess-modern-v1.0.traineddata` and `tesseract:heocr_modern_measured.traineddata` hold the same SHA-256. The route's `model` field still uses the Tesseract language name.

## Pages

Each page has:
- `index` (its position), `width` and `height` in points;
- `class`: `T1`–`T6`, or `empty` (see the README's class table);
- `route`: how it was read, e.g. `text_layer`, `ocr`, `text_layer+ocr_regions`, `none`;
- `signals`: what the classifier saw;
- `coverage`: what was read (`chars_total`, `chars_read`, `chars_ocr`, `status`, image region counts, number checks). An OCR page also has `ink_outside_ocr_share`, the share of its ink outside every line read, or, for a photo read piece by piece, `pieces_unread_share`, the share of the text found, by its length, that gave no words or only doubtful ones;
- `flags`.

### PDF coordinates

A PDF page's `width`, `height` and boxes use the same frame. Coordinates are
measured from the top left of the visible page and y increases downwards.
Ordinarily the frame applies the page's `/Rotate`, as a PDF viewer does.

When the page flag `text_sideways_on_screen` is present, the text layer is
upright in PDF user space. HeOCR uses the visible page before applying
`/Rotate` to read that text upright. Its dimensions and boxes use this
unrotated frame, including boxes for OCR regions read alongside the layer.
To overlay those boxes on a viewer's rotated page, apply the PDF page's
`/Rotate`. Whole-page OCR uses the displayed frame.

### Verified printed fields

On a scanned page matched to a [known printed form](guide.md#verify-visible-fields-on-known-printed-forms),
`signals.form_registration` contains the catalog ID in `template` and two arrays.
Each field appears once.

- `accepted` entries give the field `id` and its `quad` of four `[x, y]` pairs in
  original page points. They follow the template corners clockwise from its
  top left, even when the photographed sheet is sideways.
- `rejected` entries give the field `id` and a `reason`. A field is `clipped`
  outside the capture, `obstructed` at a thick dark patch, or `unverified` when
  the interior lacks matching print.

The signal is absent when the match is weak or ambiguous, the check is disabled
or there is no catalog. Acceptance verifies geometry only. It makes no claim
about the transcription or the correctness of a filled-in value.

### Native PDF form fields

Each `form_fields` entry has `source`, `kind`, `label`, `value`, `page` and
`bbox`. A live `acroform` widget uses its alternate name as the label when
available and carries its PDF `name`. Text, radio and dropdown values are
strings, including an empty string for a blank field. Checkboxes use booleans.
A dropdown can also include `display_value` when its selected label differs
from the stored value. A radio group uses the selected widget's box when that
widget was read, and the first available widget otherwise. Inherited button
states use PDFium's form reading. Widget boxes are clipped to the visible page.

A `flattened` field pairs an independent text-layer label with text inside a
separate closed rectangle. The box belongs to the value. The existing blocks
also carry their text. An explicit colon or aligned neighboring fields
corroborates the association. Empty printed boxes have no value record.

XFA documents carry `pdf_xfa_static_fallback` and an unread note for the XFA
data. Static page content and available AcroForm widgets provide the fallback.
An AcroForm initialization or page-read failure carries `pdf_acroform_unread`.

## Blocks

Each block has an `id` (`b0`, `b1`, …), a `kind`, a `role`, a `source`, a `tool`, `repairs` and `flags`, and depending on what it is:
- **content:** `text`, or `cells` for a table;
- **position:** `page`, `bbox` (points, top-left origin), `lines` (each with `text`, `bbox`, `direction`), `direction`;
- **structure:** `level`, `label` (a list or section number), `note_id`, `note_refs`, `half` (a split spread), `slide`;
- **provenance:** `ocr` (engine, settings, confidence, always `status: "unverified"`) and `checks` (second readings).
- **CRNN confidence:** opt in with `extract(..., crnn_word_confidence=True)` or
  `--crnn-word-confidence` alongside a pinned CRNN model. On prose lines read by
  the CRNN, `lines[].words` lists scored words in logical order. Each word has
  `text`, half-open Unicode code point offsets `start` and `end` into the line,
  and `confidence`, its lowest letter score on the same 0–100 scale as
  Tesseract. The aligned `letter_confidences`, `letter_margins` and
  `letter_blank_confidences` arrays give the chosen class probability, its lead
  over the next class, and the blank probability at the strongest frame of
  each CTC run. The runner-up may be blank. Niqqud before its base in a CTC
  target moves to the base's logical position with its own score. These are model scores, not calibrated odds.
  A short doubtful word may have an `alternative` suggested by a small CTC
  beam. Repairs retain scores only for words they leave intact. Tesseract
  fallbacks, table cells, and lines with no scored words omit the array.


| `kind` | |
|---|---|
| `text`, `heading`, `list_item` | Running text, a heading (with `level`), a list item (with `label`) |
| `table` | `cells`: rows of cells, each with `text`, and optionally `colspan`, `rowspan` (capped at 1,000), `flags`, `readings` (each model's reading of an OCR'd number) and `bbox` (the cell's box, see [Table cells](#table-cells)) |
| `figure` | A picture's text |

| `role` | |
|---|---|
| `body` | The document's text, in reading order |
| `header`, `footer` | Running headers and footers, page numbers |
| `footnote`, `endnote`, `comment` | Word notes link through `note_refs` on a paragraph or cell. Spreadsheet comments have a `note_id` such as `Sheet name!B2`. |
| `textbox` | Text boxes and shapes outside the flow. With document roles enabled, a tagged PDF frame receives this role if its bounds enclose exactly one complete text-layer block. Requires a PDFium version with raw structure tags. |
| `navigation` | Site menus and footers of web pages, and of web pages printed to PDF |
| `notes` | Speaker notes of slides |

Only `body` (and `textbox`) make up `doc.text`'s main flow. The other roles follow in their own sections.

| `source` | |
|---|---|
| `text_layer` | A PDF's own text layer |
| `office_xml` | A native DOCX, XLSX or PPTX. `tool` names the reader. |
| `textutil` | Text only, from DOC or RTF on macOS without LibreOffice. The record carries `textutil_text_only` and identifies the system utility in `options.convert` and `producer.components`. |
| `converted_docx`, `converted_xlsx`, `converted_pptx` | A DOC, RTF, ODT, ODS, XLS, ODP or PPT, converted by LibreOffice first |
| `html` | A web page or the HTML body of a message |
| `email` | Saved message headers, plain text, attachment notices and included attachment text |
| `ocr` | OCR (`tool` names the engine; `ocr` gives its settings and confidence) |
| `none` | Nothing was read (with an unread entry) |

**Saved mail.** For `eml` and `msg`, `options.email_attachments` records the choice.
The `email_headers` block comes before the body. Plain body and quoted blocks
carry `email_body` and `email_quote`. HTML keeps its own block kinds. Each
`email_attachment` block identifies a file. With reading disabled the document
flags `email_attachments_not_read`. With reading enabled, structured documents
contribute their text in `email_attachment_body` blocks. Nested messages use
the same header and body flags. Check `email_header_damaged`, `encoding_assumed`
and `undecodable_bytes_replaced` for uncertain input. Legacy Hebrew may flag
`email_visual_order` or `email_explicit_direction`.

**Headings across a page break.** With `join_tables` (`--join-tables`), a heading left at the very bottom of a page
is linked to the paragraph that opens the next page, which it introduces. The heading is a `heading` block, or one
short line of words that does not end as a sentence does; it is the page's lowest `body` or `textbox` block and ends in
the page's bottom fifth. The paragraph (`text` or `list_item`) is the next page's highest such block and starts in its
top fifth. The heading starts near the paragraph's reading edge, or is centred over it. In a PDF's own text it also looks
like a heading beside the paragraph's first line: larger, bold where that line is not, or of another colour, and that
line is not itself larger or bolder. Both blocks keep their place and text and get the flag `heading_continuation` and
`checks.heading_continuation`, in the style of `checks.table_continuation`: `group` (`heading-p` and the heading's page
number, from 1) and `part` (0 for the heading, 1 for the paragraph). It is not a table: no CSV or XLSX changes.

With document roles enabled, a PDF margin footnote can also link through
reciprocal on-page number annotations. The structured record holds the marker
as a `note_refs` entry. The plain reading keeps the original printed text.

### EPUB

EPUB text uses the HTML source. A block or table cell can carry `links`, each with a zero-based `start`, exclusive `end` and `href`. Local destinations use generated fragment identifiers listed in a block's `anchors`. Explicit notes also use `note_refs`. The identifiers apply within this record only. There are no synthetic page numbers.

`epub_encrypted`, `epub_too_large` and `epub_unreadable` identify refused books. For incomplete books, check `epub_missing_part`, `epub_unreadable_part`, `epub_unsupported_part` and `epub_link_unresolved` as well as the ordinary HTML and image diagnostics.

### Adapting emitted Office reader output

`heocr.office_adapters.adapt()` projects existing reader output onto this record.
Docling document JSON, MarkItDown Markdown and Unstructured element JSON support
DOCX, PPTX and XLSX. The Pandoc JSON AST adapter supports DOCX. Install
`heocr[office-adapters]` for the Markdown parser. Run the external reader
separately and supply the original Office file's SHA-256 and byte count.

```python
from heocr.office_adapters import adapt

record = adapt("docling", docling_json, format="docx", sha256=original_sha256,
               size=original_byte_count, reader_version=docling_version)
```

To convert a whole panel of emitted outputs at once, pass a JSONL manifest to
`python -m heocr.office_adapters exports.jsonl > records.jsonl`. Each row has
`reader`, `format`, `reader_version`, `sha256`, `bytes` and `output`, a path to
the reader output relative to the manifest. Set `partial` to `true` when the
reader reports an incomplete conversion. The command emits a record per row and
reports malformed input by manifest line number.

These adapters use only emitted evidence. They preserve order, logical text and
available labels, notes, slide numbers, sheet names (`checks.office_sheet`) and
cell geometry in the emitted grid. They omit coordinates and dimensions the
reader does not report. A grid gap carries `external_cell_not_emitted`. A table
provided as plain text carries `external_table_cells_unavailable`. Generic
Docling furniture uses the ancillary `navigation` role with the
`external_furniture` flag. Existing readers and the Office eval scoring
projection use their own entry points.

### Cached Word pagination fields

The `--docx-fields` flag (on by default; `--no-docx-fields` turns it off) adds a `fields` list to Word paragraph blocks
with a visible saved `PAGE` or `NUMPAGES` result. Each entry reports its `kind`
and exact cached `value`. The reader preserves the existing paragraph text.
It does not recalculate pagination fields.

### Office text direction

Office readers keep `text` in logical order. An Arabic or Hebrew paragraph
can contain an unchanged signed number such as `-12.50` and a Latin reference
such as `(A7)`.

- Word and PowerPoint record explicit direction ranges in `bidi_runs` on a
  text block or table cell. Each range has `start`, `end`, `direction`
  (`rtl` or `ltr`) and `kind`. A `run` records character-direction
  properties. Word's `embedding` and `override` record its nested `dir`
  and `bdo` markup. Offsets are half-open Unicode code point positions in
  the emitted `text`. A containing range precedes its nested ranges.
- Excel cells can carry their own `direction` from an explicit reading-order
  setting. The table's `direction` continues to describe column order.
- A Word `note_refs` entry has a `kind`, the linked note's `id` and an
  `offset` in the block or cell text. The offset can equal the text length
  for a reference at the end. The note body has the same `note_id` and
  its own note role. Plain text inserts the recorded key in brackets at
  that offset, before flattening a table cell or adding a list label.
  A footnote uses `[1]`, an endnote `[e1]`. The same key introduces the
  note once, even across several paragraphs. These are the identifiers
  used by Markdown. Word can display a different sequence or a custom mark.
  The block and cell text in the record do not gain any digits.

### PowerPoint text boxes

With `--pptx-text-boxes`, paragraphs inside explicitly declared text boxes
can receive the `textbox` role when their positions establish distinct
side-by-side boxes. The recorded paragraph text and slide order stay intact.

### Excel visibility

Plain text and Markdown label hidden and very hidden sheets and count hidden
rows and columns in each copied table. Counts cover positions in the extracted
grid, so empty rows and columns already left out do not count.

`--xlsx-visible-only` or `heocr.extract(..., xlsx_visible_only=True)` omits
hidden sheets and their contents, hidden rows and columns, and comments on
hidden cells from these two views. It reports how many sheets, populated
values and comments were omitted, counting a cell at an intersection once.
A merged value belongs to its top-left cell. Hiding that cell leaves any
visible part of the merge empty. Visible formulas can still display results
based on hidden data. The option is for copying, not redaction. The record,
including JSON, retains all cells and visibility flags, as do the underlying
tables used by other exports.

### Excel tables between empty rows

With `--xlsx-split-tables` or `heocr.extract(..., xlsx_split_tables=True)`, each block of rows between empty rows of a sheet is a table block of its own (flag `split_at_empty_rows`), with the columns that block uses. A merged range that covers rows on both sides of a gap keeps them together. By default a sheet is one table block with its empty rows left out.

### Excel merged ranges

Plain text and Markdown leave blank positions inside merged ranges so
values after a heading stay in their columns. The record keeps its compact
grid by default. Hidden rows, columns or sheets, truncated sheets, overlapping
merges and ranges that would more than double either dimension keep the
compact copy. Empty gaps outside a merge stay compact.

With `--xlsx-merge-spans` or `heocr.extract(..., xlsx_merge_spans=True)`, the
native XLSX reader keeps otherwise empty rows and columns inside declared
merges with a populated top-left cell. The table records the full
`rowspan` and `colspan`. Gaps outside the ranges stay compact. If expanding
the ranges would exceed the worksheet or merge limits, or the merges
overlap, the reader uses the regular compact grid for that sheet.

## Table cells

**Header rows.** Word tables with explicit repeating headers carry
`header_rows`, the number of consecutive rows at the start of `cells` that
Word repeats at the top of each page. Each row appears once. When the first
row has no active repeat marker, the field is omitted.

**List labels.** Word and PowerPoint cells can carry `list_label_spans`.
Each `start` and `end` pair marks a generated list prefix, including any
separator added before the paragraph text. The offsets are half-open Unicode
code point positions in the cell's `text`. They are sorted and do not overlap.
The full cell reading still includes the labels.

**Order.** A row's cells are in logical order: the first one is in the start column. That is the **rightmost**
column in a table with `direction` `rtl`, and the leftmost in `ltr`. So along a row of an `rtl` table each cell
lies to the left of the one before it. A cell's column is the sum of the `colspan`s before it in its row.

**Merged cells.** A cell merged across columns appears once, with its `colspan`. A cell merged down appears in
its first row, with its `rowspan`; each later row it covers holds an empty placeholder flagged `merged_above` in
the same columns.

**`bbox`** (optional) is the cell's own box, `[x0, y0, x1, y1]`:
- **Which cells have one:** ruled PDF text-layer cells and OCR cells read from a raster grid, empty cells
  included. Raster grid positions are mapped back through any deskew, photo turn or perspective correction.
- **Absent boxes:** `merged_above` placeholders inherit the grid location of the cell above. Tables from Office
  files, web pages, and text-layer learned proposals omit boxes. Rows read without rulings below a ruled
  table (`table_rows_unruled`) and OCR tables assembled without a grid also omit boxes.
- **Coordinates** are those of the block's `bbox` and the page's `width` and `height`: points from the top-left
  corner of the page as `heocr` reads it. That is the visible box (the CropBox) as displayed, with `/Rotate`
  applied; a page flagged `text_sideways_on_screen` is read without the rotation. Values are not clipped to the page.
- **Edges** are the grid's lines (the middle of a stroked line or of a thin filled border), not the extent of the
  text. Lines up to 6 points apart, such as a double border, count as one grid line: the upper one, or the left one.
- A **merged cell** has one box over all it covers. Where an empty sliver narrower than 12 points (between double
  borders set wider apart) is folded into the neighbouring cell, that cell's box is the box around both. In a
  table flagged `table_open_sides_closed`, an outer edge with no drawn line is taken from where the top and
  bottom lines end.
- A box is not the extent of the cell's `lines` of text. In a table flagged `table_desnaked` (side-by-side
  blocks read as one table), rows are in reading order, and each box stays where its cell is printed.

**Pages.** A cell has no page field of its own: it is on its table block's `page`. A table that runs over several
pages stays **one block per page**, each with its own `page` and its cells' boxes on that page; a repeated header,
or the same columns at the page edges, links them in `checks.table_continuation` (`basis` says which: `header`,
`columns`, or `page_bottom` for a part cut by the page's bottom margin whose next part opens with a row that only
looks like a header, every cell holding words, and repeats a value of the earlier part's column; with
`ocr_scan_tables`, `scan_link` for two scan tables the detector's link head joined where these rules join nothing). On a split spread (`half`), boxes are in the coordinates of the whole
page. The joined view that `join_tables` gives the CSV, XLSX, Markdown and Word exports has no single page, so its cells carry no
boxes: take positions from the record's blocks. CSV and XLSX hold no positions.

## OCR number boxes

With `ocr_flag_numbers=True` (`--ocr-flag-numbers`), OCR lines and scanned table cells can carry `number_boxes`.
Each entry has `text`, `start`, `end`, and `bbox`. The offsets are zero-based Unicode code point offsets in
that line or cell’s `text`, with an exclusive end. The box is in the page’s coordinate frame. A number
assembled from multiple OCR words uses the union of their boxes. A token without matching OCR word
evidence has no entry. These boxes locate numbers already in the text. The cell flags and unread
entries below report possible omissions. A document time limit disables this optional pass so the extra
OCR calls cannot truncate the primary text. The record reports `number_flags_unavailable`.

## Flags

Flags are open lists of strings: a later v1 may add more. The main ones, by what they warn of:

- **Reading order:**
  - `reading_order_unresolved_columns`, `reading_order_row_major_unverified`, `reading_order_column_major_unverified`;
  - `reading_order_network` (the order network put the page's lines or parts in order, `heocr.ocr.ordernet`; `signals.reading_order_network_sure` has how sure it was: the mean and the `least` chance it gave to one of its steps, and the number of pieces. Below a `least` of 0.3 the rules' order stays, and the flag is not set);
  - `reading_order_ocr_adjusted_unverified` (consecutive OCR paragraphs in the same visual column were put in vertical order);
  - `reading_order_ocr_items` (short entries beside a wider column, such as margin headings or the amounts of a price list, were put with the item whose first line they are level with: before it on the side where reading begins, after it on the other side);
  - `reading_order_ocr_signatories` (two signers who stand side by side: each name was put with the office printed below it);
  - `reading_order_ocr_letterhead` (an isolated recipient and salutation on the right were placed before the Hebrew and civil dates on the left),
  - `reading_order_ocr_bands_unverified` (a long printed rule separates OCR regions, so the upper columns come before the lower region);
  - `reading_order_ocr_margin_numbers_unverified` (isolated RTL margin numbers were placed before the OCR lines they align with);
  - `reading_order_region_appended`, `reading_order_region_placed` (an image region's text, placed among the layer's blocks by its top edge), `reading_order_rotated_appended`;
  - `bidi_ambiguous_ltr_run` (a right-to-left line with letters and numbers that were put in left-to-right order, such as a formula: "x = 8 + 3" may have been typed as "3 + x = 8").
- **The page's text layer:**
  - `text_layer_is_ocr`, `foreign_ocr_layer`, `ocr_layer_disagrees`, `ocr_layer_disagrees_kept`, `ocr_layer_unchecked`;
  - `ocr_layer_damaged`, `ocr_layer_damaged_kept`: at least two Hebrew words of an OCR layer hold a stray sign ("עול%מות") or a character without Unicode; the signal `ocr_layer_damaged_words` counts them. The page is read by OCR when that reading has at most half as many such words, surely reads enough letters and, where the layer is mostly right, keeps its numbers of two or more digits (elsewhere numbers are not compared, so one that the layer had right can be misread); otherwise the layer is kept and the page is listed in `unread`;
  - `ocr_layer_numbers_and_codes` (an OCR layer with neither Hebrew nor Latin text, such as a table of amounts, dates and codes), `ocr_layer_kept_by_digits` (such a layer kept because its digits agree with a second reading; otherwise the page is `foreign_ocr_layer`);
  - `ocr_layer_image_tables` (page flag): the page's text layer is someone's OCR and its ruled tables were found in its image; their empty cells say which they are: `empty_no_ink` (blank paper) or `layer_empty_with_ink` (ink the layer has no text for: a mark, a stamp, handwriting or text its OCR missed; the table is flagged `table_cell_ink_unread`), or `redaction_box` (see below). A zero present in the layer stays `0`. A layer word over blank paper, which that OCR put some points off its print, goes to the cell whose print it stands for (an answer's first word out of the question's cell, a question's first word from just past the grid's side), or where that OCR ran two words of a cell together whose print the image shows apart (no space in its text, the boxes touching: the space is put back), and the table is flagged `table_layer_words_placed_by_image`;
  - `table_light_grid`: a table on such a page whose lines are light and which no darker table on the page confirms, taken as a table because the layer's text fills its cells in rows and in columns (a column that is mostly blank, for remarks, is allowed). A light grid that holds text and does not pass stays lines, and the page is flagged `table_grid_unresolved`;
  - `table_faint_sibling`: a table on such a page with light lines, taken because its columns are those of another table already found on the page. With `table_light_grid` it is a small table, of two rows for example, whose column lines are too short to be found alone; text must fill at least two of its columns;
  - `text_layer_ignored`, `text_layer_visual_order`, `text_sideways_on_screen`;
  - `ocr_read_as_text_page`: a scan with hidden text was left with little text when it was read as a scan without any; its other reading, that of a page with a text layer, had clearly more sure letters and stands instead;
  - `reversed_after_line_building` (the layer's Hebrew words run backwards, from their last letter to their first, so the layer is not used; `signals.final_start_words` and `signals.final_end_words` count the words that start and that end with a final letter);
  - `text_layer_whitespace_draws_ink` (several standalone Type 3 objects decode as spaces but paint visible glyphs, so the damaged text layer takes the T3 route);
  - `rotated_text_read`, `rotated_text_not_read`, `text_outside_page`, `text_clipped_off`, `page_rotated`;
  - `possible_spread`, `spread_split`;
  - `page_size_corrected` (the PDF states a page size that cannot be right, such as 1,240 inches for a scan that says 1 dpi, and one picture covers the page: `width`, `height` and all boxes are those of the page at the resolution its picture plausibly has. The page signal of the same name has the `stated_size` in points and that `dpi`).
- **OCR:**
  - `raised_number_uncertain` on a PDF text-layer block means a small raised number may belong to a note. The reading stays as it was. On scans, an uncertain reading stays unchanged without this warning.
  - `ocr_raised_number` on a page counts scan repairs separating a raised note from a figure. The block records the original and corrected forms.
  - `ocr_bullet_colon` (page flag and count of repairs). A colon introducing a Hebrew bullet list can be read as a full stop. The word reader gives the same final word with a colon and the scan shows two aligned dots.
  - `ocr_unverified`, `ocr_short_for_ink`, `ocr_empty_with_ink`, `render_dpi_reduced`, `deskewed`;
  - `ocr_found_no_text` (a page that OCR read and got no text from; `unread` has an entry with the same name);
  - `ocr_empty_page_retried` (experimental `ocr_retry_empty`: the first reading had no word, and the text comes from a second one with Tesseract's local threshold);
  - `ocr_leader_dots_removed` (experimental `ocr_drop_leaders`: dotted leaders were painted over in the image OCR read; `signals.ocr_leader_rows` counts the rows);
  - `ocr_percentage_range_stop` (page flag and count of repairs). A standalone percentage range can carry the closing period at its start. A low dot closes a range below a Hebrew introduction or an aligned, punctuated range.
  - `ocr_printed_dot_leaders` (`ocr_print_dot_leaders`: OCR added or expanded a confirmed leader; `signals.ocr_printed_dot_leaders` lists the number of visible dots in each edited run);
  - `ocr_checkbox` (block or cell flag): the text holds a tick box as ☐ (empty), ☑ (ticked) or ☒ (crossed). It comes from the blue-tick step, or from `ocr_tick_boxes` (on by default), whose page signal `ocr_checkboxes` counts the `empty`, `marked` and `unsure` boxes and lists each with its `bbox` and `state`;
  - page signal `ocr_digit_boxes` (`ocr_digit_boxes`, on by default): how many rows of digit boxes were `read` and how many stay `unsure`, and the places (`check_digit`) of nine digits whose last one does not fit an Israeli ID or company number. Those are written; their block has the flag `digit_boxes_check_digit`;
  - `ocr_under_stamps_read` (`ocr_under_stamps`, on by default for coloured ink): other ink over the print was taken out of the image OCR read; `signals.ocr_under_stamps` lists the `places`, and the words under them that were not read surely (`unsure`); their block has the flag `covered_by_stamp`. Block flag `ocr_stamp_text`: what a stamp itself says, read on its own and placed after the page's text;
  - `ocr_note_marks_read` (page flag and signal counting the numbers added or replaced) means the reader found raised footnote numbers on a Hebrew scan. A reference can follow its word ("בחוק9,") or stand alone beside a printed bracket ("10)"). A note label belongs before the first word. The mark needs support from a matching note below or consecutive raised references on separate lines. Ink as close to another column is skipped. The reader settles line order before inserting numbers. It discards the page’s proposed edits together if any would change line order or other text, including punctuation. A separate number at the end of a Latin line can be a note label printed on the right, so the reader leaves it out when its place is ambiguous. That can leave a misread mark in place. The check skips tables, handwriting and pages whose hidden text layer is kept. The pieces route skips JPEG image files. The ordinary scan route skips camera photos. A JPEG embedded in a PDF does not by itself prevent the check;
  - `ocr_verse_recovered` (line, block and page flag, page signal counts recovered lines). On a partial reading, the ordinary OCR can omit a line of pointed verse that the piece reader found. When both readings agree on its neighbours and their positions, the missing line and its box are kept. The mixed block has no single mean confidence. The original ink warning remains because the recovered words can still be incomplete.
  - `ocr_photo_pieces` (page and block flag; page signal `ocr_pieces` counts the pieces): a photo read piece by piece, each piece found by a text detector and cut out straight; document flag `photo_detector_unavailable`: a page looked like a photo, but the detector's file is not installed (the release wheel includes it; otherwise `heocr --download-model ppocrv5_mobile_det`), so it was read the ordinary way;
  - `ocr_sheet_flattened` (page flag): the photographed sheet was bent, and its reading made flat was surer than the one as it lies, and stayed; all boxes are those on the photo as it was taken; document flag `sheet_flattener_unavailable`: the flattener's file is not installed (the release wheel includes it; otherwise `heocr --download-model uvdoc_flat_int8`), so the photo was read as the sheet lies;
  - `ocr_table_amount_marks` (page flag and count in `signals`) counts scanned table cells marked `table_cell_amount_unsure`. The ink suggests a missing or conflicting leading sign or an omitted decimal point. The cell retains the OCR text. The warning does not verify the other amounts.
  - `ocr_numeric_edge_prose` marks a page where the reader returned a paragraph above or below a scanned number table to text. The page signal of the same name counts the OCR lines released by this check, including any heading that went with them.
  - `ocr_tables_below` (page flag, with `ocr_numeric_grid`): the page's number sheet was two or more tables below each other, each with the first one's column names printed again over its columns, under a title. Each is a table block of its own, and title lines outside the grid are text blocks between them;
  - `ocr_sheet_for_stacked_rows` (page flag, with `ocr_numeric_grid`): the ordinary reading put several rows of a printed number table into one row, with three or more figures and hardly any words in each of two of its cells, and the page has no other table, so it was read again as one number sheet. That reading stays only when its table has more rows, none of them stacked, and the page keeps 90% of the letters and digits;
  - `ocr_pieces_for_misread_tables` (page flag, with `ocr_photo_pieces`): a scan whose ordinary reading reported four or more table cells it misread, or 8% of the filled ones (`table_cell_garbled`, `table_cell_not_a_number`), or when a table without lines came out column by column, and was read piece by piece instead; the ordinary reading's entries for it are not in the record. `table_figures_unconfirmed` (cell, line, block and page): a figure in a table of such a page that no second reading bore out; in a block flagged `ocr_rows`, whose lines hold several figures, `checks.figures_unconfirmed` names them (`line`: the line's place in the block, `text`); in a price list, the rows' own arithmetic decides where most of them multiply up; page signal `ocr_bracket_boxes`: boxes printed as "[X]" or "[ ]" that were put into the text by their ink; page signal `ocr_table_figures_unconfirmed`: the number of such cells and lines. Page signal `photo_in_pdf_dpi`: a PDF page that is one photo, read at the picture's own resolution (pixels per inch);
  - `ocr_rows` (block flag, with `ocr_photo_pieces`): two or more rows of a photo in a row whose pieces stand a clear gap apart, wider than a word space, as the cells of a table the detector did not take for one. Each row is still one line, joined with spaces and in the same order; only the block they fall in is new, and the text views keep its lines one to a line (`heocr.paragraphs`);
  - `handwriting_notebook` and `hw_page_lines` mark a page read between full-width notebook rules.
    `signals.hw_page_auto.gate` and `signals.handwriting_page.segmenter` are `notebook`. The latter
    signal group counts detected, read and unread lines. Each recognized line has an RTL text block
    in source coordinates. The optional NC reader records its licence in `producer.components`.
  - `ocr_numeric_grid` marks a page and table reconstructed from dense, repeated number positions. Cells contain unverified OCR with estimated boxes in page points.
  - `ocr_two_lists` (page flag): two numbered lists stood side by side on a scan, and are given as two tables, one after the other, not as one.
  - `ocr_numeric_headers` marks a page and table where the header pass grouped titles or column labels. `options.ocr.numeric_headers` records the setting when explicitly supplied or when a numeric grid is accepted. Merged cells carry `colspan` or `rowspan` and a box covering their grid positions.
  - `ocr_numeric_lattice` marks a page and table refined by the bundled lattice or a caller-supplied local replacement. The model digest is in `options.ocr.numeric_lattice_sha256`. The underlying `ocr_numeric_grid` flag remains present.
  - `ocr_numeric_lattice_unavailable` marks a page where no verified classifier was available. The reader retained the simple numeric grid. A caller-supplied file must still pass its digest and schema checks.
  - `hw_page_turned` (page flag; signal `hw_page_turn_degrees`, counter-clockwise, 90, 180 or 270): the handwriting page route read the page turned: the way print read it, or, when print chose no turn or did not read the page (force mode), a quarter turn in which the handwriting segmenter found far more long lines. Boxes are given back in the page's own coordinates. `hw_page_turn_degrees` alone, on a page print kept, records the turn its handwriting hypotheses were judged in.
  - `hw_page_turn_unchecked` (document flag): the handwriting segmenter could not be loaded, or failed, when a page's turn was to be checked with it, so a page of handwriting lying on its side may have been read as it stands.
  - `ocr_page_turned` (also set by the automatic numeric patch check or explicit `ocr_table_turns` before detection, or by `ocr_try_turns`, on by default: the page read badly as it stood and was read turned by `signals.ocr_page_turn_degrees`, counter-clockwise, 90, 180 or 270; boxes are given back in the page's own coordinates, and `width` and `height` are the page's as received);
  - cell flag `ocr_word_order`, and page signal `ocr_word_order_lines` (how many lines of the page's reading): Tesseract had read a Hebrew line with English in it left to right, and its words were put back in reading order from their boxes (`heocr.ocr.wordorder`);
  - `ocr_sign_unsure` (block flag): a "<" or ">" in the block was read by OCR, and its shape on the page or the way the text runs there was not clear, so it stands as read and may be turned round. Signs and brackets that were set by their shape are logged in `repairs` as `ocr_mark_shape`;
  - `ocr_plain_reread` (page and block flag; page signal `kept` or `rejected`): the page came out mostly unread and was read once more without ruled tables or layout steps, at 200 dpi. `kept`: that reading was clearly better and is the page now, so the ruled tables and second readings of the first reading are gone; `rejected`: the page is as it was;
  - `ocr_photo_straightened` (experimental `ocr_straighten_photos`: the image was turned before OCR, by `signals.ocr_photo_turn_degrees`, counter-clockwise; boxes are given back in the page's own coordinates, as upright rectangles around the turned ones, kept inside the page);
  - `ocr_pixel_lines_recovered` (isolated OCR confirmed new lines from unread pixel bands on a scan; the coverage key of the same name counts them);
  - `ocr_skipped_lines_read` (whole lines of a scan that Tesseract's page layout had passed over were found by the text detector, read by themselves and put in their place, or in the place of what had been read of them: a part, or the same line read less surely; the coverage key of the same name counts them);
  - `ocr_merged_rows_separated` (two rows of a scan that Tesseract's page layout had run together into one line were read apart; the coverage key of the same name counts such lines);
  - `ocr_line_unread` (a line of a scan, or the rest of a line of which only a part was read, was found by the text detector or as a row of ink that nothing read covers, but could not be read surely or had no place among the lines read; or two rows had been run together into one line and could not be read apart surely, and at least one of them was not found in the text; each has an `unread` entry of that name with its box, the coverage key of the same name counts them, and the page's status is `partial`);
  - `ocr_short_text_recovered` (short pieces of text, such as a figure alone in its column or a page number, that Tesseract's page layout had left out were read by themselves and put in their place; the coverage key of the same name counts them);
  - `ocr_short_text_unread` (marks that look like such a piece but whose readings do not agree; each has an `unread` entry of that name with its box, the coverage key of the same name counts them, and the page's status is `partial`);
  - `ocr_call_failed` (a page, and the document, where a Tesseract call failed or timed out; the page's `signals.ocr_calls_failed` counts them);
  - `latin_from_second_reading` (an aligned Latin run from the English page pass was confirmed by a stock Hebrew/English line read; `ocr.latin_runs_reread` counts the replacements);
  - `redaction_box` (cell flag; the table is flagged `table_cell_redacted`), in a ruled table found in the page's image: the cell holds a flat, dark filled box (a field blacked out). No reader sees the box. A cell with `redaction_box` and no text was redacted: it is neither blank nor unread, and Markdown and Word show `[redacted]` there, while `text`, CSV and XLSX hold only what is printed. With text, or with `layer_empty_with_ink` or `ocr_empty_with_ink`, the box covers part of the cell. A cell dark from edge to edge is not called redacted;
  - `redaction_box` (page flag): the scan under a partial OCR layer shows flat, dark filled boxes (fields blacked out) where the layer has no text; they hold no text and are not read (`coverage.redaction_boxes` counts them);
  - `from_image_region`, `layer_text_masked`, `repeated_image_text`.
- **Tables:**
  - `table_detector_ppdoclayout_plus` (the pinned PP-DocLayout_plus-L region detector ran on this page, including when it found no table);
  - `table_detector_heron_phone` (the opt-in region detector ran on this page, including when it found no table);
  - `table_native_lines_preserved` (a scan-form grid retained text corroborated by a native page read and an isolated crop; `ocr.native_lines_preserved` counts the added runs);
  - `ruled_table` (also on photos, when ruling lines close off the cells), `unruled_table` (on a text layer, or on an OCR page, whose Tesseract columns are given back in rows; its `ocr.duplicate_lines_dropped` counts a number read twice; on a dense number sheet `ocr.thin_words_dropped` counts the signs that OCR read in its ruling lines), `table_horizontal_rules` (its rows are told by horizontal lines, on a scan; the page has `ocr_horizontal_rule_tables`), `ocr_tables`;
  - `table_body_unruled` with `table_rows_unruled`: the table rules its header but not the rows of its body of numbers, so each text line of the body was made a row; those cells have no box, and a heading inside the body can span columns;
  - `table_short_number_rows` marks a native PDF table whose short final body was divided into rows using the ruled headings, line spacing, row labels and aligned figures. The page flag has the same name. Its entry in `signals` counts affected tables.
  - `table_number_body_split`: the table draws its column lines in the header only and its row lines beside the row labels only, so its body closed as one merged cell of numbers; each number stands alone in one row and one column of the grid and was given its own cell;
  - `scan_table_detected` (with `ocr_scan_tables`: the scan-table detector found this table on a scanned page, also with an open frame or partial rules, and its grid was made from the page's OCR words; `checks.scan_table.score` is how sure the detector was, with `--join-tables`, `checks.scan_table.link_logit` (a table at the head of a page, when the page before ended in one) is the detector's link-head logit that it goes on from that table, and where heocr's rules join nothing and the logit is at least 4.40, the two are joined with `table_continuation.basis` `scan_link`; where the rules joined the two and the logit is −12 or less, the join is undone and `checks.scan_table.rule_join_vetoed` holds the rules' basis; its cells have boxes, and it also carries `unruled_table` or `table_horizontal_rules`). The page has `scan_tables_found`, and `signals.scan_tables_found` lists the scores; `signals.scan_tables_grids_widened` counts closed grids of a table's inner cells only, read with the whole table instead. `scan_tables_unavailable` (page flag): the option was on but the detector file is missing;
  - `ocr_columns_no_table` (page flag: something the table finders took for a table was two columns of text beside each other; its lines are read as text, one column after the other. Never on a page where other tables remain)
  - `ocr_lists_in_columns` (page flag, with `ocr_columns_no_table`: a short list inside one of the two text columns, such as a kind and a number on each line, was given as a table where its lines stand; the text around it and its order are as without it);
  - `table_open_sides_inferred` (a raster table's outer edges were inferred from its lower rule and internal dividers);
  - `table_short_grid` (a raster table shorter than a ruling's least length, such as a single row: its upright lines were counted because they run from one long horizontal ruling to the next);
  - `ocr_grid_rectified` (the OCR route validated a perspective-corrected grid and returned its boxes in page coordinates);
  - `ocr_grid_cell_fallback` (isolated reads of a rectified grid failed validation, so the page was read without a grid mask);
  - `table_cell_sign_checked` (the readings of a one-figure cell disagreed on its plus or minus, and the mark's shape on the scan decided it), `table_cell_sign_unconfirmed` (they disagreed and the shape did not tell: the text keeps its reading, the readings are in the cell and in `unread`), `table_cell_figures_differ` (the line reader's figure differs from two readings that agree on another, or three readings hold three figures: nothing is chosen, the cell is also `table_cell_unconfirmed` and named in `unread` with its readings);
  - Signed OCR cells with a leading sign can include `normalized_number` with `sign`, `digits` (including the printed decimal and grouping separators) and `unit` (empty when absent). `readings[].text` preserves the underlying OCR. The ink of a sign cannot verify a changed numeric value.
  - Positioned glyphs can settle the sign or unit order of a standalone amount in a native PDF table. Changes are logged as `pdf_cell_sign_order` or `pdf_cell_amount_order`, and the original inverse-bidi reading is retained in `readings[]` under `pdf_text_layer`. A corrected signed amount includes `normalized_number`.
  - With the optional number-omission check and a document time limit, each page checks cells and regions with evidence of signed amounts or units first. A cell flag or a located `unread` entry of `number_check_not_run` identifies candidate ink left unchecked.
  - `table_cells_ink_unread`, `table_cell_unconfirmed`, `table_cell_garbled`, `table_cell_not_a_number`, `faint_ink_read`, `number_read_at_half_resolution`, `merged_above`, `span_capped`.
- **Numbers:**
  - `number_read_by_number_model`, `numbers_from_second_reading`;
  - `number_disagreement`, `numbers_unconfirmed`, `numbers_not_checked`, `numbers_read_with_main_model`;
  - `number_possibly_missed` (experimental `ocr_flag_numbers`: on a scanned table cell where a second reading finds more numbers than the text holds; the cell's `readings` keep both, and its text is unchanged), `number_flags_capped` (a page had more regions of unread ink than are asked about), `number_flags_unavailable` (the document: no usable second model);
  - `line_reader_unavailable` (document flag: a scan was read by Tesseract alone, because the file of the line reader is not installed)
  - `print_line_reader_unavailable` (document flag: the line reader of old, literary and pointed print, a download, is not installed; literary and pointed print were read by Tesseract alone)
  - `table_line_reader_unavailable` (document flag). HeOCR could not obtain or open the table reader, so the page reader read the cells. `producer.missing_readers` gives the model download command even when the file is present but cannot be opened.
  - `modern_line_reader_for_print` (document flag: without that reader, old print was read by the bundled modern line reader in its place)
  - `pointed_line_reader_unavailable` (document flag: the line reader of pointed print, `heocr-reader-pointed`, a download, is not installed; pointed print was read by the print line reader in its place)
  - `pointed_line_reader_outdated` (document flag: only an earlier release's `heocr-reader-pointed` is installed, and the current one could not be downloaded: offline mode, a time limit or a failed download. Pages read by OCR were not probed for vowel marks; `heocr --download-model pointed` updates it)
  - `pointed_lines_reread` (document flag: the pointed line reader, when installed, read the marks of lines on some page. With the default model, in a document not switched to the pointed model by the sample of its pages (`model_route.reason` `sustained_vowel_marks`), every page read by OCR is probed: five of its lines with at least three Hebrew letters, spread over the page, are read by the pointed reader. Marks appear when those readings hold at least 30 Hebrew letters of which at least 20% carry a vowel, or when two of them have three pointed letters each. Then every OCR line of the page, as the page settled it, gets its marks from the pointed model's frames: they are decoded forced to write that line's Hebrew letters in order, with marks free in front of each letter (spaces, signs and figures where the frames have them; characters the model has no class for pass through), and each letter whose surest frame is at least 0.3 gets the surest legal mark of each kind (one vowel, dagesh, shin or sin dot, rafe, meteg; none Hebrew does not put on that letter), each at a sureness of at least 0.3. A line whose letters score under ln 0.5 on average (the log of each letter's surest frame, counted at least ln 0.01), or that the frames cannot carry, stays as first read. This step changes no letter, space, sign or figure and does not use the pointing prior. Then the pointed reader's own reading of a line replaces it where that reading's confidence beats the first reading's by more than 0.05, is at least 0.9, and holds as many Hebrew letters give or take one, and where no figure changes and no comparison sign is lost. Where marks do not appear the page reads as without the pointed reader, including the older rule: lines in which the modern line reader saw niqqud get their marks the same way. The page signal `ocr_pointed_lines` gives the probe's counts (`probe_lines`, `probe_letters`, `probe_density`, `probe_marked_lines`) and the lines' (`lines`, `lines_constrained`: lines that got the model's marks, `lines_left`, `marks_added`, `mean_align`: the mean line score, `lines_arbitrated`: lines taken whole from the pointed reader) on each page where marks appeared. Experimental, for development reads only, on pages where marks appeared: with `options["crnn"]["pointed_letters"]` (or the environment variable `HEOCR_POINTED_LETTERS`) set to `"keep"`, no line is taken whole, so letters never change; set to `"union"`, neither is one, and a letter also gets the modern line reader's own dagesh where both readings have that letter, never on het or ayin or a letter with a dagesh or rafe (the signal counts `dagesh_added`))
  - `pages[].signals.ocr_line_reader_refused` gives the effective page `model` and a `reason` when Automatic or an explicit line-reader request cannot use its matching reader.
  - `number_readers_differ` (with the line reader of scans or `crnn_model`: Tesseract and the line model read different figures in a line or a table cell; the text has the model's, and the block's `checks.number_readings` has both);
  - `digit_groups_suspect`, `digit_groups_confirmed`.
- **Repairs:**
  - `brackets_mirrored`, `brackets_kept_valid_as_read`, `rtl_brackets_unverified`;
  - `bullet_symbol_mapped`, `font_cp1255_shifted`, `unmapped_characters`;
  - `font_digits_contradict_text_map` (page flag): a PDF font's own character map contradicts its text map for digits, as in Word 2007 and 2010 "Save as PDF". Each digit it draws is read from its glyph's outline (repair `font_digit_glyphs`; a glyph that is no digit of the font, such as a slash decoded as 8, takes the font's own character for it) or, where the outline fits two digits, by OCR of its number (`font_digits_by_ocr`); a digit neither settles is U+FFFD and counted in `text_layer_unmapped_glyphs`, and the page stays on its layer. Page signals: `text_layer_misdrawn_digits` (digits drawn by such fonts), `misdrawn_digits_by_glyph`, `misdrawn_digits_by_ocr`, `misdrawn_digits_unresolved`, `misdrawn_digit_crops` (numbers read on their own crop), `misdrawn_digit_tokens_capped` (numbers past the page's limit of such reads).
- **Limits:** `page_limit_reached`, `time_limit_reached` (the rest is in `unread`).
- **OCR engine:** `tesseract_unavailable` (OCR was needed, and Tesseract is not installed or does not start; `unread` lists what was not read for it. A single line may still be read by another reader).
- **OCR model:** `bundled_model_unavailable` (a model asked for by name that the release wheel bundles is absent, as in the GitHub install, so OCR falls back to stock Tesseract when available); `routed_model_unavailable` (the same for the default model and for an auto-selected one, named by `ocr.model_route.unavailable`).
- **Office and web:**
  - `hidden_text_dropped`, `white_text_dropped`, `hidden_rows_read`, `hidden_columns_read`, `hidden_sheets_read`, `hidden_slides_read`, `hidden_slides_not_read`;
  - `converted_by_libreoffice`;
  - `html_archive_root` (the first HTML part of a saved browser archive was read locally, with no other parts fetched or opened),
  - `html_nesting_flattened`, `group_depth_flattened`;
  - `site_menu`, `site_footer_menu`, `browser_print`.
- **Furniture and structure:** `page_furniture`, `columns_were_page_furniture`, `section_number_joined`.

## `unread`: what was not read, and why

Each entry has:
- a `scope`: `document`, `page`, `block`, `line` or `part_line`. The last two describe a line or a smaller
  region of one line, respectively;
- a `reason`;
- where possible a `page` and a `bbox`;
- a human `detail`;
- for `number_possibly_missed`, `readings`: each model's reading at the flagged word (`model`, `text`, `confidence`).

Reasons are an open list. Those in use:

| Reason | When |
|---|---|
| `format_not_supported` | A format with no route, such as a generic ZIP archive |
| `email_too_large`, `email_unreadable`, `email_body_not_read` | The message exceeds the limit, is damaged, or lacks a supported body |
| `email_attachment_limit`, `email_attachment_not_read`, `email_embedded_object`, `email_image_limit` | A limit, unsupported object or incomplete attachment reading |
| `pdf_encrypted`, `pdf_unreadable`, `docx_unreadable`, `xlsx_unreadable`, `pptx_unreadable`, `html_unreadable`, `image_unreadable` | A file that does not open or parse |
| `office_text_only` | The Mac text reader cannot preserve tables, notes or fields. When it detects embedded pictures, the same warning uses `image_not_read` and explains both losses. |
| `converter_unavailable`, `conversion_failed`, `conversion_timeout` | LibreOffice missing, refusing the file, or stopped at its time limit |
| `ocr_route_unavailable`, `ocr_failed`, `ocr_found_no_text`, `ocr_short_for_ink` | Tesseract missing or failing, or a page whose ink OCR did not read. A photo whose words average a confidence under 70 has it too. On a photo read piece by piece (`ocr_photo_pieces`), `ocr_short_for_ink` is about the text that was found, not the ink: at least a tenth of it, by length, gave no words or only doubtful ones |
| `ocr_skipped_no_ink` | OCR is enabled, and a standalone image or frame has next to no ink and no marks shaped like letters or digits. A page with a few of them, such as a page number, is read (page signal `few_text_marks`: how many) |
| `ocr_call_failed` | Tesseract calls that failed or timed out (a second reading, a check, a cell), counted for the document: what they would have read is missing |
| `ocr_line_unread` | A line of a scan, a title or the rest of a line, that the page layout left out and that could not be read surely: its box is given (`scope` `line`). On an image of one line, also a line whose handwriting reading was refused (`signals.handwriting_lines.veto`) though it held more than the print reading that stays. Also two rows that the layout ran together into one line and that could not be read apart surely: the box covers what was not found in the text, and what stands in the text there is not to be trusted. A lost row can also go unlisted |
| `ocr_short_text_unread` | A short piece of text on a scan, outside every line and table, that could not be read surely: its box is given (`scope` `part_line`) |
| `image_region_not_read`, `image_region_too_small`, `image_region_no_text_found`, `image_region_ocr_low_confidence` | Image regions on text-layer pages |
| `image_not_read`, `image_too_small`, `image_too_large`, `image_blank`, `image_no_text_found`, `image_ocr_low_confidence`, `image_format_not_supported` | Embedded images and image files |
| `number_possibly_missed` | Experimental `ocr_flag_numbers`: a second read of ink outside recognized words finds a possible missed number. Each word gets a `part_line` entry with its own `page` and `bbox` in the record's page frame. The primary text stays intact. The command line reports these entries on stderr and Markdown omits them. |
| `table_row_ink_unread` | A table row with ink in its cells that OCR read none of |
| `table_cell_ink_unread` | On a scan with another program's OCR text layer, a table cell that is empty in the text although the image shows ink there: a word or number that OCR missed, a mark, a stamp or handwriting (cell flag `layer_empty_with_ink`). One entry per cell, with `scope` `block`, the cell's box, and its row and cell number counted from 1. The page's status does not change |
| `table_cell_unconfirmed` | A scanned table cell whose two readings disagree, neither confident, or whose figure the readings disagree on (`table_cell_figures_differ`); the readings are in the cell. Also a broad mark read as a short label that the line reader does not confirm, or a thin letter or bar read from a straight line across the cell. Either can be a pen mark |
| `table_cell_amount_unsure` | The detail names the row, column and mark to check against the scan. The box locates the cell. |
| `table_cell_sign_unconfirmed` | A scanned table cell of one figure whose readings disagree on its plus or minus, where the mark's shape does not tell; the detail names the readings |
| `checkbox_state_unsure` | A printed tick box found with `ocr_tick_boxes` whose state is not clear: the text has no sign for it |
| `handwriting_line_unsure` | A line whose text comes from the handwriting reader although its image may hold no handwriting: the text is kept and may be made up |
| `digit_boxes_unsure` | A number written one digit to a box, found with `ocr_digit_boxes`, whose readings do not agree: the text has only what OCR made of the boxes |
| `table_cell_garbled` | A scanned table cell OCR read as letters and marks no cell holds (a final letter inside a word, ₪ against a letter, digits fused with letters) |
| `table_cell_not_a_number` | A scanned table cell read with no digit in a column whose other cells mostly hold numbers |
| `table_figure_unconfirmed` | A table cell on a photo with one or two digits that no second reading bore out: the cell is empty, and the entry has its place and what was read |
| `text_layer_unmapped_glyphs` | The PDF text layer has glyphs without recoverable Unicode and whole-page OCR did not supply a complete reading. The page signal of the same name counts them. `text_layer_collapsed_glyphs` counts the subset detected when different visible glyphs repeatedly decode to a question mark. Text read from the layer shows U+FFFD in place of an unresolved glyph. |
| `ocr_layer_damaged` | The page was read from a hidden OCR layer in which several Hebrew words hold signs no Hebrew word has. OCR was off or missing, or its reading was no better. The detail counts the words. |
| `pdf_outlined_heading_unread` | A row of filled, letter-like PDF outlines above body text may be a missing heading. The unread entry locates the row in the page frame. The page is partial, and `outlined_headings_unread` counts the rows. |
| `pdf_page_unreadable` | A PDF page that can't be loaded or rendered: it has no text, the detail says why, and the other pages are read. The page flag has the same name |
| `pdf_page_no_text` | A PDF page produced no text and has no more specific page diagnostic. Every PDF page without text gets a page flag of this name. The document flag `pdf_pages_without_text` summarizes their presence. |
| `rotated_text_not_read` | Characters drawn at an angle other than vertical |
| `image_region_line_incomplete` | The box locates a raster text line whose visible ink or ending could not be confirmed |
| `layer_scan_line_unconfirmed` | On a page with an OCR text layer over its scan, a short word or light text on a dark bar that the layer lacks and that no confident line read confirmed (or that a row or time limit left unread), and that the reading of the rest of the scan does not cover either. `scope` `line`, with its box; the text is left out, the page's status is `partial`, and the page is not flagged `ocr_short_for_ink` for it |
| `text_outside_page` | Characters drawn outside the page's visible box |
| `text_clipped_off` | Characters that the page's own clipping paths hide, as where a program draws a whole long page on every PDF page and shows one part of it on each. A viewer doesn't show them, so they are not in the text |
| `html_rendered_by_script`, `html_too_large`, `html_truncated` | A web page filled in by JavaScript, or over a limit |
| `page_limit`, `sheet_truncated`, `merges_not_applied`, `sheet_missing`, `sheet_not_read`, `slide_missing` | A limit reached, or a part missing |
| `hidden_slide_not_read` | A PowerPoint slide hidden in the presentation, left out as PowerPoint leaves it out of a print or export; `pptx_hidden_slides` reads it |
| `off_slide_title` | A single-paragraph PowerPoint title inherits a box entirely above the slide, with at least its own height of clearance. Its text is left out. |
| `time_limit` | The document's time limit (`time_limit`) was reached: the pages, frames or embedded images not yet read |
| `chart_not_read`, `smartart_not_read`, `xlsx_drawing_not_read`, `embedded_content_not_read`, `docx_altchunk_not_read` | Charts, drawings and embedded objects |

The CLI prints unread entries to stderr unless `--quiet` is set. A successful export returns exit status 0 even when the record has unread entries.

On mixed PDF pages, `coverage.image_regions_partial` counts regions with a localized omission or an uncertain raster line. `coverage.selection_safe` is false when a page has unread content or needs OCR for its image regions.

When a kept OCR layer is short for its scan's ink, the rest of the scan is read around the layer (`coverage.layer_scan_rest_read`, blocks flagged `layer_scan_rest_read`), and `ocr_short_for_ink` is reported only if `coverage.layer_scan_ink_outside_after_ocr`, the share of the scan's dense ink still outside every line, stays at 10% or more, or a row stays unread. The page is read once from its rendering, so a scan drawn twice (a sharp scan over a coarse copy) is not read twice, and an image drawn over the scan is read with it (`coverage.image_regions_in_layer_scan_rest` counts these, within `image_regions_no_ocr_needed`). A flat, dark filled box on paper in that rest (a field blacked out on the scan) is not read: OCR would give a symbol or two for it. The page is flagged `redaction_box` and `coverage.redaction_boxes` counts them; such a box counts as covered in `coverage.layer_scan_ink_outside_after_ocr`.

What is **no loss** is counted in `coverage`, not listed here: an image region whose text is already in the layer (`image_regions_text_in_layer`), a blank one (`image_regions_blank`), the scan under a kept OCR layer (`image_regions_layer_scan`), and a repeated image (`image_regions_repeated`).
