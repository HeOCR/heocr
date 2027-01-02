# heocr

**🌐 Website: [heocr.org](https://heocr.org)**

**An open pipeline for getting Hebrew text out of documents.**

`heocr` looks at a document and works out what it is: its format, and for a PDF the state of each page's text layer. It then sends each part to the right tool:
- the text layer, where it can be trusted;
- our own readers for office files and web pages;
- OCR, where the text exists only as an image.

Every decision is recorded in the output. Text that heocr knows it could not read is reported in `unread`; OCR can also miss text without noticing.

The [measured OCR models](#automatic-ocr-routing) are available on Hugging Face and Zenodo.

Optional integrations for Hebrew scans include the [Docling OCR plugin](integrations/docling-heocr/), the [OCRmyPDF plugin and Paperless-ngx setup](integrations/ocrmypdf-heocr/) for searchable PDFs, and the [OCR-D processor](integrations/ocrd-heocr/) for PAGE-XML workspaces.

<div dir="rtl">

## עברית

**heocr** הוא צינור פתוח להוצאת טקסט עברי ממסמכים: PDF, קובצי Word ו־Excel, דפי אינטרנט ותמונות. הטקסט מוחזר בסדר קריאה נכון, ומה שלא נקרא מדווח ולא נעלם בשקט.

התקנה: `pip install heocr`, וגם Tesseract עם מודל השפה העברית (`heb`) כדי לקרוא סריקות ותמונות. פרטים ב[מדריך למשתמש](docs/guide.md#install).

לעדכון הריצו `pip install -U heocr`. לביטול הבדיקה היומית ב־GitHub הגדירו `HEOCR_NO_UPDATE_CHECK=1`.

הריצו `heocr tender.pdf` כדי לראות את הטקסט במסוף. כדי לשמור קובץ בתיקייה הנוכחית הריצו `heocr tender.pdf -o tender.txt`.
לקובץ יחיד תנו שם קובץ מלא. לכמה קבצים תנו שם תיקייה, למשל `heocr a.png b.pdf -o out/`. לעמוד באנגלית הוסיפו `--ocr-lang eng` עם נתוני השפה האנגלית של Tesseract.

בסריקה מנוקדת או בטבלה ייתכן שתתבצע הורדת מודל בשימוש הראשון. לעבודה ללא רשת הגדירו גם `HF_HUB_OFFLINE=1` וגם `HEOCR_NO_UPDATE_CHECK=1`.
אם לא התקבל טקסט, חפשו הודעת `unread` במסוף גם אם הפקודה הסתיימה בהצלחה.

המשך התיעוד באנגלית: [Quickstart](#quickstart) ו[פורמטים ונתיבים](#formats-and-routes).

</div>

## Quickstart

```sh
pip install heocr
```

Upgrade with `pip install -U heocr`. The CLI and Python extraction API share one optional, anonymous check for a newer stable GitHub release every 24 hours. The check sends no document, path, user ID or installed version. GitHub can see the connection IP. A notice goes to stderr. The update check never installs software. Set `HEOCR_NO_UPDATE_CHECK=1` before running either interface to disable the request entirely. Imports and OCR work offline.

HeOCR turns off ONNX Runtime telemetry before loading it. If your application loads ONNX Runtime first, set `ORT_DISABLE_TELEMETRY=1` before starting Python. The runtime can queue a usage event as soon as it loads.

With [Tesseract](docs/guide.md#install) and its Hebrew language data installed, that is all. The wheel includes the default Hebrew recognizer ([Modern MEASURED](#automatic-ocr-routing)), the text detector that reads photographs, the network that flattens photographed sheets, the line readers of scans and of old and literary print, the handwriting line reader, and the detector that finds tables on scans. On the first eligible modern table, HeOCR downloads a [16.9 MB cell reader](https://huggingface.co/HeOCR/heocr-reader-table) and verifies its SHA-256. Set `HF_HUB_OFFLINE=1` to use only local models. The bundled reader remains available when the download is unavailable. The release wheel is about 97 MB. The modern line reader is on by default for ordinary scans. Use `--no-ocr-line-reader` or Python's `ocr_line_reader=False` to read with Tesseract alone. An install from the GitHub repository (`pip install git+https://github.com/HeOCR/heocr`) does not include these files: it warns and falls back to installed stock Tesseract. See the [user guide](docs/guide.md#install) for setup.

```python
import heocr

doc = heocr.extract("tender.pdf")   # a path or the file's bytes; any format below
doc.text        # plain text in reading order; notes, headers, footers and navigation follow the body
                # (a table is one line per row, its cells joined by " | ", in reading order)
doc.markdown    # headings, numbered sections and tables kept
doc.to_json()   # the heocr_document.v1 record: every block with its route, tool and flags
heocr.write_docx(doc, "tender.docx")  # a Word file: right to left, headings, lists, tables, page breaks
heocr.write_xlsx(doc, "tables.xlsx")  # the tables: a sheet each, spans merged, text as read
doc.unread      # what was not read, and why
```

```sh
heocr tender.pdf                      # text to standard output
heocr tender.docx -o tender.md        # the output suffix selects the format
heocr scan.pdf -o scan.docx           # a Word file, for reading and editing in Word
heocr scan.pdf -o tables.xlsx         # the tables as a workbook
heocr scan.pdf -o t.csv               # one table: t.csv; several: t-1.csv, t-2.csv, ...
heocr page.png --ocr-lang eng         # English print, with Tesseract English data installed
heocr scan.pdf -f json --ocr-lang heb+eng
heocr report.pdf --no-ocr             # never run OCR; pages that need it are reported unread
heocr report.pdf --force-ocr          # read every page by OCR, ignoring its text layer
heocr a.png b.png c.pdf -o out/       # several files in one call: out/a.txt, out/b.txt, out/c.txt
```

A one-line image of handwriting is read by the bundled handwriting line reader when the print readers read it badly ([handwritten lines](docs/guide.md#handwritten-lines); `--no-handwriting-lines` turns this off). Image-only pages can also use the [experimental opt-in Kraken handwriting route](docs/guide.md#experimental-handwriting-ocr) with local pinned weights.

For one input, give `-o` a file name in an existing folder. Relative paths start in the directory where you run the command. For several inputs, `-o` names a folder that HeOCR creates if needed. Use `-f markdown` to choose the format for the whole batch. An unrecognized file suffix defaults to plain text.

The CLI prints each `unread` entry on stderr (`-q` silences them). Invalid command syntax (for example, `-f txt` instead of `-f text`) exits with 2. The CLI exits with 1 if it cannot open a file or a requested layout export lacks coordinates. It also exits with 1 when a document needed OCR, OCR could not start (Tesseract is not installed, for example) and nothing was read. Any other document read only in part, or not at all, exits with 0, and its `unread` entries say why.

## hOCR and ALTO for digital collections

```sh
heocr page_001.jpg --format hocr -o page_001.hocr
heocr page_001.jpg --format alto -o page_001.xml
```

In Python, call `doc.to_hocr("page_001.jpg")` or `doc.to_alto("page_001.jpg")` on the result of `heocr.extract`. Both return Unicode strings. Write them as UTF-8. The CLI also recognises `.hocr` and `.alto.xml` automatically.

[hOCR](https://kba.github.io/hocr-spec/1.2/) and [ALTO 4.4](https://www.loc.gov/standards/alto/) keep the document's reading order and logical Hebrew text. Boxes use pixels from the top left of the oriented image or a PDF render at up to 300 dpi. The CLI fits words to ink within each line. Word boxes are estimates when ink touches or when you omit the original path or bytes in Python. Use paged inputs with coordinates.

- **[FromThePage](https://content.fromthepage.com/project-owner-documentation/uploading-transcriptions-or-ocr-transcripts-with-page-images/)** — Zip each image with its matching ALTO XML (`page_001.jpg` and `page_001.xml`). Select **Import Text** when uploading the ZIP.
- **[Omeka S](https://github.com/Daniel-KM/Omeka-S-module-IiifSearch#readme) and [Mirador](https://omeka.org/s/modules/Mirador/)** — Attach the image and matching XML to the same item. Enable IIIF Server and IIIF Search, then open the item's IIIF manifest in Mirador and check a search highlight against the image. Confirm support for ALTO v4 on your installation before importing a collection.

## Photos of pages

heocr reads a photographed page piece by piece, with a small text detector that finds the lines and table cells, and turns sideways pages upright. The detector's file is in the wheel; an install from GitHub lacks it, reads photos the ordinary way and says `photo_detector_unavailable` (`heocr --download-model ppocrv5_mobile_det` adds it). See [the guide](docs/guide.md#photographed-pages).

## What a default run uses

The PyPI wheel reads page images with these parts by default.

| Part | Photos of pages, also inside PDFs | Scans, and images in documents |
| --- | --- | --- |
| **Finding the text** | PP-OCRv5 mobile detector, by PaddlePaddle (`ppocrv5_mobile_det.onnx`, in the wheel) | Tesseract's page segmentation; heocr finds the short pieces it leaves out |
| **Bent sheets** | UVDoc (`uvdoc_flat_int8.onnx`, in the wheel) tells how a curled or steeply seen sheet lies; it is also read flat, and the surer reading stays | — |
| **Which way up** | heocr's own classifier (`orient-v1.onnx`, in the package); the four quarter turns if the page still reads badly | The four quarter turns, when a page reads badly |
| **Reading the letters** | `heocr-tess-modern-v1.0` (in the wheel), run by your Tesseract; heocr first levels each line and evens out the light | Tesseract lays out the scan and reads it with Modern MEASURED; `heocr-reader-modern-v1.1` rereads the lines it can handle |
| **Numbers** | Doubtful ones are cut out and read again by the same recognizer and by Tesseract's `eng` model | Read a second time with Tesseract's `eng` model |
| **Order of the text** | heocr's rules: columns from the right, an open book's right page first | Tesseract's order and heocr's rules; heocr reads the two pages of a PDF spread one after the other. On scans a small order network (`order.onnx`, in the package) puts the lines in order, the rules where it is unsure; `--reading-order rules` leaves it to the rules |
| **Tables** | heocr's rules: rows and columns from the places of the pieces | heocr finds ruled tables and reads them cell by cell; a small detector (`scan_tables.onnx`, in the wheel) finds tables with an open frame or only some of their lines, and `--join-tables` joins a table that goes on to the next page; a page whose tables come out misread is read again as a photo is |
| **Signs and boxes** | heocr sets "<", ">" and brackets by their shape on the page, and reads "[X]" and "[ ]" | The same signs; tick boxes, numbers written one digit to a box, and print under coloured stamps |

A PDF page with a good text layer, and an office or web file, is read by heocr's own code with no model. The record's `producer` names the heocr version, the Tesseract version, the recognizer and the photo detector, each model with its SHA-256. The classifier is part of heocr itself.

## Automatic OCR routing

When no model is named, raster Hebrew with sustained vowel marks is read with
the pointed model, which is in the release wheel. heocr samples up to three pages before
reading (first, middle and last) and needs five marked lines, at least a third
of those checked. `options.ocr.model_route` then says `sustained_vowel_marks`
and names the requested default model. On first use, pointed print fetches its
own v2.0 line reader (18.3 MB) from Hugging Face and checks its SHA-256.
Offline or under a time limit,
HeOCR uses local files only: v2.0 if it is there, otherwise the bundled print reader. The older v1.0 and v1.1 files are no longer used. Use `--no-ocr-pointed` or `ocr_pointed=False`
to keep the default model and skip both.

Use `heocr --download-model fullypointed` once, then `heocr book.pdf --ocr-pointed fullypointed`
or `heocr.extract("book.pdf", ocr_pointed="fullypointed")`. For scans of pages that are pointed throughout. On partly pointed pages it can leave marks out. For those, and for phone photos, keep the default reader.
This selects [heocr-reader-fullypointed v1.0](https://huggingface.co/HeOCR/heocr-reader-fullypointed)
only where HeOCR already reads pointed print. Detection stays the same. If the file is unavailable,
HeOCR flags it and follows the usual pointed route.

The sample misses most phone photos and pages that point only some words. So when it
finds no sustained marks and the pointed line reader is installed
(`heocr --download-model pointed`), heocr also reads five lines of every page with
that reader, and where vowel marks appear it reads every line's marks from it. The
letters stay as first read, except on a line where the pointed reader is clearly
surer: that line is taken from it whole. The page signal `ocr_pointed_lines` gives
the counts.

Automatic routing is experimental. Opt in with `--ocr-model auto`, or name a
print kind. The four measured models are in the release wheel, so neither needs
a download:

```sh
heocr scan.pdf --ocr-model auto
heocr book.pdf --ocr-model old-print
```

In Python, pass the same selector to `heocr.extract("scan.pdf", ocr_model="auto")`.
On eligible OCR pages, Automatic uses the line reader for the chosen model.
Each print kind's 5.7 MB Tesseract model and the line reader they share are in
the release wheel. To prefetch the additional readers for offline use, run
`heocr --download-model pointed` and `heocr --download-model heocr-reader-table`.
HeOCR verifies each file against its pinned size and SHA-256 digest. On an Apple M4 core the modern line reader adds about 0.5 to 1 second
per scan page. See the [guide](docs/guide.md#the-line-reader-of-scans).

| Manual selector | Hugging Face release | Zenodo DOI |
| --- | --- | --- |
| `modern-documents` | [heocr-tess-modern v1.0](https://huggingface.co/HeOCR/heocr-tess-modern/tree/d3a9c4214bfd04ff9701e724057853d272703c92) | [10.5281/zenodo.24615080](https://doi.org/10.5281/zenodo.24615080) |
| `old-print` | [heocr-tess-oldprint v1.2](https://huggingface.co/HeOCR/heocr-tess-oldprint/tree/57d1addb7dd5bfc4c1ef94c0862f4a75990a75ba) | none yet |
| `modern-literature` | [heocr-tess-literature v1.1](https://huggingface.co/HeOCR/heocr-tess-literature/tree/ccac07846d66dcf6d408df3633a561916ea0b6b8) | none yet |
| `pointed` | [heocr-tess-pointed v1.0](https://huggingface.co/HeOCR/heocr-tess-pointed/tree/729d1dd7202b29dae8985bcaa229788aa13c0256) | [10.5281/zenodo.24620184](https://doi.org/10.5281/zenodo.24620184) |

The model cards describe the held-out measurements for the individual weights.
Automatic uses modern documents for born-digital inputs. For scans, it checks
for sustained niqqud, then compares the documents, literature and old-print
probe scores. A clear winner routes directly. A close three-way probe matches
the nearest calibrated domain profile. The final decision is in
`options.ocr.model_route` and each OCR block records its effective route in
`ocr.model_route`. When a model is substituted, the record gives the requested
and effective models and the reason. Versioned model names such as
`heocr-tess-modern-v1.0` work alongside the old IDs, which show a deprecation notice.
See the [Automatic routing guide](docs/guide.md#automatic-routing-for-the-app).

## Opt-in routes and profiles

Use the default for routine reading. Choose an option below when the document
needs a different route.

| Document or goal | Option |
| --- | --- |
| Angled phone photo that reads badly by default (photos need no option) | [`--profile phone-specialist`](docs/guide.md#phone-specialist-profile) uses local modern_v1 and guarded perspective correction. |
| Scanned page with columns, mixed-direction lines or possible tables | [`--ocr-layout v1`](docs/guide.md#geometric-ocr-layout) enables geometric OCR layout. |
| Borderless table in a text-layer PDF | The [`heocr[tables]` extra](docs/guide.md#learned-tables-extra) enables TableFormer through Python with pinned local weights. |
| Form fields, checkboxes and groups | [`-f forms`](docs/guide.md#structured-form-output) writes an `hdoc_form.v1` array. |
| Historical Hebrew scan | [`--ocr-router v2 --ocr-old-print-model PATH`](docs/guide.md#historical-print-with-router-v2) tries the pinned local specialist when the page qualifies. |
| Experimental hosted OCR | [Haiku hybrid](docs/guide.md#haiku-hybrid-ocr) is parked for launch. `--ocr-hybrid haiku --ocr-hybrid-dry-run` estimates cost locally. |

See [which flags for which document](docs/guide.md#which-flags-for-which-document)
for setup, capture overrides and route limits.

## Formats and routes

The format is decided from the content, never from the file name. The file name is never recorded.

| Input | Route | Notes |
|---|---|---|
| **PDF**, page by page | The text layer, read with our own right-to-left line building, ruled and unruled tables, page furniture (running headers and footers) and repairs. | Each page gets a class from its signals; see the class table below. |
| | Region OCR for images on text-layer pages. | Ruled tables inside such images are read cell by cell. |
| | Whole-page OCR for scans. | Ruled tables are read cell by cell. |
| | Spreads (two pages side by side) are read as two, the right half first in RTL. | A web page printed from a browser has its site menu given the `navigation` role. |
| **DOCX** | Our own WordprocessingML reader. | List numbering, tables, footnote and endnote links (including in cells), explicit bidi runs, and OCR for embedded images. Hidden and white text is dropped and flagged. |
| **DOC, RTF, ODT** | LibreOffice converts to DOCX (optional, see below), then the DOCX reader. | |
| **XLSX** | Our own reader: each sheet is a table of the rows and columns that hold a value. | Sheet order and cell text direction, formatted numbers and dates from cached values, and cell comments. Hidden sheets, rows and columns are read and flagged. |
| **ODS, XLS** | LibreOffice converts to XLSX, then the XLSX reader. | |
| **PPTX** | Our own reader: slides in order and shapes in reading order by position. | Tables, inherited list labels, explicit bidi runs, speaker notes and OCR for pictures. |
| **ODP, PPT** | LibreOffice converts to PPTX, then the PPTX reader. | |
| **HTML** | The standard library's parser. | Encoding from the BOM, `<meta>` or windows-1255. Menus, page headers and footers get the role `navigation`. A page filled in by script is reported unread. Legislation's section numbers and margin headings are kept with their sections. |
| **Images** (PNG, JPEG, TIFF with all frames, GIF, BMP, JPEG 2000, WebP) | OCR, each frame a page. | DPI from the file, else 300 (flagged). |

PDF page classes:

| Class | What the page is | Route |
|---|---|---|
| T1 | A good text layer | Text layer |
| T2 | A text layer in visual order | Text layer, reordered (or OCR when words are drawn reversed) |
| T3 | A broken font mapping | Repairs; OCR for the codes left |
| T4 | Someone else's OCR layer | Ignored; OCR |
| T5 | An image with no text layer (a scan) | OCR |
| T6 | A text layer plus text drawn as images | Text layer, plus region OCR |

## Held-out results

Current public comparisons use registered held-out sets of real documents and captures. See the [HeOCR benchmarks](https://heocr.org/en/benchmarks.html) for the measurement scope and results. The GitHub install uses stock Tesseract by default.

**Historical handwriting baseline (heocr 0.2.0).** On 225 held-out handwritten lines by 10 writers, from ivrit.ai's [Hebrew handwriting OCR benchmark](https://huggingface.co/datasets/ivrit-ai/hebrew-handwriting-ocr-benchmark) (test split), every reader gets most characters wrong: heocr 83.1% character error [79.3, 88.0], stock Tesseract 75.4% [71.0, 80.4]. heocr 0.2.0 had no handwriting model; heocr 0.4.8.4 bundles one for one-line images.

## Pointed text (niqqud)

Stock Tesseract's `heb` can read some niqqud. The GitHub install falls back to this model by default. To select it explicitly, use `--ocr-model heb` (or `ocr_model="heb"`). For example:

```sh
heocr poem.jpg --ocr-model heb
```

```python
doc = heocr.extract("poem.jpg", ocr_model="heb")
```

Pointed-text support is planned.

## What the record tells you

For a consumer-oriented walkthrough, flag tables, and runnable recipes, see the [guide to consuming heocr output](docs/agent-guide.md).

- **Every block** carries its `source` (`text_layer`, `office_xml`, `converted_docx`/`xlsx`/`pptx`, `html` or `ocr`) and its `tool`. OCR blocks are `unverified`, with their engine, settings and confidence.
- **Roles:** body text is `body`. `header`, `footer`, `footnote`, `endnote`, `comment`, `textbox`, `navigation` and `notes` are kept in the record and out of the body flow.
- **Repairs** fix characters the source meant but its font or producer broke, such as reversed brackets, `ð` for `נ`, symbol-font bullets, private-use codes, reversed digit groups and digits whose font's text map swaps them. Each one fires only on evidence, and is logged with its counts. `--no-repairs` turns them all off: the output is then the extracted text, byte for byte.
- **Flags** say where the reading is a guess. For example:
  - `reading_order_unresolved_columns`: side-by-side text whose order is unknown;
  - `unruled_table`: a table inferred from layout alone, so its page is never `selection_safe`;
  - `ocr_short_for_ink`: ink that OCR left unread; on a photo read piece by piece, text that was found but could not be read.

### `unread`: what was not read, and why

Every entry has a scope (`document`, `page` or `block`), a reason, and where possible the page and a box. The main reasons:

| Reason | When |
|---|---|
| `format_not_supported` | A format with no route yet (EPUB, email, archives) |
| `converter_unavailable`, `conversion_failed`, `conversion_timeout` | LibreOffice missing, refusing the file, or stopped at its time limit |
| `ocr_route_unavailable`, `ocr_failed`, `ocr_found_no_text`, `ocr_short_for_ink` | Tesseract missing or failing, or a page whose ink, or on a photo whose text, OCR did not read |
| `image_region_*`, `image_*` | Image regions and embedded images: not read, too small, or low confidence. A region whose text is already in the layer, or that is blank, is no loss: it is counted in the page's coverage (`image_regions_text_in_layer`, `image_regions_blank`), not here |
| `table_row_ink_unread` | A table row with ink in its cells that OCR read none of |
| `table_cell_unconfirmed` | A scanned table cell whose two readings (`heb` and the number model) differ, neither confident, or whose figure the readings disagree on (`table_cell_figures_differ`); the readings are kept in the cell. Also a broad mark read as a short label that the line reader does not confirm, or a thin letter or bar read from a straight line across the cell. Either can be a pen mark |
| `table_cell_sign_unconfirmed` | A scanned table cell of one figure whose readings disagree on its plus or minus, and whose mark on the page doesn't tell; the readings are named |
| `rotated_text_not_read` | Characters drawn at an angle other than vertical. Vertical text (90 or 270 degrees: a margin note, a stamp's caption) is read as its own lines after the page's body, flagged `rotated_text` |
| `text_outside_page` | Characters drawn outside the page's visible box |
| `html_rendered_by_script` | A web page whose content is filled in by JavaScript; print it to PDF from a browser |
| `page_limit`, `time_limit`, `sheet_truncated`, `html_truncated`, `merges_not_applied`, `image_too_large` | A limit was reached (below) |
| `docx_unreadable`, `xlsx_unreadable`, `pptx_unreadable`, `html_unreadable`, `image_unreadable` | A file that does not parse |
| `chart_not_read`, `smartart_not_read`, `xlsx_drawing_not_read`, `embedded_content_not_read` | Charts, drawings, frames and embedded objects |

## Resuming a long PDF

The CLI saves each finished page when you request at least ten pages of a PDF.
After an interruption or a time limit, run the same command again. The message
on standard error tells you which pages are safe and where they are stored.
A changed file, engine version, model or option starts a new read. HeOCR runs
the document-wide checks again, so the output covers the whole request.
Give the reader enough time to finish at least one more page on each run.

These files contain private text and layout evidence. They stay in the local
user cache under `heocr/pdf-resume` and are removed after successful output.
The next CLI read clears abandoned files after seven days of inactivity.
Use `--no-resume` to skip saving and reusing pages. Short reads and Python
library calls do not save pages.

## Limits

Each limit, when reached, gives an `unread` entry or a flag:

- **pages or image frames:** 2,000 (`max_pages`);
- **time per document:** none by default; `time_limit` (seconds, `--time-limit`) is a safety net, checked before each page, frame and embedded image, and the step under way finishes;
- **input size:** 512 MB;
- **LibreOffice:** 180 s per conversion (`convert_timeout`); the conversion's processes are stopped;
- **HTML:** 64M characters, 2M elements, nesting depth 100 (flattened, with no text lost);
- **XLSX:** 2M cells per sheet;
- **PPTX:** group nesting depth 100;
- **cell spans:** 1,000;
- **renders for OCR:** 300 dpi, capped at 40M pixels.

What is not detected:

- **Pointed text in a kept OCR layer (0.1.0 and 0.1.1 only).** Some scans carry someone else's OCR layer with niqqud or cantillation, each mark in its own box, as Internet Archive's scans do. 0.1.0 and 0.1.1 keep such a layer but build its marks into separate pieces, so pointed lines come out fragmented. Fixed in 0.1.2. With an older version, convert those pages to images and read the images, which go through OCR.
- **A partial OCR layer:** a scanned page under someone else's OCR layer that heocr keeps is flagged `ocr_short_for_ink` when at least 10% of the scan's ink lies away from the layer's lines and rulings. A line or two missing from a full page's layer stays under that, and is not detected.

Read once:

- **A repeated image:** an image drawn again in the same document (a letterhead, a logo, a stamp) is read by region OCR where it first appears. Each later page gets a copy of that reading in its own box, flagged `repeated_image_text` and pointing to the first page (`checks.repeated_image`), with no OCR: every page keeps its text, as running headers do. A first reading that was empty or unsure repeats as counts (`image_regions_repeated`), not as new `unread` entries. The copy is made only where the page shows what the first page showed: the region's ink, outside the page's own text-layer characters, must match. Where something is drawn over the image or it is clipped differently, the region is read on its own page (`image_regions_repeat_differs`).

## Optional tools

The core runs without them. Without them, the parts that need them are reported in `unread`, never guessed.

- **Tesseract** (Apache-2.0), for OCR, with the `heb` model (and `eng`, for the second reading of numbers on scans). heocr finds it on the `PATH`, in `$HEOCR_TESSERACT`, or through `tesseract=` / `--tesseract`. Other options:
  - `ocr_lang` / `--ocr-lang` for the languages (default `heb`);
  - `ocr_model` / `--ocr-model` for the OCR model. Use `--ocr-model heb` (or `stock`) to choose stock Tesseract explicitly, or pass a local `.traineddata` file to use your own model.
- **LibreOffice** (MPL-2.0), for DOC, RTF, ODT, ODS, XLS, ODP and PPT. heocr finds it on the `PATH`, in `$HEOCR_SOFFICE`, or through `soffice=` / `--soffice`; on macOS also in `/Applications`. It runs with a throwaway profile and a time limit. `convert=False` / `--no-convert` turns conversion off.

Neither is bundled. heocr records the version and executable hash of each one it uses in the record's `producer.components`.

## Licence and credits

Apache-2.0. The core depends only on permissive libraries: pypdfium2, Pillow, defusedxml, NumPy, ONNX Runtime and ZXing-C++. Copyleft tools are never in a default route. See [NOTICE](NOTICE), and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for the audit of the dependencies and the libraries they bundle.

With thanks to [Rivok Labs](https://rivoklabs.com): heocr's default Hebrew recognizer is a fine-tune of their Tesseract model [heb_rivok](https://huggingface.co/Rivok/tesseract-heb-rivok) ([the version used](https://huggingface.co/Rivok/tesseract-heb-rivok/tree/9253cacf097ab396a2fc36d633737c43af5c28a3), Apache-2.0), and one word-order rule is derived, with changes, from their [ocrmypdf-hebrew](https://github.com/RivoksLab/ocrmypdf-hebrew) ([the version used](https://github.com/RivoksLab/ocrmypdf-hebrew/tree/955ebbe1b646170100bbdcbbddda715773736e8b), Apache-2.0).

## Project

`heocr` is part of [HeOCR](https://github.com/HeOCR), an open Hebrew OCR project. Its plan is in [`planning/`](planning/). The project-wide decisions behind it (0019, 0020) are in [heocr-engine](https://github.com/HeOCR/heocr-engine/tree/main/planning/decisions).
