# heocr: a user guide

How to install heocr, read documents with it from Python or the command line, and read what it tells you. The full record is described in [record.md](record.md), and the formats and routes in the [README](../README.md).

## Install

heocr needs Python 3.11 or later and, for OCR, [Tesseract](#tesseract) with its Hebrew language data:

```sh
pip install heocr
```

Upgrade with `pip install -U heocr`. The CLI and Python extraction API share one optional, anonymous check for a newer stable GitHub release every 24 hours. The check sends no document, path, user ID or installed version. GitHub can see the connection IP. A notice goes to stderr. The check never installs updates. Set `HEOCR_NO_UPDATE_CHECK=1` before running either interface to disable the request entirely. To run offline after installation, set both `HEOCR_NO_UPDATE_CHECK=1` and `HF_HUB_OFFLINE=1`. The second setting prevents model downloads. For example, the first modern scanned table can otherwise fetch a [cell reader](#the-line-reader-of-scans).

The release wheel is about 97 MB and includes ten model files for offline reading: the default Hebrew recognizer (`heocr-tess-modern-v1.0`), the recognizers of old print, modern literature and pointed print (`heocr-tess-oldprint-v1.2`, `heocr-tess-literature-v1.1`, `heocr-tess-pointed-v1.0`), the text detector that reads photographs (PP-OCRv5 mobile, `ppocrv5_mobile_det`), the network that flattens photographed sheets (`heocr-flatten-uvdoc-v1.0`), the [line reader of scans](#the-line-reader-of-scans) (`heocr-reader-modern-v1.1`), the line reader of old, pointed and literary print (`heocr-reader-print-v1.1`), the handwriting line reader and the [numeric lattice classifier](#dense-numerical-scans). HeOCR checks the pinned SHA-256 before loading a model. A copy in the model cache (`HEOCR_MODELS`, or the user cache folder) is used first, then the packaged one; a wrong file in the cache does not hide a good packaged copy. Use `heocr --download-model NAME` to cache a model before going offline. It also accepts a packaged model or a named print kind.

An install from GitHub (`pip install git+https://github.com/HeOCR/heocr`) has none of these files, because the repository does not hold them. The CLI then warns, uses installed stock Tesseract and records `routed_model_unavailable`; photos are read the ordinary way and flagged `photo_detector_unavailable`. `heocr --download-model` with `heocr-tess-modern-v1.0`, `ppocrv5_mobile_det` and `heocr-reader-modern-v1.1` adds the files one by one. With the recognizer but without the line reader, Tesseract reads scans alone, and the document is flagged `line_reader_unavailable`.

The Python API has the same defaults as the command line. `heocr.extract()` reads with Modern MEASURED (`ocr_model="modern-documents"`, the model `heocr-tess-modern-v1.0`) from `HEOCR_MODELS` or the user model cache, then the copy in the wheel. If that file is unavailable, it falls back to installed stock `heb` and records `routed_model_unavailable`. Use `--ocr-model heb` or `ocr_model="heb"` for explicit stock OCR. Before 0.4.0 the Python default was `heocr_modern_v1`; pass `ocr_model="heocr_modern_v1"` for it, after `heocr --download-model heocr_modern_v1`.

To build a release wheel and source distribution from a clean checkout, install the build tool and fetch the bundled files first. The script downloads them at their pinned revisions and stops if a size or SHA-256 differs; the files are git-ignored, never committed:

```sh
python -m pip install build
python scripts/fetch_models.py             # or: --from /path/to/files, for local copies
python -m build
python scripts/fetch_models.py --check-wheel dist/heocr-*.whl
python scripts/fetch_models.py --check-sdist dist/heocr-*.tar.gz
```

Install the verified wheel in a fresh environment. On an inked OCR page, check `ocr.model_route.model` and `producer.components["tesseract:heocr_modern_measured.traineddata"]` in the JSON record. The SHA-256 pins are in [the registry](../src/heocr/models.py).

Pip installs the [core dependencies](../pyproject.toml) along with heocr. It reads text-layer PDFs, DOCX, XLSX, PPTX, HTML, EML and MSG on its own. Two optional programs add the rest:
- **Tesseract,** for scans, images and image regions;
- **LibreOffice,** for DOC, RTF, ODT, ODS, XLS, ODP and PPT.

Without them, heocr still runs: the parts that need them are reported in `unread` (`ocr_route_unavailable`, `converter_unavailable`), never guessed.

### Native Office input

Use `heocr FILE.docx --no-convert -o result.json` for native Word files and
the same command for `.pptx` or `.xlsx`. The Python equivalent is
`heocr.extract(path, convert=False)`. All three use the same record as PDF.

Word headers and footers appear once at the end. First-page and even-page
variants are included only when enabled in a section that uses them.
For pictures in native DOCX, OCR uses the visible crop when it can be determined.
An invalid crop leaves the full picture available to OCR. For converted files,
HeOCR keeps the full picture because conversion can lose other placements of
the same picture, including the foot of a letterhead.

Word paragraphs and tables follow the document flow. PowerPoint follows the
slide list, then positions text shapes within each slide. Excel follows the
workbook's sheet order and the sheet's start column. Word footnotes, slide
speaker notes and spreadsheet comments have separate roles in the record.
In both text and Markdown, each Excel comment starts with its sheet and cell
address, for example `[Budget!B3]`.
In plain text, Word, PowerPoint and Excel tables use empty fields between
bars to keep values after a merged cell in their logical columns. A merged
heading at the end of a row needs no extra bars. For a rectangular grid or
values containing literal bars, use the CSV export.
The record retains explicit bidi directions and logical signed numbers.
See [Office text direction](record.md#office-text-direction) for the fields.

Excel text and Markdown include hidden values by default. Look for the bilingual
label on a hidden sheet's title and the hidden row and column counts above each
affected table. For a copy of the visible cells, use
`heocr book.xlsx --xlsx-visible-only -f markdown` or
`heocr.extract(path, xlsx_visible_only=True).text`. The copy reports omissions.
JSON and other exports still include the hidden data. See
[Excel visibility](record.md#excel-visibility) before sharing a copy.
In PowerPoint, a tall picture beside stacked text boxes can overlap both rows. When consecutive text boxes share a column and are vertically separate, their text runs from the top box down. A nested bullet carries its extra depth in `level`. Word indents the label and its text together, up to eight additional steps.

### EPUB books

Open an unencrypted EPUB with the same command or Python API as a saved web page. HeOCR follows the book's reading order. Markdown keeps headings, links and linked notes. Pictures inside the book use the HTML image reader. External resources are never fetched and scripts never run. Check the unread entries for missing chapters, pictures and unresolved targets. Fixed-layout pages are read as HTML where available. Their visual placement is not reproduced.

### Tesseract

heocr needs Tesseract's `heb` model, and `eng` for the second reading of numbers.

**macOS (Homebrew):**

```sh
brew install tesseract tesseract-lang
```

**Debian and Ubuntu:**

```sh
sudo apt install tesseract-ocr tesseract-ocr-heb tesseract-ocr-eng
```

**Windows:** install Tesseract from the [UB Mannheim builds](https://github.com/UB-Mannheim/tesseract/wiki), and tick Hebrew under the additional languages. If `tesseract.exe` is not on the `PATH`, point heocr at it with the environment variable `HEOCR_TESSERACT`, or with `tesseract=` / `--tesseract`.

**Which `heb` model:** system packages often ship `tessdata_fast`'s `heb`. To use `tessdata_best`'s instead, put it in a folder of your own with `eng`, and point `TESSDATA_PREFIX` at that folder:

```sh
mkdir -p ~/tessdata
curl -L -o ~/tessdata/heb.traineddata https://github.com/tesseract-ocr/tessdata_best/raw/main/heb.traineddata
curl -L -o ~/tessdata/eng.traineddata https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata
export TESSDATA_PREFIX=~/tessdata
```

conda-forge's `tesseract` package also ships `tessdata_fast`'s `heb`. The opt-in tests that read scanned tables need `tessdata_best`'s, and skip without it.

To check, run `tesseract --list-langs`: it should list `eng` and `heb`. heocr records the models it used, each with its sha256, in the record's `producer.components`.

### LibreOffice

**macOS:**

```sh
brew install --cask libreoffice
```

heocr also finds it in `/Applications`.

Without LibreOffice, macOS can still read text from DOC and RTF. HeOCR uses the built-in `textutil` in a sandbox and warns that tables, notes and fields lose their structure. It cannot read pictures this way. For an editable version, open the original in Word or LibreOffice and save a DOCX copy. `--no-convert` disables both routes. An explicitly configured converter or a failed LibreOffice conversion never triggers this fallback.

**Debian and Ubuntu:**

```sh
sudo apt install libreoffice-writer libreoffice-calc libreoffice-impress
```

**Windows:** install LibreOffice from [libreoffice.org](https://www.libreoffice.org/download/). If `soffice.exe` is not on the `PATH`, set `HEOCR_SOFFICE` to its path, or pass `soffice=` / `--soffice`.

Each conversion runs with a throwaway profile and stops after 180 seconds (`convert_timeout` / `--convert-timeout`).

### Saved web pages

For lists in a saved web page, a nested item carries its extra depth in `level`. The outer items omit it. Text and Markdown show indentation and Word indents from the paragraph’s starting edge. An otherwise empty link or button can use the first nonempty `alt` label of an external image. The document flag `html_image_label` records this. The image stays unread and no network request is made.

## Which flags for which document

Start with `heocr INPUT`. HeOCR reads usable text layers and uses local OCR
where it needs to read pixels. Add a route when the input calls for one.

| Document or goal | Flag or setup | What to expect |
| --- | --- | --- |
| Readable PDF, office file or routine scan | No route flags | The default chooses the text layer, format reader or installed local OCR. |
| Unknown printed Hebrew domain | `--ocr-model auto` | Experimental opt-in. Selects from four measured readers using a short local probe. [Automatic routing](#automatic-routing-for-the-app) |
| Angled standalone phone photo of printed Hebrew | `--profile phone-specialist` | Adds layout and guarded perspective correction. Declare `--ocr-capture-type phone` if automatic detection misses the photo. [Phone specialist profile](#phone-specialist-profile) |
| Oblique phone photo of a ruled form or table | `--ocr-phone-tables --ocr-capture-type phone` | Recovers closed grids on the photographed paper plane. [Phone form and table grids](#phone-form-and-table-grids) |
| Known scanner or issuer-render capture | `--ocr-router v2 --ocr-capture-type scanner` or `--ocr-router v2 --ocr-capture-type issuer-render` | Uses pinned Rivok Full where OCR is needed. [Capture router v2](#capture-router-v2) |
| Scan with columns, mixed-direction lines or possible tables | `--ocr-layout v1 -f json` | Applies geometric layout to OCR. JSON keeps the structure and flags. [Geometric OCR layout](#geometric-ocr-layout) |
| Borderless table in a PDF, including a scanned PDF | Install `heocr[tables]`, then use `--tables tableformer --tables-models DIR` | Local model weights. [Learned tables extra](#learned-tables-extra) |
| Scanned book in historical Hebrew | `--ocr-router v2 --ocr-old-print-model PATH` | Tries the pinned local P-hist v2 on OCR pages with corroborating historical evidence. [Historical print](#historical-print-with-router-v2) |
| Page or line with known print category | `--ocr-router specialist --ocr-category pointed` | Selects a local reader for the category and capture. [Specialist routing](#specialist-routing) |
| Experimental hosted OCR for an approved document | Start with `--ocr-hybrid haiku --ocr-hybrid-dry-run` | Local cost estimate. The hybrid route is parked for launch. [Haiku hybrid OCR](#haiku-hybrid-ocr) |

### Automatic routing for the app

Automatic routing for whole pages is experimental and opt-in. Use `heocr file.pdf --ocr-model auto`
or `heocr.extract("file.pdf", ocr_model="auto")`. The four local models, the photo detector and the
[line readers](#the-line-reader-of-scans) it uses are in the release wheel, so it needs no download. Extraction runs
offline. The models use Apache-2.0.
Each pinned release includes its own licence and attribution notices.

| Manual `--ocr-model` value | Release |
| --- | --- |
| `modern-documents` | [heocr-tess-modern v1.0](https://huggingface.co/HeOCR/heocr-tess-modern/tree/d3a9c4214bfd04ff9701e724057853d272703c92) |
| `old-print` | [heocr-tess-oldprint v1.2](https://huggingface.co/HeOCR/heocr-tess-oldprint/tree/57d1addb7dd5bfc4c1ef94c0862f4a75990a75ba) |
| `modern-literature` | [heocr-tess-literature v1.1](https://huggingface.co/HeOCR/heocr-tess-literature/tree/ccac07846d66dcf6d408df3633a561916ea0b6b8) |
| `pointed` | [heocr-tess-pointed v1.0](https://huggingface.co/HeOCR/heocr-tess-pointed/tree/729d1dd7202b29dae8985bcaa229788aa13c0256) |

Use the versioned identifier with `--ocr-model`, `--download-model` or Python's `ocr_model`, for example `heocr-tess-oldprint-v1.2`. The print-kind names in the table still work. The former IDs, such as `heocr_phist_measured`, work with a deprecation notice in 0.4.6 and 0.4.7. Existing cached weights are checked against the same SHA-256 pins and can be used offline.

The modern documents model handles born-digital inputs. Native text layers still
supply their own text. For a raster document, Automatic samples up to four Hebrew
lines from at most three OCR pages. Sustained niqqud selects the pointed model.
Otherwise the highest confidence and spelling score wins if it leads clearly
or some models have no comparable reading. For a close three-way probe, the
router matches the score gaps and highest score to the nearest domain's
calibrated profile. Repeated administrative fields with a date, reference
number or currency amount favor modern documents in a close probe. Multiple
administrative labels and consistently numbered or numeric rows alongside such
a field also favor modern documents within a bounded score gap. These signals use up to 24 lines
the page reader already recognized. The deciding page is reread if the choice changes.
Any earlier reads keep their own model and reason in the block record.

The final decision appears in `options.ocr.model_route`, with the effective model on
OCR blocks in `ocr.model_route`. When Automatic selects a page model, it also
uses the matching line reader on eligible pages. A declined line-reader request
can be inspected in `pages[].signals.ocr_line_reader_refused`. The producer records each loaded model's revision
and SHA-256. If the fallback model is missing, Automatic can use installed
Tesseract Hebrew and records `routed_model_unavailable`. Missing probe models also
appear in the decision. Manual choices use the selected pinned model directly.

For a language list such as `--ocr-lang heb+eng`, omit `--ocr-model` or use
`--ocr-model stock` to read with installed Tesseract languages. An explicit
Automatic or named Hebrew model requires `--ocr-lang heb`. When the language
list overrides the default, the record gives `requested`, `effective` and
`reason=language_requires_stock`. Substitutions for missing models give
`switch_reason=model_unavailable` alongside the original routing reason.

Evaluation can run `python scripts/route_accuracy.py DEV.json --output DEV-results.json`
from the repository with a local manifest of the form
`{"split":"dev","rows":[{"id":"page-1","path":"pages/1.png","sha256":"<file sha256>","domain":"pointed"}]}`.
The script verifies the assets and installed models, and reports a confusion
matrix and routing decisions without saving recognized text. Keep the results local.

### Cropped line images

A standalone image with one horizontal band of text is read as a single line.
With the default model setting, heocr can choose among the print models (all
four are in the release wheel) for that line. A close print-kind probe keeps the
modern documents reader. An explicit model such as `--ocr-model old-print`
takes precedence. The record shows `ocr_line_crop`, the effective segmentation
mode and the selected model. If single-line OCR finds no text, heocr reads the
image as a page instead and marks it `ocr_line_crop_page_fallback`: a short
image of two or three lines on speckled paper can pass the band test.
`ocr_line_crop_inline_code` marks a confident Latin code kept from Tesseract
when the two readings disagree on its punctuation or similar-looking characters.

### Capture router v2

The phone and scanner examples below use two optional models. Download
both once while online if you plan to try both routes. The phone model
here differs from the default recognizer in the wheel.

```sh
heocr --download-model heocr_modern_v1
heocr --download-model heb_rivok
```

Use `heocr scan.pdf --ocr-router v2` or `heocr.extract("scan.pdf", ocr_router="v2")` to enable capture routing. PDF pages and regions that need OCR use the pinned Rivok Full v2.0 int8 model. JPEGs with camera exposure or focal-length EXIF use `heocr_modern_v1`. When that metadata is absent, router v2 also checks for a strongly foreshortened paper outline in RGB JPEG or PNG images. Inputs without a capture signal use the usual model route.

You can override classification with `--ocr-capture-type` or `ocr_capture_type=`. For example, use `heocr scan.png --ocr-router v2 --ocr-capture-type scanner` for a known scanner image. `phone`, `iphone` and `pixel` pick modern_v1, and `scanner` and `issuer-render` pick Rivok. The capture declaration applies to the whole input and also works on its own. Keep the model, language and alternate-backend options at their defaults. The OCR record includes the capture signal and chosen model. When the classifier or declaration picks a pinned model, a missing or mismatched local file is reported as unavailable.

The PDF reader still uses readable text layers. Use `--force-ocr` to read a rendered PDF page in place of its text layer. Declare phone captures wrapped in PDF to select modern_v1.

HeOCR checks the download before keeping it in the model cache (`HEOCR_MODELS` when set). OCR reads the local file. The router stays opt-in while carrier-matched DEV validation is pending.

### Specialist routing

Use `heocr page.png --ocr-router specialist --ocr-category old-rabbinic` or
`heocr.extract("page.png", ocr_router="specialist", ocr_category="old-rabbinic")`.
For an isolated line, add `--psm 7` or `ocr_psm=7`. A category declaration
applies to the input. Supply pages or line crops separately when their categories differ.

| Category | Built-in local model |
| --- | --- |
| `modern-unpointed` | HeOCR modern_v1 |
| `pointed` | Rivok Lite int8 |
| `old-rabbinic` | HeOCR oldprint_v1 |
| `phone` | HeOCR modern_v1 |

The router uses camera evidence or a capture declaration to choose the `phone`
category when you omit the category. For other print categories, pass the
category you know. It uses the ordinary default (modern_v1, with the existing
stock Hebrew fallback) when the table has no match or the specialist cannot be loaded.
Install named models explicitly with `--download-model` when they are absent.

Pass `--ocr-specialist-config routes.json` to replace the built-in table.
For a given category, a rule with a matching `capture` takes precedence over
the generic category rule. Capture values include `iphone`, `pixel`, `phone`,
`camera-photo`, `scanner`, `issuer-render` and `pdf-render`.

```json
{
  "schema": "heocr.specialists.v1",
  "routes": [
    {"category": "modern-unpointed", "model": "heocr_modern_v1"},
    {"category": "modern-unpointed", "capture": "scanner", "model": "heb_rivok"}
  ]
}
```

A custom rule's `model` may also be an object with a `path` to a local
`.traineddata` file and its full `sha256`. Relative paths are relative to
the config file. Custom checkpoints must preserve the exact Rivok Full
float LSTM unicharset and recoder. The named models keep their original
codecs. The OCR record captures the config SHA-256, the actual model and the
codec parent for a loaded custom checkpoint. [Built-in routing table](../src/heocr/models_data/specialists.json)

See the [HeOCR component model card](../src/heocr/models_data/MODEL_CARD.heb_rivok.md) for the immutable weight pin and upstream credits. The package includes Rivok's [Apache-2.0 licence](../src/heocr/models_data/LICENSE.heb_rivok) and [NOTICE](../src/heocr/models_data/NOTICE.heb_rivok).

Add `--ocr-line-v6 /path/to/v6.traineddata` or pass `ocr_line_v6=` in Python to enable the two-model reread. With router v2, it applies to prose from Rivok page OCR, so you can pass the same option for a batch with mixed input captures. You can also pair it with `--ocr-capture-type scanner`, `--ocr-capture-type issuer-render`, or `--ocr-model heb_rivok`. The option rereads existing prose lines and preserves their geometry and order. It expects the pinned local v6 checkpoint with SHA-256 `52b94ef13eaa3c8d32403ab05e12fc9be74d22a2d1aaa4d2de904b313b0e1609`. HeOCR records the hash of the staged model and the selections on changed lines. It retains the page reading when v6 is unavailable or a reread is inconclusive. Rereading adds two recognition calls per eligible prose line.

Add `--ocr-line-batch` or pass `ocr_line_batch=True` to send the same Rivok
and v6 crops in groups of up to 64 per page. This uses the same chooser and
document record as individual reads. HeOCR retries a group individually if
Tesseract fails or its TSV cannot be matched to the input crops. An explicit
document time limit keeps individual reads so it can be checked between crops.

Add `--ocr-number-batch` or pass `ocr_number_batch=True` to batch the
number model's single-word rereads during full-page OCR. Each Tesseract
process loads the number model for up to 64 crops. HeOCR keeps the existing
number checks and uses individual reads when a group fails or a document
time limit applies.

#### CPU cost

Timing used the same ten DEV raster pages on each system, five phone photos and five issuer renders. Router v2 used declared captures and the pinned v6 reread on the five Rivok pages. The default reader used modern_v1. Standalone Rivok ran Tesseract once per raster with the same Rivok int8 weights and page segmentation mode 3. HeOCR's number rereads were disabled for the timing.

| System | Reader | Pages/min | Peak RSS (MiB) |
| --- | --- | ---: | ---: |
| Apple M4 Max, macOS 15.7.4, Tesseract 5.5.3 | HeOCR default | 37.44 | 753.88 |
| | HeOCR router v2 with v6 | 14.68 | 742.39 |
| | Standalone Rivok int8 | 42.77 | 356.45 |
| GitHub Ubuntu 24.04 runner, Xeon Platinum 8370C, Tesseract 5.3.4 | HeOCR default | 16.43 | 494.43 |
| | HeOCR router v2 with v6 | 8.11 | 493.57 |
| | Standalone Rivok int8 | 28.13 | 262.45 |

Pages/min is the median of three serial batches with Tesseract limited to one thread. Peak RSS is the maximum summed resident memory of the reader and its child processes, sampled every 20 ms. The timing includes program startup and varies with page size and the number of prose lines available for rereading.

#### Photo grayscale and Otsu

HeOCR already converts standalone images to grayscale before local OCR. Use
`--photo-preprocess gray-otsu` (Python `photo_preprocess="gray-otsu"`) to
explicitly select Tesseract's built-in Otsu thresholding for the main reader.
The default Tesseract configuration normally uses the same thresholding.

```sh
heocr photo.jpg --ocr-router v2 --ocr-capture-type phone --photo-preprocess gray-otsu
```

These modes apply to standalone images detected as phone captures or declared
as `phone`, `iphone` or `pixel`. The extraction record includes the active mode.

`--photo-preprocess gray-otsu-dpi-retry` also tries a 300 DPI hint on the same
pixels when the page OCR of a 72 DPI phone JPEG leaves substantial ink unread.
The reader keeps the retry only if it covers more ink, reads at least as many
words with at least the same mean confidence, and the page has no detected
OCR table. An accepted retry is flagged `ocr_photo_dpi_retry_accepted`. The
file DPI still determines coordinates. For perspective correction on angled
photos, use the phone geometry option below.

#### Phone perspective correction

```sh
heocr photo.jpg --ocr-router v2 --ocr-capture-type phone --ocr-phone-geometry
```

Use this experimental option for angled phone photos of printed Hebrew prose.
The reader uses supported paper edges and native OCR word positions to find
the text plane. It rereads individual straightened lines at a common sampling
scale and maps their positions back to the source image. The route keeps the
native reading when the paper or line geometry is uncertain. Declared scanner
and issuer-render inputs bypass this option. On enabled phone pages, individual
number crops can share an OCR batch when no document time limit is set. The
pinned modern v1 recognizer with Tesseract 5.5.3 omits rectified crops whose
readings would be discarded by the geometry checks. In Python, pass
`ocr_phone_geometry=True`. A page with an accepted reread records
`ocr_phone_geometry_rectified` in its flags.

For internal capture checks, see the [DEV215 triad runbook](dev215-triads.md).

### Phone specialist profile

```sh
heocr photo.jpg --profile phone-specialist
heocr photo.jpg --profile phone-specialist --ocr-capture-type pixel \
  --phone-model /local/models/specialist.traineddata --phone-model-sha256 SHA256
```

Use this local profile for standalone phone images. It combines capture
routing, layout v1 and guarded perspective correction. Router v2 recognizes
camera JPEGs by exposure or focal-length EXIF and can detect a strong paper
perspective in RGB JPEGs and PNGs. Declare `phone`, `iphone` or `pixel` for a
standalone image without either signal. Other inputs follow the
same route and yield the same record with or without the profile. For a phone
photo wrapped in a PDF,
[declare the capture with router v2](#capture-router-v2) to select modern_v1
for OCR. The profile applies its geometry only to standalone images.

The profile uses pinned Modern v1 weights when they are installed locally.
Otherwise it uses the current Modern Documents model from the wheel or
`heocr --download-model phone-specialist` and records `phone_model_fallback`.
If neither model is available, extraction reports an error with the install command.
The native page pass uses the selected model (PSM 3). Supported rectified
crops use the same model by default (PSM 7 at 300 DPI). Supply both the local
traineddata path and its full SHA-256 to swap only the crop recognizer. HeOCR
checks the file on routed phone inputs and rechecks the staged copy before
recognition.
A bad pin or a failed custom recognition batch is an error. When geometry or
individual line evidence is inconclusive, the profile keeps the native
reading. The profile makes no downloads or hosted OCR calls.

In Python, pass `profile="phone-specialist"` and optionally
`phone_model=` and `phone_model_sha256=`. The phone record binds the profile
and its configured line SHA-256. Accepted rectified reads also record
`ocr_phone_geometry_line_sha256` in the page signals.

#### Fast phone specialist profile

```sh
heocr photo.jpg --profile phone-specialist-fast
```

Use the experimental fast profile when you can trade some rereading for speed.
It retains local phone geometry, layout and targeted number checks. It skips
the edge-padding page retry and full-page English sweep for number and Latin
corrections. When using the pinned modern_v1 weights with Tesseract 5.5.3,
it also keeps a native line as read if the line maps to one rectified band and
every word has confidence of at least 95. The profile accepts the same capture
declaration and local line-model options as the phone specialist.

To reduce the working raster of a large phone capture, set a long-edge limit
in pixels. HeOCR retains the source page size and reports the working pixel
dimensions and `ocr_phone_raster_downscaled` flag when resizing takes effect.
Smaller rasters can lose fine print. In Python the equivalent is
`ocr_phone_max_edge=1700`.

```sh
heocr photo.jpg --profile phone-specialist-fast --ocr-phone-max-edge 1700
```

For speed-focused runs on known modern-print rasters, choose the reader by
capture and turn off the optional second number readings:

```sh
heocr scan.png --ocr-router v2 --ocr-capture-type scanner --ocr-layout v1 --check-numbers off
heocr issuer-render.png --ocr-model modern --ocr-layout v1 --check-numbers off
```

These scans and renders keep geometric layout and use a single page model.
Use the regular number checks when digits, amounts, or clause labels need
independent verification.

#### Fast mix v1

```sh
heocr photo.jpg --profile fast-mix-v1 --ocr-capture-type pixel
heocr scan.pdf --profile fast-mix-v1 --ocr-capture-type scanner
heocr issuer.pdf --profile fast-mix-v1 --ocr-capture-type issuer-render
```

The named profile pins the mixed recipe for local Hebrew OCR in PSM 3.
The phone route combines modern v1, fast phone geometry, a 1,700-pixel working
edge, and targeted number crops. Declared scans use Rivok Full, and declared
issuer renders use modern v1. Both use layout v1 and skip number rereads.
PDFs use their text layer where the regular reader accepts it. Declare a
capture for scans and renders. Phone metadata or perspective evidence can
also select the phone route for a standalone image.

Neither is in the wheel: run `heocr --download-model heocr_modern_v1` and
`heocr --download-model heb_rivok`, or place the checksum-verified
`heocr_modern_v1.traineddata` and `heb_rivok.traineddata` in `HEOCR_MODELS`. Phone number crops also use the
installed Tesseract English data. A missing primary model produces an unread
diagnostic. In Python pass `profile="fast-mix-v1"` and `ocr_capture_type=...`.

#### Fast mix v2

```sh
heocr photo.jpg --profile fast-mix-v2 --ocr-capture-type pixel
heocr issuer.pdf --profile fast-mix-v2 --ocr-capture-type issuer-render
```

This opt-in profile uses the same page models and raster cap as fast mix v1.
It accepts an English identifier on an isolated near-phone header or footer
when two crop reads agree on the letters and digits. Supported oblique
phone crops use the pinned local Rivok Full line reader. The JSON page
signals give the effective model hash for rectified lines. A missing model
or failed batch leaves the regular phone line reader available and produces
a diagnostic.

For OCR on issuer renders, v2 can split lines at a wide central gutter when
several lines and their words support two staggered RTL lanes. The regular
layout checks still handle tables and ordinary parallel columns.

To use one refinement with `--profile fast-mix-v1`, pass
`--ocr-phone-latin-edges`, `--ocr-oblique-rivok` or
`--ocr-issuer-staggered-lanes`. Each flag applies only to its capture route.

Add `--ocr-footer-order` to a fast-mix scan or issuer OCR run to finish the
body before a short, detached footer. The rule preserves each block's text
and geometry. It leaves tables, form entries and connected bottom text in
their ordinary order. The Python option is `ocr_footer_order=True`.

#### Fast mix v3

The opt-in `fast-mix-v3` profile enables the detached footer rule and
additive learned cells for scanner and issuer OCR. On office inputs, pass
`--tables-models DIR` with the [two pinned local bundles](#learned-tables-extra).

```sh
heocr scan.pdf --profile fast-mix-v3 --ocr-capture-type scanner --tables-models DIR -f json
```

Phone captures use the fast-mix-v2 phone path and need no TableFormer
bundle. The oblique line reader still uses pinned Rivok Full weights.

#### Fast mix document v1

The opt-in `fast-mix-doc-v1` profile uses fast-mix-v3 recognition and
enables page roles, cross-page table joins, form fields, scan marks,
grid recovery and explicit form-section continuation. Office routes
use the same pinned local TableFormer bundles as fast-mix-v3.

```sh
heocr scan.pdf --profile fast-mix-doc-v1 --ocr-capture-type scanner --tables-models DIR -f forms
```

Use `-f json` for the document record or `-f forms` for the form tree.
With Python, use `extract(..., profile="fast-mix-doc-v1")` and
`doc.to_forms()` for the form tree.

### Page roles

Page roles are on by default (`--no-document-roles`, Python `document_roles=False`,
turn them off) for paginated PDFs
and scanner images with reliable line geometry. Supported margin lines
receive header, footnote or footer roles. JSON follows header, body,
footnotes and footer on each affected page. The body retains its previous
order and every literal line stays in the output. Plain text keeps its
original reading; the role and order changes are in the structured record. The rule
uses isolated page bands and a numbered or marked line for footnotes.
Declared phone captures stay on their usual route.

On PDF pages with a text layer, footnotes are also found below their separator,
a drawn rule or a line of underscores, when the body cites the first note with a
small raised number. Each note is its own block with role `footnote` and the flag
`footnote_zone`. This step is on by default with the page roles;
`--no-footnote-zones` (Python `footnote_zones=False`) turns only it off.

### Word and PowerPoint in Markdown

A short Hebrew title can be a heading even when the author used a regular
paragraph or a text box. In Word, look for a centred bold line with larger
letters or extra space above the following text. On a slide, look for one
larger box of text above the rest. The record marks inferred headings with
`office_visual_title`. Explicit headings keep their original levels.

Markdown uses standard bullets and indents children under their parent.
It uses automatic numbering only for consecutive decimal labels ending
in a period. Hebrew letters, gaps and special markers stay literal.
Plain text and the record keep the source labels.

For the previous Markdown view, use `--literal-labels` or
`heocr.extract(path, literal_labels=True).markdown`. This keeps literal
labels and limits Markdown headings to the ones the author marked.
It leaves the record and plain text unchanged.

### Lists in a PDF

A PDF does not say what is a list. On pages with a text layer, lines that start with
a bullet sign, and lines whose numbers or letters count on (`1.` `2.`, `א.` `ב.`,
`(1)` `(2)`), become `list_item` blocks with a `label` and a `level`. Lines that
start with a dash stay text, and so do numbered headings with their sections between
them and tables of contents with dot leaders. The words, their order and the plain
text stay as they are. `--no-pdf-wide-lists` (Python `pdf_wide_lists=False`) goes
back to the older rule: numbered lists only, on a page where all the numbers count on.

### Headings in a PDF

Word, LibreOffice and other programs can write tags into a PDF that name its headings.
With `--pdf-tagged-headings` (Python `pdf_tagged_headings=True`), heocr turns a tagged
heading on a page with a text layer into a `heading` block with the tag's `level`. It is
off by default: the tags themselves are often wrong, so a few marks are wrong too, and
most headings are missed. Large or bold text without such a tag stays text. Tags can be wrong, so
one counts only where the page agrees:

- the heading fills whole lines, three at most, that follow each other in one text block;
- its letters stand out from the page's other text: larger, or bold or of another colour
  where that text is not;
- it is not a long sentence: at most 120 letters and digits, or 40 if it ends with a
  colon or semicolon (60 if it starts with a number);
- a reader can see it: white letters on white paper do not count;
- it is not a running header or footer. That is nearly the same text at the same height
  near the edge of three pages or more (both pages, in a file of two), or different
  tagged texts at the very edge of three pages or more, where the document's other text
  seldom reaches. On pages wider than tall, such as slides, only repeated text counts. A
  file of one page shows no repeat, so its tag counts;
- it does not read as something else: a statement that ends in a full stop, a call with an
  exclamation mark in letters of about the text's size, a remark in brackets, a web
  address, a numbered caption such as "Table 3", a line of a table of contents, a blank
  to fill in, a letter's address or greeting, a term defined in brackets, a deadline, a
  form's signature line or instruction, or words such as "as follows:";
- other text follows it on the page, unless it is in the page's largest letters;
- it is not the last line of a paragraph that looks the same, one of three or more tags
  right under one another, a name that stands under most titles of the file, or a
  section's name in a banner above larger titles on three pages or more;
- it is not the name of a public body on the first two pages, a date, smaller print on a
  cover page, or the label of one field with a drawn blank beside it.

A level is the tag's own, also where the levels skip one. Empty tags give nothing, and
a list item stays a list item. A heading that looks like the text around it is missed,
and so is a bold one on a page that is mostly bold.
The words, their order and the plain text stay as they are.

### Geometric OCR layout

```sh
heocr scan.pdf --ocr-layout v1 -f json
```

Choose this stage for layout on OCR pages. Pair it with
[`--ocr-router v2`](#capture-router-v2) if you also want capture-based model
selection. The phone specialist profile enables layout v1 automatically.

The optional layout stage uses OCR boxes to read sustained prose columns
right to left and attach recurring narrow margin notes at adjacent rows.
It preserves spanning headings and footers when their placement is clear.
Ruled tables use isolated cell reads. Stable unruled tables with an amount
or ID column can also produce explicit cells in top-to-bottom rows, with
cells ordered from the right in Hebrew.

For mixed Hebrew lines, the stage uses the word boxes to keep a bounded
Latin or numeric expression in logical left-to-right order between Hebrew
anchors. It leaves the characters within each recognized word intact.
When visible ink reaches an image or cell-crop edge, it may retry with a
paper-colored border. The retry must preserve the existing text and numeric
runs and add glyphs at an edge. Its boxes map back to the source coordinates.
The stage can help recognize strokes that remain visible at the boundary.

The Python option is `ocr_layout="v1"`. It applies to OCR, and readable
text layers use their usual route. The record flags accepted ordering and
padding changes.

### Tables continuing across pages

On scans, heocr can recover closed table grids drawn with faint rulings. If a
scanned PDF already has a usable OCR text layer, heocr can recover the grid from
the image and put the existing text into its cells.

A rounded frame with full-height column lines can hold a single question
and answer. On a searchable scan, a short faint grid can stand alone when
each row has a question in the same outer column and an answer in another
column. Neither case needs a second table on the page.

Use `--join-tables` (Python `join_tables=True`) to export adjacent fragments
of a supported table as one CSV or XLSX sheet, and to write them as one table in the Markdown
and Word views, where the table starts. A row that the page's end cut in two is one row
there. In Markdown a comment marks the place on the next page. The join requires matching
side bounds, continuity at the page edges (each part is the only table at its
edge, with no text between it and the edge), and either a repeated header or,
for a table that runs on without one, the same columns at the same places
with a first row that is not a header of its own. When the first part runs
into the bottom margin of its page, a first row of words alone still goes on
with it if it repeats a value of the same column (an answer such as yes or
no). The first header stays in
the logical export. JSON retains each physical table, including a repeated
header, with its group, part, `repeated_header_rows` and `basis` (`header`,
`columns` or `page_bottom`) in `checks.table_continuation`. The plain-text view keeps the physical
page reading.

The same option links a heading left at the very bottom of a page to the
paragraph that opens the next page (`checks.heading_continuation`, flag
`heading_continuation`), so a reader of the JSON knows which heading that
paragraph belongs to. In a PDF's own text only a line that looks like a heading
is linked: one that is larger, bold or in another colour, compared with the
paragraph's first line. Both blocks stay where they are; see [the record](record.md#blocks).

### Learned tables extra

Use this experimental option for tables without visible rulings on PDF
text layers and OCR pages. TableFormer proposes table and cell boxes.
HeOCR fills the cells from its text layer or OCR reading and gives native
ruled grids first claim. On OCR pages, learned cells are appended after the
ordinary page reading. Values present in both readings can appear twice in
text exports. CSV and XLSX still contain the structured table. Perspective-
distorted phone images skip proposals.

For explicit TableFormer proposals, install the `tables` extra, which adds Docling
and PyTorch. Use the Hugging Face CLI to fetch the [pinned companion](https://huggingface.co/HeOCR/heocr-table-models/tree/069f766fab0d69ae2c92e4ecac8c37d57f938918).
The optional weights and configuration files total about 384 MB. The automatic
numeric grid reader works independently of these models.

```sh
pip install 'heocr[tables]'
hf download HeOCR/heocr-table-models --revision 069f766fab0d69ae2c92e4ecac8c37d57f938918 --local-dir table-models
```

Pass the root of the companion directory to the CLI or Python API. HeOCR checks both
weight files and all three configuration files before starting TableFormer.
To combine table proposals with fast mix v2 on a scanned document, use
its scanner capture declaration:

```sh
heocr scan.pdf --profile fast-mix-v2 --ocr-capture-type scanner \
  --tables tableformer --tables-models table-models -f xlsx -o tables.xlsx
```

```python
import heocr

doc = heocr.extract("tables.pdf", tables="tableformer", tables_models="table-models")
print(doc.markdown)
```

HeOCR checks the weight hashes and uses the local models. Installing the
extra leaves the default table reader in use until you enable proposals.
See the [model pins](../src/heocr/tableformer.py).

For a local Python batch, pass a shared session in `tables_models` to
keep the converter and pinned models warm across documents. Each
extraction still computes its own table proposals. Keep the model
directory fixed during the batch. A shared session serializes Docling
conversions when called from several threads.

```python
from heocr.tableformer import TableFormerSession

session = TableFormerSession("table-models")
for path in paths:
    doc = heocr.extract(path, tables="tableformer", tables_models=session)
```

An experimental session can supply TableFormer regions from the phone-adapted
Heron detector. Set `detector="heron_phone"` on `TableFormerSession` and pass it
only for documents you want to route through that detector. The session verifies
all local weights and configurations against the [detector pins](../src/heocr/tableformer.py).
Place the candidate files in `heocr--heron-phone/` under the same model directory.
This requires `docling-ibm-models==4.0.4` and `transformers==5.24.1` alongside the
`tables` extra. Pages where the detector runs carry `table_detector_heron_phone`,
including pages where it finds no regions. For phone images, also enable the
[phone proposal route](https://github.com/HeOCR/heocr/pull/256).

For PP-DocLayout_plus-L, fetch the pinned Apache-2.0 [model revision](https://huggingface.co/PaddlePaddle/PP-DocLayout_plus-L/tree/aa52b8528c84f9b1a34ac3a88fe0e576edb9d11d)
into `PaddlePaddle--PP-DocLayout_plus-L/` under the same model directory.
The required files are `inference.json`, `inference.pdiparams` and `inference.yml`.
Install the pinned Paddle runtime in its own local environment:

```sh
python3.11 -m venv paddle-env
paddle-env/bin/python -m pip install 'paddlepaddle==3.3.1' 'paddleocr==3.7.0' 'paddlex==3.7.2' \
  'numpy==2.3.5' 'opencv-contrib-python==4.10.0.84'
```

```python
from heocr.tableformer import TableFormerSession

session = TableFormerSession("table-models", detector="ppdoclayout_plus",
                             detector_python="paddle-env/bin/python")
try:
    doc = heocr.extract("tables.pdf", tables="tableformer", tables_models=session)
finally:
    session.close()
```

The local worker passes only the `table` class above 0.35 to stock TableFormer.
HeOCR verifies the weight and config hashes before starting the worker. Pages
where it runs carry `table_detector_ppdoclayout_plus`, including empty results.
For phone pages, enable the phone proposal route as well.

### Form label and value associations

For native PDF forms, use `heocr application.pdf -f json`. Its `form_fields`
array contains text, checkbox, radio and dropdown values from AcroForm and
separately positioned values from supported flattened boxes. Every entry has
the label, value, zero-based page index and field box. See the
[JSON record](record.md#native-pdf-form-fields).

Use `--form-fields -f json` (Python `form_fields=True`) to include
`checks.form_fields` on supported form blocks. Each association gives the
label, value, evidence method and originating row/column or line boxes.
The reader uses explicit field and value headers, repeated status columns,
or colon-labelled fields on the same line or aligned row. OCR text and
table exports retain their original readings. The option adds structure
to the existing reads and does not call another model.

### Verify visible fields on known printed forms

If you have the original printed sheets, HeOCR can locate the fields that
remain visible in a photo or scan. A clipped edge or a cable across one row
need not rule out the rest of the page. This check is **on by default** for
whole-page OCR of scans (T5) with a local catalog. HeOCR has no built-in
catalog and never downloads one. Without a catalog it skips matching.

Start with a clean, 8-bit grayscale PNG of each printed sheet. Use the same
print scale as the capture after reducing its long edge to at most 1,684
pixels. For example, render an A4 original at 144 dpi. Choose fields with
distinctive printed content inside them. A blank slot or the surrounding grid
alone provides insufficient evidence. Avoid identifiers or scan-specific
marks as matching cues.

For a file named `grid.png`, create a catalog in the same directory. Each
`box` is `[left, top, right, bottom]` in reference pixels from the top left.

```python
from hashlib import sha256
import json
from pathlib import Path

image = Path("grid.png")
template = {
    "id": "grid",
    "image": image.name,
    "sha256": sha256(image.read_bytes()).hexdigest(),
    "fields": [{"id": "row1", "box": [60, 100, 220, 150]}],
}
Path("catalog.json").write_text(json.dumps({"templates": [template]}), encoding="utf-8")
```

Use unique IDs of 1–80 letters, digits, underscores or hyphens. PNG names
use the same characters before `.png`. Use regular files beside the manifest.
The catalog accepts up to 16 templates (2 MiB of JSON), each with 1–1,024
fields and a PNG of up to 8 MiB, 100–1,684 pixels per axis. Boxes must be
at least 10 × 8 pixels and their total area must fit within the image area.
An invalid catalog or image digest raises an error.

```sh
heocr photo.jpg -f json --form-templates catalog.json
```

Set `HEOCR_FORM_TEMPLATES` to reuse a catalog path across invocations.
An explicit path takes precedence. In Python, reuse the index across pages
to avoid computing the reference features again.

```python
import heocr
from heocr.form_registration import FormCatalog

catalog = FormCatalog("catalog.json")
for doc in heocr.extract_images(["first.jpg", "second.jpg"], form_templates=catalog):
    for page in doc.pages:
        match = page.signals.get("form_registration")
        if match:
            print(match["template"], match["accepted"], match["rejected"])
```

The [page signal](record.md#verified-printed-fields) identifies locations for
review. It never copies values from the reference or changes OCR text, native
PDF fields or the structured form export. Use `--no-form-acceptance` or
`form_acceptance=False` to bypass even a configured catalog.

### Structured form output

`heocr application.pdf -f forms -o form.json` writes an array of
`hdoc_form.v1` records. In Python, use
`heocr.extract(source, form_fields=True).to_forms()`. The array holds
one supported form per input and is empty when HeOCR found no fields.

Each form contains sections and fields with label, value, kind, slot,
and source page where available. Side-by-side label/value grids can
produce a group with a column count and children in reading order.
Standalone tables inside the form retain their cells and spans.
Printed checkbox states are `checked` or `unchecked`; printed choice
lists give the marked option. Explicit blank values use the empty string.
The export uses the existing readings and leaves the text and document
JSON intact.

For scanned forms, add `--form-scan-marks` to verify printed X marks
inside square brackets or parentheses. In Python, pass
`form_scan_marks=True` to `extract()`. HeOCR checks ink in the OCR word
boxes. When it confirms an X, the form export can recover a checked box
or the selected option. The flag leaves plain text and document JSON
intact.

Add `--form-grid-recovery` for recognized grid rows separated by repeated
wide gaps, or for simple label/value spans at the head of a mixed OCR
table. In Python, pass `form_grid_recovery=True` to `extract()`. This uses
existing OCR readings and may abstain when a cell is unreadable.

For multipage forms, add `--join-form-pages` or call
`doc.to_forms(join_pages=True)`. A matching section heading with a
continuation marker such as `(המשך)` or `(continued)` near the top of
the next page keeps that page in the same section. Each field keeps its
own page numbers.

### Phone form and table grids

On a standalone phone photo, `--ocr-phone-tables` estimates the paper plane
from visible page edges, then looks for intersecting rulings in the
rectified view. It reads cells from the original-resolution warp and returns
the table box in the source image's coordinates. When the plane or grid
lacks support, ordinary OCR reads the page. This option runs locally.

```sh
heocr photo.jpg --ocr-capture-type phone --ocr-phone-tables -f json
heocr photo.jpg --ocr-capture-type phone --ocr-phone-tables --form-grid-recovery -f forms
```

The Python option is `ocr_phone_tables=True`. Combine it with
`ocr_phone_geometry=True` to also enable line-level rereads on the ordinary
phone path.

### Tables on scans with an open frame

On by default with OCR (`--no-ocr-scan-tables`, Python `ocr_scan_tables=False`, turns it off), heocr finds tables on scanned pages with a small detector that comes
with heocr (`scan_tables.onnx`, 258 kB, a few milliseconds a page). It finds tables whose frame is open, or whose rules
are partial or missing, which the search for ruled grids does not: a question / answer / note table, say. The grid is
made from the words the page's OCR read: columns from the vertical rules in the table or else from the gaps between
its words, rows from its horizontal rules and from the gaps between its lines of text. Such tables are flagged
`scan_table_detected`, and their cells have boxes, so `--join-tables` can join a table that goes on over the next page
by its columns. With `--join-tables`, the detector's link head also compares two such tables at the foot of one page
and the head of the next (their rules, column edges, line pitch, ink and row numbers). Where heocr's own rules join
nothing and the head is sure, the two are joined with `basis: scan_link`; its logit is in
`checks.scan_table.link_logit` of the later part. Where the rules join two such tables that the head is sure are not
one table (logit −12 or less), the join is undone and `checks.scan_table.rule_join_vetoed` names the rules' basis.
It is on by default since 0.4.16.

### Historical print with router v2

```sh
heocr book.pdf --ocr-router v2 --ocr-old-print-model /private/phist_v2.traineddata
```

Set up the [local router v2 models](#capture-router-v2) first. The optional
branch probes whole-page OCR for historical Hebrew print by looking for
distinct classical-print terms on multiple lines of the local
reading. It requires the P-hist v2 reread to corroborate the terms, text
coverage and confidence. Digit-heavy pages, ruled tables, declared native
issuer renders and pages with weak evidence keep the usual router v2
reading. Readable PDF text layers keep their existing route.

Provide the local Apache-licensed P-hist v2 file with SHA-256
`240716ac4c253d264c1fa62d81c207e1313fda59a99ae79c1e21f7f0509feded`.
The package contains no copy of these weights. It verifies the staged
file and keeps the router v2 reading when the file or reread is unavailable.
Selected pages record the stable `phist_v2` model label and digest. In Python
pass `ocr_router="v2"` and `ocr_old_print_model=path`.

### Haiku hybrid OCR

**Experimental, parked for launch.** The line- and page-level routing trials
missed the joint target of near-Haiku-only quality at half the API cost.
Use the local routes for routine reading.

The option remains available. `--ocr-hybrid haiku` explicitly authorizes
HeOCR to send OCR images to Anthropic using `ANTHROPIC_API_KEY`. Use it only
for documents you are authorized to share. For an estimate without sending
anything, add `--ocr-hybrid-dry-run`.

```sh
heocr scan.pdf --ocr-hybrid haiku --ocr-hybrid-max-usd 1.00 --ocr-hybrid-dry-run
heocr scan.pdf --ocr-hybrid haiku --ocr-hybrid-max-usd 1.00
heocr old-print.png --ocr-hybrid haiku --ocr-hybrid-old-print
```

The route pins `claude-haiku-5-5`, Anthropic's fixed Haiku 5.5 snapshot ID.
Anthropic publishes this snapshot ID without a date suffix. HeOCR checks
that the response reports the same ID. [Anthropic migration guide](https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide)

The fixed prompts live in the package. HeOCR sends an oriented RGB PNG of each
image frame or rendered PDF page that needs full-page OCR. It strips source
metadata, limits the long edge to 2,200 pixels and writes a fixed 200 DPI tag.
Readable text layers and embedded regions use their
usual routes. Use `--force-ocr` to send rendered pages with readable PDF text
layers as well. The old-print switch also sends a local HeOCR R8b draft using
PSM 3 and 200 DPI. Install the pinned seed once with
`heocr --download-model heocr_r8b`. Hosted output is unverified page text and
has no word boxes or table structure. Use `--no-repairs` to read its raw text.

The cap defaults to USD 1 per input document. Before every request, HeOCR
reserves USD 0.544768 at the highest uncached rates for a 1,048,576-token input
and 8,192 output tokens. It replaces that reserve with reported list-price
usage when available. An unknown charge keeps its reserve. The dry run
prints a conservative JSON estimate using the document's possible page count
and the cap. It reads only local metadata and works without a key. A cap below
one reservation permits zero hosted calls. [Anthropic model pricing and limits](https://platform.claude.com/docs/en/models/haiku-5-5/overview)

HeOCR uses its configured local OCR when the key or R8b seed is unavailable,
the budget has insufficient room, or the API cannot return a complete
transcript. A transport or protocol error stops hosted calls for the rest of
that document. The JSON record includes the model ID, prompt hash, budget
usage, and per-page hosted or fallback status. In Python, use
`heocr.extract("scan.pdf", ocr_hybrid="haiku", ocr_hybrid_max_usd="1.00")`.
Add `ocr_hybrid_old_print=True` for old print.

#### Confidence-gated line correction

With router v2, add `--ocr-hybrid-confidence SCORE` to read locally first and
send only selected prose line images and their OCR drafts to Anthropic. This
option requires a score from 0 to 100. The score is the arithmetic mean of
the local OCR word confidences for that reading. It is not a probability.
Lines below the threshold are eligible. A score of 0 sends nothing.

```sh
heocr scan.pdf --ocr-router v2 --ocr-layout v1 --ocr-hybrid haiku --ocr-hybrid-confidence 70
```

The example score is illustrative. Supply the same options with
`--ocr-hybrid-dry-run` for a budget upper bound. The reader sends up to 32
of the lowest-scoring line crops in one request per OCR page, preserving
local reading order, boxes and digit sequences. Table cells, lines lacking
a compatible local confidence, and readable text layers stay local. The
document cap and fallback apply to the whole batch. JSON records include
eligible, below-threshold, submitted, accepted and changed line counts.
In Python, pass `ocr_router="v2"`, `ocr_hybrid="haiku"` and
`ocr_hybrid_confidence=70`. This route is separate from Haiku old-print
dispatch and the local historical-model route.

#### Example API cost per input

The November 24, 2026 DEV log recorded one request per selected image.
Repricing its uncached token counts at the logged USD 0.10 per million input
tokens and USD 0.50 per million output tokens gives these costs.

| Route and input | Inputs | Mean USD per input | Observed USD range |
| --- | ---: | ---: | ---: |
| Haiku image only, modern page photos | 10 | 0.00094 | 0.00065–0.00149 |
| Haiku image plus R8b draft, historical line panels | 8 | 0.00184 | 0.00154–0.00234 |
| The same mix of photos and panels | 18 | 0.00134 | 0.00065–0.00234 |

The mixed example is $1.34 per 1,000 input images at the same proportions.
Historical panels contain selected lines. Full books and different page sizes
can have different costs. Local routes use $0 in API charges and still use CPU
time. Use the dry run for the conservative reservation and check each
successful page's `signals.ocr_hybrid_usage.list_price_usd` in the JSON record for its
reported token cost.

## A saved email

Run `heocr letter.eml` or `heocr letter.msg` on a single saved message. HeOCR
shows From, To, Cc, Date and Subject when present, then one body including
earlier replies. It prefers plain text when the HTML adds no content.
Pictures referenced by content ID use the same local OCR as pictures in
web pages. External images, scripts and links are never loaded.

Each attachment has a line with its name, type and decoded byte count.
To include supported attachment text, use `heocr letter.eml --email-attachments`
or `heocr.extract("letter.eml", email_attachments=True)`. This does not save
files, run an Office converter or contact a server. For a separate structured
record, save the attachment yourself and read it as a document.

The message limit is 64 MiB. Attachment reading shares a budget of 32 files,
32 MiB and two levels, plus the document's page and time limits. Look at
`unread` in JSON for incomplete readings. Outlook messages with only a
compressed rich-text body and embedded Outlook objects need a separate
export to EML or PDF. There is no mailbox or account access.

## From Python

The examples here use two small invented files, `notice.pdf` and `letter.docx`.

```python
import heocr

doc = heocr.extract("notice.pdf")       # a path or the file's bytes
print(doc.text)
```

```text
הודעה על פתיחת הליך
המועד להגשת הצעות הוא 15.03.2027
הסכום המרבי הוא 250,000 ש"ח
```

- `doc.text`: the plain text in reading order. Pages are separated by a form feed (`\f`). Headers, footers, notes and navigation follow the body, in their own sections. Text read by OCR or from a PDF's text layer comes in paragraphs, with an empty line between them (below).
- `doc.markdown`: headings, numbered sections and tables kept, with a comment marking each page. OCR and PDF text-layer text comes in paragraphs, as in `doc.text`.
- `doc.to_json()` / `doc.to_dict()`: the `heocr_document.v1` record.
- `heocr file.pdf -o tables.xlsx`, `doc.to_xlsx()` (bytes) and `heocr.write_xlsx(doc, path)` write one sheet per table. Column A is on the right for right-to-left tables. The tab gives the table number and the page (`p`) or slide (`s`) when known. Select A1 for a note about omitted non-table text, an adjacent recorded heading where available, and orange review cells. Word documents can lack page numbers. A merged cell keeps its value at its first position. Long text wraps.
- Excel can calculate with recognized whole numbers, decimal amounts, percentages and currency values. For example, `12.50%` stores `0.125`. The format retains the printed decimal places, grouping and sign. Excel can localize separators. Dates, codes such as `007`, ranges, ambiguous values and flagged readings stay as text. A cell beginning with a formula-like expression is always literal. Check orange cells before using totals because Excel sums skip text. A number alone cannot always distinguish a code from a quantity. Check the column labels and original before relying on the data.
- `doc.tables_csv()` gives one CSV text per table. It keeps the original strings and leaves positions covered by a span empty. Use the XLSX export when opening untrusted content in a spreadsheet. CSV readers can interpret strings as formulas.
- `heocr scan.pdf -o scan.searchable.pdf` or `heocr.write_searchable_pdf(doc, source, path)` saves a separate searchable copy of a PDF or picture. Pass the same source you gave to `extract`. HeOCR uses PDFium and an embedded inkless font, so no external OCR program is needed. Usable PDF text stays in place. On OCR pages, invisible text follows recorded word, line or cell positions. Search for words with their Hebrew points. PDF.js normally also finds them without points. PDFium and Preview may require the points. Select a line or a short paragraph within one column to copy it. Check punctuation, mixed Hebrew and English, and table cells after pasting. Selections can pick up nearby text or invisible direction marks. Whole-page copying can interleave columns depending on the viewer. Signed, encrypted and restricted PDFs are refused. Keep the original private if needed. The copy retains the original PDF bytes, including any replaced hidden text in the earlier revision.
- `doc.to_docx()` (bytes) / `heocr.write_docx(doc, path)`: a Word file. Paragraphs are right to left, with Hebrew runs marked right to left, in Arial (which has Hebrew letters in Word, LibreOffice and Google Docs). Headings use Word's Heading 1–6 styles. List items keep their labels as read, written as text. Tables are Word tables, right to left when the table is. Recorded cell widths guide the columns, with room for numbers and dates. A very wide table gets a landscape section, then the page returns to portrait. If needed, the table alone uses smaller type, down to 7 pt. Source page boundaries start new Word pages. A header or footer with a known source page appears once in that page’s Word section. A single number stays literal. Consecutive verified page numbers use PAGE fields starting at the printed number. An explicit footnote reference in a paragraph or table cell and its matching note become an editable Word footnote. A raised digit by itself is insufficient to link a note. Unassigned material, unlinked notes and comments follow the body under Hebrew titles when most of the body is Hebrew. Figures that were not read leave no trace, as in `doc.text`.
- `doc.blocks`, `doc.pages`, `doc.unread`, `doc.flags`: the same record as Python objects.

**Paragraphs from OCR and PDF text layers.** Tesseract often reads each printed line as a paragraph of its own, or a whole column as one, so the record's blocks and lines follow the printed lines. A PDF's text layer has no paragraphs either: the reader starts a new block only at a wider gap, so a column whose paragraphs are set apart by an indent alone is one block. The text, Markdown and Word views join the lines of running text into paragraphs, from the boxes the record keeps (`heocr.paragraphs`). The record itself is the same either way. Plain text sets a joined paragraph apart with an empty line; Word writes it as one paragraph.

- A line stays on its own line unless everything says that it runs on: it is a long line of running text, it reaches the edge that other lines of its column reach (or the next word would not have fitted), and the next line lies right below it, starts at the same edge and is of the same size. The joined lines must also read as running text: a comma or another mark inside a line, and a sentence that ends. The first line of a paragraph may be indented, and the lines of a list item may start after its marker.
- In a PDF's text layer, two cases need no such marks: the lines of a list item, and lines that cannot end where they do (they stop at a comma or at a word such as "של", or the next line closes their bracket). After a line that ends with a full stop or a colon, they need them again: the next line may be a new paragraph, or the first of some entries. A line of running text in a text layer with several numbers in it is also joined to an unfinished line above it. A list item without a marker can be joined to the item above it by mistake.
- Where every paragraph of a column opens with the same first-line indent and ends a sentence, a paragraph starts at each indent and its lines stay together, also when they keep their own line breaks (short paragraphs, or the stanzas of a poem).
- So headings, table cells, rows of figures, forms, lists, addresses, signatures and verse keep their lines, and so does a paragraph when there is doubt: a line break too many is easy to see, a wrong join is not. A very narrow column, or a paragraph with no other full line near it, can stay unjoined.
- A sentence that is not finished goes on in the next column or page when both have full lines of running text. It stays with the page it began on. A table (a `table` block) always ends the paragraph.
- A hyphen at the end of a line is kept, and the next line follows it with no space: `מחש-` and `בון` give `מחש-בון`. It is dropped only when the word without it is written elsewhere in the document and the word with it is not. The maqaf (־) is never dropped.
- Everything is measured against the lines nearby, after a small turn of the page is taken out, so different type sizes need no settings. A page that was read on its side or on its head is measured the way it was read.
- Only OCR text and the text layers of PDFs are joined. DOCX, HTML and the other formats already have their paragraphs, and are not changed.

`join_paragraphs=False` (`--no-join-paragraphs`) keeps every line as it was read (by Tesseract or from the text layer), one to a line, in all three views.

`text_form` (`--text-form`) chooses how the output text is spelled. `as_read`, the default, keeps it exactly as read: the record is unchanged. `nfc` applies Unicode NFC and writes Hebrew presentation forms (U+FB1D–U+FB4F) and the Yiddish ligatures װ ױ ײ as plain letters and marks (וו, וי, יי). `unicode` does that and also writes geresh (׳), gershayim (״) and maqaf (־) for an ASCII apostrophe (or ’) after a Hebrew letter, and a double quote (or ”) or hyphen between Hebrew letters. A colon stays a colon: it cannot be told from a verse end, so it never becomes sof pasuq. No reader produces teamim. Word spans and the other offsets into the text move with it, and `options.text_form` names the form.

`heocr.validate(record)` checks a record (a dict) against the contract and returns a list of errors, which is empty when it is valid.

For a folder of photos, the command line can read two image files at once.

```sh
heocr photos/*.jpg --workers 2 -o text/
```

The default is one file at a time. With two workers, use standalone images and text, Markdown or JSON output.
Files are written in argument order. A bad input is reported on standard error and the other files continue.
The command returns a failure status if any file failed. A time limit applies to each input separately.
Press Ctrl-C to stop both workers.

For a folder of photos on a computer with at least 8 GB of RAM, try `--workers 2` if you have memory to spare.
Two large photos can use substantial memory at the same time. Keep the default of one worker if you have less
than 8 GB of RAM or other applications are already using most of it.

Use up to eight workers for batches of independent image files. The iterator yields a
complete document record for each input, in input order, using the same options
as `extract`. Process each record as it arrives to keep memory bounded.

```python
for doc in heocr.extract_images(["page-01.png", "page-02.png"], workers=2):
    print(doc.text)
```

`extract` may be called from several threads. PDFs are then read one at a time, because
PDFium is not thread-safe, and the wait is not part of `time_limit`. To read PDFs in
parallel, use processes.

Each worker runs Tesseract on one thread. Time limits still apply per input, and
running jobs concurrently can change when an explicit deadline is reached.

`progress` tells a program how far a reading is, for a progress bar:

```python
def show(now):
    if now.lines:
        print(f"page {now.page + 1}: line {now.line} of {now.lines}")
    else:
        print(f"page {now.page + 1}: {now.stage}")

doc = heocr.extract("scan.pdf", progress=show)
```

| `heocr.Progress` | |
|---|---|
| `stage` | `open`, `layout`, `ocr` (Tesseract looks at the page), `lines` (its lines are read, by a line model or, on photos and old paper, by Tesseract), `tables`, `order` (the lines are put in columns and in order, which can take minutes on a newspaper page), `finish`. Later versions can add stages: show one you do not know as plain "reading". |
| `page`, `pages` | The page, counted from 0, and the pages that are read (`None` until known). |
| `line`, `lines` | The lines read so far and how many there are. `lines` is `None` in a stage that has no count. |
| `step` | The page's stages, counted from 0. The lines of a page can be read more than once, for instance first by Tesseract and then by the line model, or once more for vowel marks. Each time is a step of its own. Within a step `line` never goes down. |

The counts are of finished work, not an estimate. Up to 16 lines are read at a time, so `line` can move in such steps. A
line of a photo that gave no text is read once more, and is counted only then. `progress` is called on the thread that
called `extract`, and the reading waits for it. It gets no text and no file name, and the record is the same with and
without it. An error raised in it ends the reading. When it returns `False` (not `None` or `0`), `extract` raises
`heocr.Cancelled` at that point. `Cancelled` is a `BaseException`, so `except Exception` does not catch it. With
`extract_images`, each image reports its own pages, from its worker's thread. With `progress`, a photo's lines go to
Tesseract 16 at a time and not 40, which takes a little longer.

The options, all keyword-only:

| Option | Default | |
|---|---|---|
| `ocr` | `True` | Run OCR where the text exists only as an image. `False` reports those pages unread. |
| `ocr_lang`, `ocr_psm` | `"heb"`, `3` | Tesseract's languages and page segmentation mode |
| `tesseract` | found | The Tesseract program, when it is not on the `PATH` |
| `ocr_model` | `"modern-documents"` | The command line's default, the model `heocr-tess-modern-v1.0`. When its file is not installed, stock Tesseract reads and the document says `routed_model_unavailable`. With a fast-mix `profile`, `ocr_router` or `ocr_capture_type`, and with `profile="phone-specialist"` on the photos it applies to, the default is `heocr_modern_v1`, the model they are built on. Choose `"heb"`, `"stock"` or `None` to select stock explicitly, or pass a local `.traineddata` path. |
| `force_ocr` | `False` | Read every PDF page by OCR, its text layer ignored (`--force-ocr`); flags each page `ocr_forced`. Needs `ocr` |
| `check_numbers` | `None` | The second reading of numbers (below) |
| `repairs` | `True` | `False` turns every repair rule off: the text exactly as extracted |
| `join_paragraphs` | `True` | Join the lines of an OCR or PDF text-layer paragraph in the text, Markdown and Word views (above). `False` keeps every line as read. The record is the same either way. |
| `convert`, `soffice`, `convert_timeout` | `True`, found, 180 s | LibreOffice for the older office formats |
| `max_pages` | 2,000 | Pages or image frames read at most (below) |
| `time_limit` | none | Seconds for the whole document (below) |
| `progress` | none | Called as the reading moves on (above) |

### Wrapping local Tesseract calls

Applications embedding heocr can install a public, process-local runner to
observe or share equivalent Tesseract calls. With no hook installed, heocr
uses its ordinary subprocess runner with the existing timeout and thread limits.

```python
from heocr.ocr.tesseract import set_runner

def run(cmd, timeout):
    # Observe or share the call here; delegate to the previous runner.
    return previous(cmd, timeout)

previous = set_runner(run)
try:
    # Read documents with heocr here.
    pass
finally:
    set_runner(previous)
```

`set_runner(None)` restores the stock runner. Install and restore hooks when
no other OCR is running in the process; a spawned worker needs its own hook.
The callback receives a list of command arguments and the timeout in seconds,
including discovery calls (`--version`, `--list-langs`). It returns a
`subprocess.CompletedProcess` with byte stdout and stderr. It must respect
the timeout and complete all output writes before returning. Missing executable,
timeout and other OS errors retain heocr's normal error handling.

For recognition the executable prefix is followed by the image path (or a
UTF-8 `.txt` list with one image path per line), the output base,
`--tessdata-dir`, its value, `-l`, the language, recognition options and
`tsv` last. The runner writes `.tsv` at the output base and, when requested
by the hOCR options, `.hocr` as well. Input and output paths are temporary;
consume them synchronously. Hooks are trusted application code: do not log
document paths or content, introduce network calls, or reuse outputs across
different images, models or recognition options.

## From the command line

```sh
heocr notice.pdf                     # text to standard output
heocr - < notice.pdf                 # read the document from standard input
heocr letter.docx -o letter.md       # the format follows the suffix: .md, .json, .docx, else text
heocr scan.pdf -o scan.docx          # a Word file (or -f docx > scan.docx)
heocr scan.pdf -o tables.xlsx        # the tables, a sheet each (or -f xlsx > tables.xlsx)
heocr scan.pdf -o t.csv              # the tables as CSV: t.csv for one table, else t-1.csv, t-2.csv...
heocr notice.pdf -f json             # the record
heocr scan.pdf --ocr-lang heb+eng    # Tesseract's languages
heocr notice.pdf --no-ocr            # never run OCR; pages that need it are reported unread
heocr book.pdf --force-ocr           # read every page by OCR, ignoring its text layer
heocr scan.pdf --no-join-paragraphs  # OCR text one printed line to a line, not in paragraphs
heocr --help                         # every option
```

The CLI prints each `unread` entry on standard error. Use `-q` to hide those messages, or `-f json` to inspect the entries in the record.

### Exit status

| Status | Meaning |
| --- | --- |
| `0` | The command completed successfully (including `--help`). A document read only in part, or not at all, can still return `0`; check its `unread` entries to tell the difference. |
| `1` | The CLI reported an error, such as an unreadable input, a missing optional component, an invalid option combination detected during processing, or a failed model download. |
| `2` | The argument parser rejected the command, for example because the input file argument was omitted or a flag was not recognized. |
| `143` | The CLI caught `SIGTERM` and exited through its normal cleanup path (on systems that support this signal). |

The [`heocr regress`](release-regress.md) subcommand has its own result codes.

## The line reader of scans

heocr reads ordinary scans by default with its own line reader, `heocr-reader-modern-v1.1` (16.9 MB, included in the wheel; up to 0.4.24 it was v1.0). Tesseract lays out the page and finds the lines, the reader reads each one. Tesseract's text stays where the reader is unsure, sees nothing, or can't write what is printed. Lines that are mostly in Latin letters stay Tesseract's too, except for product codes, mail addresses and temperatures in them. In Hebrew lines the reader gives the letters and digits, and signs such as +, #, &, @ and / come from Tesseract.

On a Hebrew line that opens with a dash in Tesseract's reading, heocr checks for a horizontal stroke at the right edge of the scan line. If both readers agree on the opening word, the dash can replace a stray quote or fill a gap. An ellipsis can also come back between matching words or where the line reader left one or two dots after the same final word.

A full-page scan with unusable invisible text can use the line reader even if the hidden text looks like garbled Latin words. Such pages keep the usual page model for locating lines. The pointed line reader can still add vowel marks. On such a scan the modern line reader can leave a line as the page reader read it. Numbers can still be misread. When the page sample shows pointed print, the pointed reader uses the confidence of the retained reading. Otherwise it only adds marks to lines the page reader left bare on these scans. For prose and table cells, heocr keeps extra vowel points from the page reading only when they fit the letters and leave the other reading’s text and existing points intact.

When a damaged hidden layer agrees closely with the sampled print, heocr keeps its usual page reading for deciding whether to replace the layer. Both readings can still be wrong.

It reads eligible full-page OCR on image files and PDFs with the default modern model. On a phone photo it reads each piece of a line that the photo reader found; Tesseract keeps a photo's order, and keeps the whole-page reading that a doubtful photo also gets. A photo of pointed print is read by the pointed line reader as before. `--ocr-model auto` uses the matching reader after selecting a page model. Text already supplied by a PDF text layer remains on the text-layer route.

**Old, pointed and literary print** has a line reader of its own, `heocr-reader-print-v1.1` (16.6 MB, an int8 copy of v1.0 that reads the same), in the release wheel since 0.4.10. `heocr --download-model old-print` (or `modern-literature`, `pointed`) fetches the kind's 5.7 MB Tesseract model. In Python: `for name in heocr.models.files_for("old-print"): heocr.models.download(name)`. It then reads the lines whenever you name the kind of print with `--ocr-model old-print`, `modern-literature` or `pointed`, and the Tesseract model of that kind keeps the lines the reader is unsure of. It also reads pages that look like photos, because scans of yellowed paper do. Without it (an install from the GitHub repository), the bundled modern line reader reads old print in its place (document flag `modern_line_reader_for_print`; better than Tesseract alone, not as good as its own reader), and Tesseract reads literary and pointed print alone (the modern reader writes no vowel marks). The command line then says once how to get the reader (`heocr --download-model heocr_lines_print`), and the document is flagged `print_line_reader_unavailable`.

**Modern table cells** use [heocr-reader-table v1.2](https://huggingface.co/HeOCR/heocr-reader-table) by default on ruled tables, row tables and dense numeric sheets. On the first eligible table, HeOCR requests the 16.9 MB model from Hugging Face if it is missing from the cache. Only the pinned model is requested. Document content and paths stay local. HeOCR checks the size and SHA-256 before caching the file. Run `heocr --download-model heocr-reader-table-v1.2` to prepare the cache in advance, and again after an upgrade that brings a newer version. Offline (`HF_HUB_OFFLINE=1`) and under a time limit nothing is downloaded: the page's own reader then reads the cells, the document has the flag `table_line_reader_unavailable`, `producer.missing_readers` gives the command, and the command line prints it.

Set `HF_HUB_OFFLINE=1` to prevent automatic model downloads. A document time limit also prevents the automatic request. If HeOCR cannot obtain the table reader or cannot open it, the page reader reads the cells instead. Both cases set `table_line_reader_unavailable`. The download command can replace a missing or damaged file. If the verified model is already installed, check that ONNX Runtime and NumPy are available. A custom line model or `ocr_line_reader=False` bypasses the specialist. Text outside tables keeps its page reader.

**Pointed print** uses a line reader that distinguishes modern, biblical and liturgical print. It infers the convention from accent marks when none is specified. `heocr --download-model pointed` fetches `heocr-reader-pointed-v2.0` (18.3 MB) together with the pointed Tesseract model. On first use the pointed route also fetches v2.0 from Hugging Face if its verified file is missing, even if v1.0 or v1.1 is installed. Only the model request leaves the machine. Set `HF_HUB_OFFLINE=1` or use a document time limit to prevent automatic downloads. The engine checks the SHA-256 before using the reader. The older v1.0 and v1.1 are no longer used, also offline. Without v2.0 the engine uses `heocr-reader-print` and records `pointed_line_reader_unavailable`.

**Pointed print with the default model.** No model needs naming. A scan whose sampled pages (up to three) show sustained vowel marks is read with the pointed model, letters and marks. That sample misses most phone photos, and pages that point only some words. So in every other document, once the pointed line reader is installed (an earlier version is replaced by a download of v2.0, 18.3 MB, when the first page needs it; offline, under a time limit or when that fails, the command line prints how to update it), each page read by OCR is probed with five of its lines, and where vowel marks appear every line of the page gets its marks from the pointed reader: its frames of each line are aligned to the line as first read, and each Hebrew letter gets the marks the model sees just before it, where it sees that letter well. Letters stay as first read, except on a line where the pointed reader's own reading is at least 0.9 sure, surer than the first reading by more than 0.05, and has as many Hebrew letters, give or take one: that line is taken from it whole. It is never taken where that would change a figure (document flag `pointed_lines_reread`, page signal `ocr_pointed_lines`; see [the record](record.md)). Pages where marks do not appear read exactly as without the reader. `--ocr-model pointed` reads every page with the pointed model, as before.

- **To turn it off:** `--no-ocr-line-reader`, or `ocr_line_reader=False` in Python.
- **Time:** on one core of an Apple M4 the modern line reader added about 0.5 to 1 second per scan page in local timing (one gazette page took 4.7 seconds with it and 3.9 seconds with it off).
- **In the record:** blocks it read have the engine `crnn`, and `producer` names the file with its SHA-256. Its flags are those of any line model, described below.
- **Small things** that Tesseract's reading of the line tells are taken from it: a samekh read as a zero, spaces, slashes, the bar between two fields, "<" and ">". Near a number the reader gives the digits, and Tesseract gives the plus or minus, the percent and currency signs and the side of the unit. A number whose plus or minus the two read differently is flagged. In a table cell, a full stop or question mark at the end of a line is kept too, where Tesseract is at least 80% sure of it and both read the same last Hebrew word.
- **Numbers:** where the two readings of a number differ, the output has the reader's. The block or cell is flagged `number_readers_differ`, and `checks.number_readings` has both, with the sign if that's what differs. Check these numbers against the page.
- **Words:** where the reader is unsure of a letter in a Hebrew word (under 90%) and Tesseract is at least 70% sure of a word that differs in one or two letters, Tesseract's word is taken. This holds for running text without niqqud, not for table cells.

`--ocr-boundary-punctuation` (`ocr_boundary_punctuation=True` in Python) enables experimental punctuation recovery on raster prose pages read by the bundled modern line reader. A period, comma, colon or semicolon is added or replaced only when detached ink and a reread of the same crop confirm its place between two words. Figures, signs and code characters stay as read. The option is off by default and honors `--no-repairs`. The record logs each edit as `ocr_boundary_punctuation`.

On modern Hebrew scans, HeOCR can recover a missing clause marker, correct one character in a date, or restore a separator between words. A small crop must confirm the page OCR reading. When page OCR missed a partially read clause marker, both crop readers must agree on it. This repair honors `--no-repairs` and logs edits as `ocr_admin_marks`.

If both page readers missed a clause marker, HeOCR uses aligned markers on nearby clauses to find where to look for it. It checks for ink there and requires the two crop readers to agree on the digit and nearby words.

On modern Hebrew scans, HeOCR also checks line and word boundaries against the ink. It separates stacked rows when their word boxes and the gap between them agree. It joins close fragments only on the same text baseline with support from the surrounding paragraph. It restores word spaces when both recognizers agree on the letters. These repairs honor `--no-repairs`.

`--ocr-rtl-number-commas` (`ocr_rtl_number_commas=True` in Python) keeps separate numbers in right-to-left lists on Hebrew scans. It requires separately boxed numbers and visible commas at the end of their numbers. It preserves the digit strings and writes the entries in right-to-left list order. The option is off by default, honors `--no-repairs`, and logs each repaired line as `ocr_rtl_number_commas`.

In a line that lists numbers on a Hebrew scan, heocr takes joined numbers apart where they fall and can't be one amount: "12,11" becomes "11, 12". Amounts such as "12,345" stay, and so do lists printed without spaces, "7,8,9", and lists beside Latin words, which run from left to right. A line of numbers alone changes only beside Hebrew lines, and only if its numbers then rise around the change. This is on by default, honors `--no-repairs`, and logs each changed line as `ocr_falling_list_numbers`.

On scanned Hebrew gazette covers, heocr reads a long, regular dot leader between a label and a page number below the recognized masthead and title. It writes one period for each visible dot. Use `--no-ocr-print-dot-leaders` (Python `ocr_print_dot_leaders=False`) to turn this off. Use `--ocr-print-dot-leaders` (Python `ocr_print_dot_leaders=True`) to check other Hebrew scans. Disabling repairs or asking to drop leaders suppresses the automatic check. The explicit print and drop options are mutually exclusive. The record's `ocr_printed_dot_leaders` signal lists the dot count of each edited run.

Numeric alternatives (`--no-ocr-numeric-alternatives`, Python `ocr_numeric_alternatives=False`, turns them off) check a limited set of numeric disagreements on Hebrew scans at 200 DPI or higher with the bundled modern line reader. A single-line reread of the same crop must corroborate the page OCR's numbers and surrounding letters. A digit correction keeps the sign, separators and unit, and a transposition keeps both unsigned values and their marker roles. One batch checks up to eight lines per page. The check is on by default since 0.4.9, honors `--no-repairs`, and records changes as `ocr_numeric_alternatives`.

## Experimental CPU line recognition

From a checkout, install the optional runtime with `pip install '.[crnn]'`. Supply a compatible
local ONNX model and its SHA-256 digest. The optional runtime and its dependencies have their own licence terms.

```sh
heocr scan.pdf -f json --ocr-model heb --crnn-model reader.onnx --crnn-sha256 "$READER_SHA256"
```

In Python, use `heocr.extract(path, crnn_model=model, crnn_sha256=digest)`. Tesseract provides
page segmentation, line boxes and reading order. The CRNN reads those printed Hebrew prose lines
from the working raster. It also reads the lines Tesseract found inside table cells (the cell keeps
its grid, its flag `crnn_cell_read` and its first reading's model `crnn`) and the separately recovered
colored form entries (flag `crnn_form_entry_read`). Tesseract still reads embedded image regions. Text-layer pages follow the usual routing rules. CRNN blocks record the
engine, the model checksum and unverified status. Missing readings from the model are flagged.
A cell or entry whose line box is empty, or read after the time limit, keeps Tesseract's text. Each crop is cut with a margin of 15% of the line's height at both ends and 5% above and below. A model may also declare `heocr.crnn.min_confidence` (a number in (0, 1]) in its ONNX metadata: a line whose mean best-class probability over its character frames falls below it is not read, keeps Tesseract's text, and the block says `crnn_low_confidence` (all lines) or `crnn_low_confidence_lines` (some). A CRNN writes text for rules and specks; the gate is how a model says how doubtful a line has to be before Tesseract's reading is kept. Without the metadata nothing is gated. Entries are read from the blue-only crop they were found on; a cell line Tesseract read as blank is not re-read.

For a convention-aware local model, pass `--crnn-convention biblical` when the
edition is known, or set `crnn_convention="biblical"` in Python. The other tags
are `liturgical` and `modern`. Without a tag, HeOCR checks the first-pass line
for cantillation or meteg and defaults to modern when neither is seen. Models
with a visual cantillation classifier can also use the shapes and positions of
small ink components as evidence. Use the edition tag when those cues are faint
or absent. HeOCR keeps the first-pass reading when it found a cantillation mark
or meteg outside the local model's alphabet.

**Automatic local pointing.** With `heocr[nakdan]` and the verified FP32 export installed,
the standard pointed v2.0 reader uses Dicta on already pointed lines. Liturgical
print uses a per-letter vote. An alternative must have at least 90% probability
from Dicta and beat the original reading's share of the plausible image readings.
Modern print keeps the word-level image check. Biblical print and jobs with a time
limit skip automatic use. No text is sent to a service.
The model is about 1.2 GB and can add substantial CPU time. HeOCR never fetches
it during OCR. Without it, the normal pointed reader runs alone.

To install from a source checkout, put the three pinned files below in
`SOURCE_DIR`. In a separate Python 3.12 environment with the checkout installed,
use the following export versions. Automatic use requires a byte-identical
export. The installer checks the hash before placing it in the model cache.

```sh
python -m pip install -e '.[nakdan]' torch==2.10.0 transformers==4.53.3 safetensors==0.7.0 onnx==1.18.0 onnxruntime==1.29.0
python scripts/export_nakdan.py SOURCE_DIR --install
heocr --ocr-model pointed scan.pdf
```

Remove `dicta-menaked-4dfc20b9.onnx` from the model cache to disable automatic
use. The document records its digest under `pointing_prior:dicta-menaked`.

**Explicit use.** Install `heocr[nakdan]` to add a Dicta pointing prior to a convention-aware
line reader. Supply a local export and its SHA-256. HeOCR combines the prior
with the same crop's CTC scores on lines where the reader already sees points.
The base letters, clear printed marks and unsupported signs stay as the line
reader saw them. The document records the prior's digest with the CRNN options.

```sh
heocr scan.pdf -f json --crnn-model reader.onnx --crnn-sha256 "$READER_SHA256" \
  --crnn-convention biblical --nakdan-model nakdan.onnx --nakdan-sha256 "$NAKDAN_SHA256"
```

In Python, pass `nakdan_model` and `nakdan_sha256`. To build the export, place
`model.safetensors`, `config.json` and `tokenizer.json` from the
[pinned Dicta release](https://huggingface.co/dicta-il/dictabert-large-char-menaked/tree/4dfc20b94565d7868e1c8c00bf039d38c071a062)
in a local folder. In a separate export environment with PyTorch, Transformers,
safetensors, ONNX and ONNX Runtime installed, run
`python scripts/export_nakdan.py SOURCE_DIR nakdan.onnx`. Use the digest it
prints. The optional prior runs offline. The export credits DICTA, The Israel
Center for Text Analysis, under CC BY 4.0.

Some lines keep Tesseract's text because the model cannot write them: lines with niqqud (three marks or more; one on a scan with hidden text) or with a letter outside the model's alphabet. Lines where Tesseract read `<`, `>`, `≤` or `≥` beside a number and the model has other signs keep it too. So do lines with a sign or a number that another step put in. Their block says `crnn_characters_missing`. A zero the model reads between two Hebrew letters is written as a samekh, which it resembles in small print. Where its word differs from Tesseract's only in look-alikes, a 0 or a capital I is taken from Tesseract ("ltem-o1" for "Item-01"). Characters that stand one and a third line heights apart or more have a space between them, as two fields of a form do.

Where the figures of the two readings differ and the line reader replaces the line, the output has the model's. The block, or the table cell, gets the flag `number_readers_differ`, and `checks.number_readings` of the block or table gives both: `first` is Tesseract's, `second` the model's (`second_model` is `crnn`), each with the confidence of its least sure part from 0 to 100, and the line's `bbox`. Only the figures that differ are listed, and a side that has none is an empty string. Two readings that agree can still both be wrong.

A line that holds only one figure with a sign before it ("+17°C", "-3.5%", "± 0.4") gets its sign from the ink on the page, and the model reads the figure without it. A plus or minus before a bare whole number is left as it was read: "18+" and "+18" look the same in a Hebrew line. Signs inside a sentence are not checked this way.

The cells of tables without rules are read too (flag `crnn_cell_read`). Where the model sees nothing, the block says `crnn_empty_line`. Tesseract's line stays there if Tesseract was at least 60% sure of it; otherwise it is dirt or a rule read as letters, and goes.

With a line model, a page that reads badly is still tried at its other turns and read once more plainly, as without one. A photograph, and a page whose tables came out misread, are read piece by piece as without one: Tesseract reads the pieces and finds the order, the line model then reads each piece as it was photographed, and the same lines keep Tesseract's text.

Models use an ONNX float32 input of shape `[1, 1, H, width]`, with H of 32 or 48 taken from the
model's own input shape (the optional metadata `heocr.crnn.height` must agree with it), and logits of shape
`[1, width/4, classes]`, with dynamic width and time. Each grayscale crop is resized
proportionally to H pixels high, with width rounded up to a multiple of four and capped at
2,048. Input pixels use `1 - pixel/255`. Set ONNX metadata `heocr.crnn.schema=heocr.crnn.line.v1`
and `heocr.crnn.alphabet` to a JSON array of unique single-character strings in visual-order
CTC class order after the blank class at index zero. Use code-point visual order
for the training labels, as produced by the Python backend of python-bidi with
`base_dir="R"`. In an RTL run it places a Hebrew mark before its base in the
target. HeOCR reverses that convention when it decodes the line. Train on labels
that recover their original order after the round trip, since visual order can
lose distinctions between different logical strings.

A model may declare a dynamic batch axis (`[batch, 1, H, width]` in, `[batch, width/4, classes]` out) instead of a fixed
batch of 1. heocr then reads the lines of a page together: sorted by width, at most 16 per run, the widest at most 1.15
times the narrowest, the shorter ones padded at the end with blank paper (value 0 after `1 - pixel/255`). The model
must not depend on the padding beyond that (a line read among padded neighbours should read as it does alone, up to
small differences). A model with a fixed batch of 1 reads one line per run, as before.

## The order network

heocr puts a page's lines in order with its own rules. The package also holds a small network, heocr-order v1.0 (`order.onnx`)
(2.5 MB, `heocr.ocr.ordernet`), that does it by default on pages read by OCR: on our held-out pages it orders them
better than the rules.
To leave the order to the rules, use `--reading-order rules` on the command line, or `reading_order="rules"` in
Python.

On Hebrew scans, ink-gap splitting can separate lines that contain words from both sides of a visible column or cell gap. It checks for a blank strip in the scan and evidence of the same gap on nearby rows. Matching horizontal rulings allow a narrower gap. Accepted tables, sustained ruled bands, and rows with several recurring gutters keep their existing layout path. The `ocr_ink_gap_split` page signal counts split boxes. It is on by default since 0.4.9; `--no-ocr-ink-gap-split` (Python `ocr_ink_gap_split=False`) turns it off.

The network sees the boxes of all the lines on the page at once, plus a few numbers about each line's text, such as
its length and its last mark. It never sees the words. It cuts lines that run on over the gap between two columns,
and decides which piece comes first. It works on scans. Pages with a text layer keep the rules' order, because on them the network
joined two columns line by line. Photos keep the photo route's order. Where it is unsure, the rules' order stays. Pages it ordered carry the flag `reading_order_network`,
and `options.reading_order` names the model's SHA-256. Its licence and training sources are in `NOTICE.order`.

`--ocr-verified-gutters` (Python `ocr_verified_gutters=True`) enables experimental splitting of right-margin notes and numeric table cells on Hebrew scans. The reader uses the word boxes and text from its existing reads. It acts only where several rows corroborate a gap. The page record gives counts of affected note lines and split cells. It also locates cells where horizontal rules independently support the detected rows. The option is off by default.

`--ocr-gutter-reread` (Python `ocr_gutter_reread=True`) gives a corroborated right-margin note and its body line separate crops in the existing line-model pass on Hebrew scans. A section marker with clear placement stays in the body crop. The page record reports how many lines were split. The option is off by default.

Hebrew OCR orders detached notes and display sidebars by default. Use `--no-ocr-note-order`
(Python `ocr_note_order=False`) to retain the earlier order. Explicit `--ocr-note-order` remains supported.
It moves small, detached bottom notes to the end of the citing section only when a unique marker and a
distinct next heading agree. A narrow sidebar can come first when its own heading sits above the article,
its type is larger than the body and a clear gutter separates the two. Ordinary columns and tables keep
their order. These moves reuse whole blocks, including their text and boxes. The page flag is
`ocr_footnote_order` or `ocr_sidebar_order`. Compare the result with the page before relying on it.
A publisher may intend a different order, especially for pull quotes.

For scanned Hebrew gazettes, heocr moves a detached outer-margin
page number after the imprint and closing text when the imprint is recognized on the same row. It is on by default since 0.4.9; `--no-ocr-official-order` (Python `ocr_official_order=False`) turns it off.
Pages it reorders carry `ocr_official_folio_order`. The recognized text and boxes are preserved. Pages with tables
or aligned rows of numbers keep their order.

The same option reads the whole row at the foot of a scanned or photographed Hebrew page last: a title or date with the page number
at the other side, clear of all the text above it. On a page of two columns the title would otherwise end the first column.
These pages carry `ocr_page_foot_last`.

Wrapped-row recovery handles a scanned table row that spans several printed lines between two horizontal rules. When aligned headings and gaps establish the columns, the reader groups the existing OCR words into cells. The page signal `ocr_wrapped_rule_tables` counts recovered tables, and each carries the block flag `ocr_wrapped_rule_body`. It is on by default since 0.4.9; `--no-ocr-wrapped-rule-tables` (Python `ocr_wrapped_rule_tables=False`) turns it off.

## Handwritten lines

heocr bundles a handwriting line reader, heocr-reader-handwriting v1.2 (Apache-2.0, 45 MB, int8 ONNX). At default
settings a one-line image is read by the print readers first, exactly as before. The handwriting reader then reads
the whole image again as one line when:

- single-line OCR read the image (`ocr_line_crop`) and the router's score of that reading, its mean word confidence
  less its share of misspelt words, is under 0.5; or
- the print readers found no text in an image at least 2.5 times as wide as it is high.

Its reading replaces the print reading only when it holds more Hebrew words, or as many words and more Hebrew
letters. The block then carries `tool: heocr-reader-handwriting v1.2`, `ocr.engine: heocr-reader-handwriting` and the
flag `handwriting_reader`, and its box is the whole image. The page's `signals.handwriting_lines` records why the image
was read again, the words and letters of both readings, and whether the handwriting reading was kept. `veto` there says
why a reading was refused: `form` (print OCR found number boxes, or a table with print in it) or `no_writing` (the image
holds rules, boxes or specks, but no ink that can be handwriting). The line is then listed in `unread`
(`ocr_line_unread`), unless print reads it surely. Where the image leaves in doubt whether it holds handwriting, the
reading is kept: its block and page carry the flag `handwriting_line_unsure`, and `unread` has an entry of that name with
the place, so check that text against the image. A printed line
the print reader reads well, and a page of several lines, never reach the handwriting reader.

Turn it off with `--no-handwriting-lines` or `handwriting_lines=False`; the record then shows
`options.ocr.handwriting_lines: false`. A named OCR model, a profile, a capture type, the CRNN or hybrid readers and
the Kraken route below leave it off. Handwritten pages of several lines are read as before: this reader is not yet
given the lines of a page. If the reader cannot be loaded, the document is flagged `handwriting_reader_unavailable` and keeps the
print reading.

For a single-frame image you already know is one handwritten line, use
`heocr line.png --hw-nc --hw-nc-line`, or
`heocr line.png --hw-nc-bundle DIR --hw-nc-line` with a local bundle. This sends the full image directly to the
NC reader. It also works as `extract(image, handwriting_nc=True, handwriting_nc_line=True)`. The model is
CC BY-NC-SA 4.0. An empty or unavailable reading is recorded as unread. For a scan containing multiple lines,
use the segmented handwriting page path below.

With `--hw-nc` or `--hw-nc-bundle`, `--hw-nc-half-char-lm` reduces the beam decoder's character language model
weight from 0.4 to 0.2 for line crops and segmented handwritten pages. It uses the character model already in
the NC bundle. The `kraken-own` page path already uses 0.2 with this reader. Passing the flag there keeps the weight at 0.2.
In Python, set `handwriting_nc_half_char_lm=True` or `HandwritingPageConfig(..., reader_nc_half_char_lm=True)`.

For a folder of handwriting scans or line crops, opt into `--hw-auto-line`. Add `--hw-nc` or
`--hw-nc-bundle DIR` to use the non-commercial reader, or use the bundled reader. On a wide single-frame image
with one detected ink band, the selected handwriting reader reads the full image first. Images it declines return
to ordinary OCR. The Python option is `handwriting_auto_line=True`.

## Experimental handwriting OCR

Install the optional Kraken 7.2 runtime with `pip install '.[handwriting]'` from the repository. Use local, authorized model weights and their SHA-256 pins. HeOCR reads them offline. The optional runtime and its dependencies have their own licence terms.

For a scan already known to be handwritten, use the bundled, checksum-verified Kraken segmenter with a local recognizer:

```sh
heocr manuscript.pdf -f json --handwriting recognizer.safetensors \
  --handwriting-sha256 "$RECOGNIZER_SHA256" --handwriting-mode force
```

Automatic mode defaults to type tags. Pass `--handwriting-segmenter MODEL.safetensors` and `--handwriting-segmenter-sha256 HEX`. Every segmented text line must carry the `handwriting` or `handwritten` type tag for the page to enter the Kraken route. Mixed and untyped pages take ordinary OCR with this detector.

To opt into the experimental geometry detector, pass `--handwriting-detector geometry` with the recognizer and its SHA-256. It checks whole-page stroke widths, baseline regularity, and component shapes before loading Kraken. Pages that fail the gate take ordinary OCR. This detector and force mode can use the bundled segmenter. The geometry gate applies to image-only pages and image frames. Its behavior on mixed handwriting and print is unverified.

In Python, pass `handwriting=heocr.HandwritingConfig(model, sha256, mode="force")` to `heocr.extract`. To use the tags detector, provide `segmenter` and `segmenter_sha256` to the automatic config. To use the geometry detector, specify `detector="geometry"`. All forms require OCR to be enabled.

Successful lines are emitted in Kraken's reading order as `source: ocr` and `ocr.engine: kraken`, with page-point boxes and unverified confidence. Kraken and both model digests appear in the record. Wide images receive white padding below the original pixels to bound the segmenter's internal width. Boxes are clipped to the original image. The `handwriting_*` flags record the route or its fallback. In automatic mode, backend failure, an empty or incomplete reading, and padding beyond the pixel budget fall back to ordinary OCR. In force mode the page never falls back: segmented lines that read as nothing are left out and counted (page flag `handwriting_lines_unread`, `signals.handwriting_lines_unread`), and a page the route cannot read at all is reported unread (`unread` reason `handwriting_forced_unread`, whose detail names the route's status; document flag `handwriting_forced_unread`). The command then says so on stderr and exits with 1. Ink outside recognized lines can mark a successful reading partial.

## Whole handwritten pages, line by line (experimental, opt-in)

The ordinary page OCR finds little of the ink of a whole handwritten page, so most of its lines are lost. This path
finds the lines first and reads each with heocr's own handwriting line reader (heocr-reader-handwriting v1.2, the one
[handwritten lines](#handwritten-lines) uses):

1. a **line segmenter** turns the page image into text lines (a baseline and a boundary polygon each) in reading
   order, right to left and top to bottom;
2. each line is **cut as the reader's training lines were cut**: the greyscale page cropped to the bounding box of the
   line's polygon, at the page's own resolution, white outside the polygon. The ruled route instead flattens each
   response along its guide.
3. the **handwriting line reader** reads each crop, and the lines are joined in reading order.

An explicit page configuration overrides the automatic comparison on ruled worksheets. Choose a segmenter.

**Manuscript pages, by default.** With the `handwriting` extra installed, an image-only page is also checked for handwritten
manuscript lines, with no option needed. The page must pass `guarded` mode: the geometry gate finds it handwritten (score at
least 2.0), no machine-readable code is found, the ordinary print reading is weak, and the handwriting reader is confident
on enough lines. Then the page is read line by line with HeOCR's own segmenter (`heocr-seg-handwriting` v1, Apache-2.0,
5 MB, SHA-256 `0399637e…efa`), through Kraken like `kraken-own`. The segmenter is downloaded into the model cache the first
time a page needs it (`heocr --download-model heocr-seg-handwriting-v1` fetches it ahead; `HF_HUB_OFFLINE=1` or a time
limit prevents the download, and the page then reads as print with `hw_page_segmenter_unavailable`). Every other page reads
exactly as before.
`--hw-nc` selects the non-commercial reader for these pages. The decision is in `signals.hw_page_auto` when the page is routed and in `signals.hw_page_manuscript` when not; the
provenance in `options.handwriting_manuscript`. Without Kraken and PyTorch the same segmenter runs in ONNX Runtime: install `pip install "heocr[handwriting-lite]"` (NumPy only; no PyTorch, no scikit-image) and the 5 MB ONNX file (`heocr-seg-handwriting-onnx-v1`, SHA-256 `da590ab6…1bd`) is downloaded the first time a page needs it. The baselines come out the same as Kraken's on the Pinkas development pages and the line polygons agree closely. Without either extra, nothing changes. An explicit `--hw-page-path` or
`--handwriting` route replaces this check.

- `ruled` reads **only the response bands** of an upright, single-sheet worksheet with repeated horizontal
  guides. It supports printed prompts above the responses or in a column to their right. It follows the guides
  across the image, straightens the bands and reports the boxes in the original coordinates. It requires no segmentation weights. The result has partial coverage, a
  `handwriting_responses_only` flag and an unread entry because headings, prompts and other marks can be
  outside those bands. A guide can be blank, faint, broken or mistaken for a rule in a table. Check the source.
- `kraken-blla`: Kraken's bundled `blla` baseline segmenter, through Kraken 7.2 (`pip install '.[handwriting]'`, the
  same checksum-pinned weights the Kraken route above uses). Its lines keep Kraken's own reading order. It is a probe
  option only: its weights were trained on data that include a set under a non-commercial licence, so it is not used
  by default and automatic mode never uses it. It runs only when selected in force mode.
- `kraken-own`: the same Kraken loader and inference settings with a segmentation
  model of our own: a local Kraken `.safetensors` file, as `ketos` 7.2 writes it, given with
  `--hw-page-segmenter MODEL.safetensors --hw-page-segmenter-sha256 HEX` and checked against that pin before it is
  loaded. On pages with at least three long lines, HeOCR uses their typical height to repair short crops
  that cut through the writing. Where masks overlap, adjacent baselines limit how far a crop can reach.
  HeOCR reads a dominant manuscript column from top to bottom, taking fragments on the same row
  from right to left. Short notes outside the usual left and right edges follow the body in the same
  spatial order. This requires at least five wide lines. On sparse pages or separate columns, HeOCR
  keeps Kraken's region order. A line without a detected baseline may still be missed.
  With the optional non-commercial reader, HeOCR gives the handwriting more weight relative to the
  character language model. It also skips the bonus for frequent words so that uncommon manuscript
  spellings can follow the visible letters. If a reading is blank, HeOCR retries with the word bonus
  using the same model output. To limit extra characters on uncertain lines, the decoder turns off
  its bonus for longer readings at any scale where mean confidence on character emissions falls
  below 0.8. Blank frames do not contribute to that decision. At or above 0.8, when a Hebrew letter
  has the highest visual score, the decoder reduces the advantage of common letters using the
  language model's letter frequencies. The total probability of Hebrew letters stays the same.
  The two other scales can restore a missing Hebrew letter when both place it between the same
  neighbors. A single alternate reading can also restore a geresh or gershayim in a Hebrew word
  when the neighboring characters match. Conflicting marks or positions leave the word unchanged.
  These checks use the existing three readings and leave confidence and standalone line mode unchanged.
- `heocr`: a segmenter from a local ONNX file pinned by SHA-256. Its input and output contract is provisional; it is
  described in `heocr.handwriting_page.HeocrSegmenter`. The same body-first rule applies to margin
  notes. Without a dominant column the regions follow top-to-bottom, right-to-left row order.

```sh
heocr worksheet.png -f json --hw-page-path ruled --hw-page-mode confident
heocr manuscript.jpg -f json --hw-page-path kraken-blla
heocr manuscript.jpg -f json --hw-page-path kraken-own --hw-page-segmenter segmenter.safetensors --hw-page-segmenter-sha256 "$SEGMENTER_SHA256"
```

The default, `--hw-page-mode force`, reads every image-only page this way. `--hw-page-mode auto` routes page by
page and leaves every other page exactly as it is read without the option (the line readers, pointed-print detection
and the other default steps stay on):

1. **before the page is read**, the geometry gate (see above) measures it; a page it does not find handwritten, or
   cannot measure, is read as print and nothing more is done;
2. **after the print reading** of a page the gate found handwritten, that reading is weak when it holds no text, when
   much of the page's ink lies outside every line it read (`ocr_short_for_ink`), or when its Tesseract words average
   under 50 confidence; a strong print reading is kept;
3. a weak one is read again line by line, and that reading replaces it when at least one line reads; otherwise the
   print reading stays, flagged with the page path's status.

With `--hw-page-mode confident` the page gets a second reading even if print looks strong. Use this on
handwriting collections where printed prompts can win the first reading. To replace print, at least three
lines must each produce four or more characters with reader confidence of 0.85 or higher. Those lines
must account for at least 70% of the page's weight. A detection weighs its character count, with a
minimum of four even for a failed or empty detection and a maximum of 64. This keeps short fragments
from outvoting whole lines. A line whose picture can't hold handwriting never counts as confident, but its
weight still counts against the page. The lines of a ruled sheet are judged together, so most of them decide for
a line that is in doubt. This is a heuristic, and a confident
reading can still be wrong. If the check fails, print stays. The page signals record `gate="confident"`,
`routed` and, when readings were available, `confident_lines`, `confident_weight` and `total_weight`. Both readers can run, so this costs more CPU.
The Python equivalent is `heocr.extract(path, handwriting=heocr.HandwritingPageConfig("ruled", mode="confident"))`.

Use `--hw-page-mode guarded` for mixed collections where preserving print takes priority.
The offline checks come with HeOCR. Install any dependencies of your selected segmenter. For example, use `heocr.extract(path, handwriting=heocr.HandwritingPageConfig("ruled", mode="guarded"))`.
Explicit `force`, `auto` and `confident` modes keep their own routing rules.

* The geometry score must reach 2.0 for manuscripts or 1.75 for ruled responses. The scanner examines
  the entire input raster before handwriting crops or rectification. A detected code, a surviving QR
  finder pattern or an unavailable check keeps the whole page on ordinary OCR. A GS1 DataBar (the small code on
  fruit and coupons) doesn't count, because the scanner often sees one in ordinary handwriting. No payload is recorded.
* Print must be weak by the `auto` rule. Tables with text, turned print, text without confidence and pages where
  at least 60% of characters come from blocks scoring 80 or above stay on ordinary OCR. The character-weighted
  mean must be below 50 for manuscripts or below 75 for response sheets with printed prompts.
* At least five lines must read confidently using the weights above. Require 90% support for ruled responses
  and 70% for manuscripts (60% with at least twelve confident lines). A timed-out reading never replaces print.

Check `hw_page_auto.veto` for a blocked decision. These checks can miss small or damaged codes and
can keep handwriting on the print path. The ruled path still reads responses only.

For a single ruled notebook page, use `heocr page.pdf`. HeOCR looks for regularly spaced
guides that cross most of the page. One faint margin line near an edge is allowed.
Interior dividers still block the notebook route. Where ink crosses a guide, HeOCR looks
for a gap between strokes before cutting the next line. Use `--no-join-paragraphs`
for separate lines in plain text. Wide gaps between words can stay on one line.
Scans with an unusable OCR layer get the same notebook check as image-only pages.
When only part of the ruling survives, HeOCR can use the spacing of blue pen strokes
to locate the lines. This fallback needs a colour scan. When blue ink, stroke variation
and guide spacing agree strongly, a reading can qualify with 55% character support.
The reader must return text for every projected row. At least ten lines must have
high confidence, and they must outnumber the rest. Otherwise the usual thresholds apply.
Spreads and sparse notes can still be missed.

`heocr --hw-nc page.pdf` uses the separately installed **non-commercial** line reader
for the same notebook check. Reserve `--hw-nc-line` for an image of one cropped line.

For numeric notebook diagnostics, run
`HEOCR_NOTEBOOK_DIAGNOSTICS=1 heocr page.pdf 2>&1 >/dev/null | grep '^HEOCR_NOTEBOOK '`.
The command discards the transcription and filters standard error to just the diagnostic
records. Each record contains numeric values for one page, including the rule and table
counts, recognition support and thresholds. A score of `-1` means unavailable or untested.
`scan_layer=1` identifies a scan with a text layer selected for OCR. When `projection=1`,
compare `guides` with `projection_min` and `ink_span` with `span_min`. The ordinary guide
count and span thresholds only apply to cutting by the rules themselves.
The optional geometry probe can add processing time. It does not change the routing criteria.

If `tried=1` and `model_loaded=0`, the line reader could not start. The document carries
`handwriting_reader_unavailable`. Check `load_error` for the cause (1 for missing or
unverified weights, 2 for an import failure, 3 for other initialization errors).
Release wheels include the default reader. A source checkout can reuse the same
pinned weights from an installed wheel in that Python environment. If neither copy
is available, install the default reader explicitly with
`python -m heocr --download-model heocr-reader-handwriting-v1.2`. For `--hw-nc`,
install the separate non-commercial bundle with
`python -m heocr --download-model heocr-reader-handwriting-nc`.

By default, ordinary Hebrew OCR also compares printed text with handwritten responses on ruled
worksheets. It tries the original page and a straightened view using the bundled handwriting
reader. A winning response reading omits printed prompts and marks that limitation in the
document. Use `--no-hw-auto-page` or `handwriting_auto_page=False` to preserve ordinary OCR.
An explicit handwriting configuration, a selected print model, a different language or a
specialized OCR route takes precedence. Disabling handwriting lines also disables this default.
No external manuscript model or noncommercial weights are selected automatically.

The explicit form of the worksheet comparison is

```sh
heocr worksheet.png -f json --hw-page-path ruled --hw-page-mode competing --hw-page-rectify
```

The Python equivalent is `heocr.extract(path, handwriting=heocr.HandwritingPageConfig("ruled", mode="competing", rectify=True))`.
This can run several readers per page. A detected code, a missing check, turned print, a detected table
or a strong print reading keeps ordinary OCR. Unlike the geometry-only screen, regular guides with ink
can supply evidence on mixed worksheets. The comparison weighs ink inside line boxes, clipping,
double coverage, line heights, agreement with the guides and the reader’s CTC confidence and entropy.
The original wins a tie with a straightened reading. Marginal evidence leaves ordinary OCR in place.

With a pinned `heocr` or `kraken-own` detector this mode still tries response guides first. When
guides are absent it can also try manuscript lines on sufficiently handwritten-looking pages.
A ruled winner returns **only responses** and marks the other content unread. Check
`page.signals.hw_page_auto` for the selected `hypothesis`, relative `scores` or a `veto`.
Scores are heuristic. Printed forms can resemble handwriting, and damaged barcodes can escape detection.
Keep the original for review. This option never enables a non-commercial reader on its own.

For a bent sheet, add `--hw-page-rectify` to any explicit `--hw-page-path`. In Python, use
`HandwritingPageConfig("ruled", mode="confident", rectify=True)` for a worksheet, or set `rectify=True`
on your existing manuscript config. After routing admits a handwriting attempt, the pinned local UVDoc
model checks the bend and, when needed, straightens the image before finding lines. Boxes and ink
coverage refer to the original page. This extra CPU step is off by default. It does not rotate sideways
pages or guarantee a better reading.

The page signal `hw_page_rectification` records the handwriting attempt, even if confident mode keeps
print. `applied` means the handwriting reader used a flattened image. `flat_enough` and `unavailable`
mean it used the original image because the bend was small or the model was missing. `fallback` means
the transform or mapped boxes were unusable, exceeded the pixel budget, or yielded no readable lines.
The original image is retried when time remains. The usual unread and worksheet coverage flags still apply.

In auto mode the page's `signals.hw_page_auto` records the gate score, `handwritten`, `print_weak`, `print_confidence` and
`routed`. Both routing modes require `kraken-own`, `heocr` or `ruled`. With `kraken-blla` neither routes a page,
the document is flagged `hw_page_auto_needs_own_segmenter` and `options.handwriting.routing` is `off`. The gate needs
SciPy (the `handwriting` extra); without it every page reads as print and the document is flagged
`hw_page_detector_unavailable`. `--hw-page-reader MODEL.onnx --hw-page-reader-sha256 HEX` replaces the bundled
line reader with a local one of the same inputs and outputs, for example a smaller model for phones.

In Python: `heocr.extract(path, handwriting=heocr.HandwritingPageConfig("kraken-blla"))`, or
`HandwritingPageConfig("kraken-own", segmenter_model=..., segmenter_sha256=...)` (or `"heocr"` with an ONNX file); `mode="auto"`, `reader_model` and
`reader_sha256` as on the command line. `heocr.handwriting_page.read_lines(image, segmenter, reader)` runs the three
steps on one image without a document.

Each line read is a block with `ocr.engine: heocr-reader-handwriting` and the flag `hw_page_lines`, its box the
line's. The page's `signals.handwriting_page` holds the counts: `lines_detected` (the segmenter's lines),
`lines_read`, `lines_unread`, and of those `lines_empty`, `lines_skipped` (no usable polygon), `lines_failed` and
`lines_unread_time_limit`, and `chars`. It behaves as forced handwriting does above: a line read as nothing is left
out and counted (page flag `handwriting_lines_unread`, `signals.handwriting_lines_unread`) and never voids the page.
In force mode the command exits with 1 and reports the page as unread (`handwriting_forced_unread`) if it finds
no lines (`hw_page_no_lines`), reads no text (`hw_page_no_text`), or cannot load the segmenter
(`hw_page_segmenter_unavailable`) or the line reader (`handwriting_reader_unavailable`). It never tries print OCR instead. In auto mode such
a page takes the ordinary OCR, flagged with the same status. The segmenter's and the reader's checksums are in
`producer.components`; no path is recorded.

## Whole-page VLM reading (opt-in heavy and light modes)

**What it is for: table structure.** heocr first reads the document as it always does. Then every page it read by
OCR, of a PDF or an image file, is read again by a whole-page vision model with a HeOCR LoRA adapter trained to write
Hebrew pages as paragraphs and HTML tables, and one reading is kept per page. Pages with a text layer keep heocr's
reading and are not sent to the model. Neither mode runs on a laptop CPU in reasonable time: the light mode took
about 8 minutes and 38 GB of memory for one table page on a laptop CPU.

**When it runs by itself.** heocr uses the VLM without being asked only when all of this holds, and then reads again
only the pages on which heocr itself found a table (`options.vlm.pages` is `"tables"`):

- a CUDA GPU is present, with at least 78 GiB for the heavy mode or 22 GiB for the light mode (Apple's MPS and CPUs
  are never used by themselves);
- the mode's packages are installed (`heocr[heavy]` or `heocr[vlm]`);
- the pinned base and adapter are already in the Hugging Face cache. Heavy mode also needs the merged copy in
  the model cache. For light mode, `$HEOCR_VLM_ADAPTER` can point to a local adapter directory instead. An incomplete
  override disables automatic light mode. The automatic pass never downloads or merges models.

The heavy mode is preferred when both qualify. Everywhere else heocr's reading is unchanged, byte for byte, and the
model files are looked for before torch is imported, so a machine without them pays nothing. `--no-vlm`,
`vlm=None` in `extract`, or `HEOCR_VLM=off` turns it off; the `--vlm-*` options choose a mode explicitly, as before.

| | **heavy** (the default mode) | **light** |
|---|---|---|
| Model | heocr-vlm-documents v6: Qwen3-VL-32B-Instruct (revision `0cfaf481`) + LoRA adapter, merged into bf16 | heocr-vlm-documents v4: Qwen3-VL-8B-Instruct (revision `0c351dd0`) + LoRA adapter |
| Engine | vLLM 0.11.0, pages in batches | HF transformers, one page at a time |
| Arm | `v6-32b` | `v4` (or `v5`) |
| Install | `pip install "heocr[heavy]"` (Linux, CUDA) | `pip install "heocr[vlm]"` |
| Hardware | one CUDA GPU with 80 GB (A100 or H100 80GB); refused below 78 GiB | in practice one GPU with about 20 GB (bf16) |
| Disk | the base (66.7 GB) and one merged copy of it (about 67 GB) | the base (about 17 GB) |

**Heavy mode.** Its accuracy is not measured on a held-out set yet: a registered test read on real scanned tables is
pending. Measured on one A100 80GB with batches of 32 pages: 0.56–0.58 minutes per page, about $0.011–0.014 per
page at community-cloud GPU prices and $0.020–0.022 on secure cloud, plus about 20–30 minutes of one-off start-up
(downloading the base, merging the adapter, loading vLLM). The merged copy is kept on disk, so the merge is done once
per base revision and adapter. vLLM is started again for each document (about 2 minutes), so a few pages at a time
read at about 1–2.5 minutes per page.

**Light mode.** The 8B reader of 0.4.10, routed by the *v03 router* (below). Its accuracy is not measured on a
held-out set yet either. When it is, the card shows the share of table values read (value recall) and table
structure (TEDS) side by side, never one without the other: v03 trades some structure for values.

For each page one reading is kept. The *v02 router* (heavy mode, and arm `v5`):

- heocr's page is kept when the model's reading has no table cell, or when the reading did not end cleanly (it hit
  the token limit, said `<incomplete/>`, or was stopped for looping) and has fewer than half as many words as heocr's page;
- otherwise the model's page replaces heocr's, tables included.

The *v03 router* (light mode, arm `v4`) adds one rule to v02: heocr's page is also kept when heocr's page shows at
least 20 numbers (tokens with two digits or more) and the model's reading has fewer than 0.9 times as many. The 8B
model can end a long table cleanly and still leave rows out. heocr's reading then keeps those values, with less of
the table's structure. The page's `signals.vlm.reason` is `fewer_numbers`, and `options.vlm.router` names the router.

Readings are greedy, with a repetition penalty of 1.05, at most 8,192 new tokens per page, and a stop when the end of
the reading starts repeating itself. In the heavy mode that stop is a check on each finished reading: it is cut where
the light mode would have stopped (the first multiple of 16 tokens at which the tail repeats), then trimmed to one
copy of the repeated part as in the light mode. A heavy reading can differ slightly from run to run and with the
other pages in its batch (vLLM's GPU kernels), not with the order of the pages. Arm `v5` (light) also stops on three identical table
rows and reads a page that did not end cleanly a second time with a stronger penalty.

```sh
# heavy: a local snapshot of the 32B base, or its pinned revision from Hugging Face
heocr scan.pdf -f markdown --vlm-base /path/to/Qwen3-VL-32B-Instruct
heocr scan.pdf -f markdown --vlm-base hf://Qwen/Qwen3-VL-32B-Instruct@0cfaf48183f594c314753d30a4c4974bc75f3ccb \
    --vlm-merged-dir /scratch/heocr-merged
# light
heocr scan.pdf -f markdown --vlm-mode light --vlm-base /path/to/Qwen3-VL-8B-Instruct
```

```python
from heocr import VlmConfig, extract

if __name__ == "__main__":  # needed in a script: vLLM may start its engine in a new process that imports it
    heavy = extract("scan.pdf", vlm=VlmConfig(base=base_32b))
    light = extract("scan.pdf", vlm=VlmConfig(base=base_8b, mode="light"))
```

heocr checks the GPU without starting CUDA in the calling process, so vLLM can start its engine process by forking.
If CUDA is already started there (by the caller, or because `nvidia-smi` is missing), vLLM starts a new Python
process instead, which imports the caller's script again; the `if __name__ == "__main__":` guard keeps that import
from reading the document a second time.

When you request a mode explicitly and omit `--vlm-adapter`, heocr fetches the two adapter files at a pinned
Hugging Face revision. It checks their SHA-256 digests before loading them.

- Light mode uses [HeOCR/heocr-vlm-documents-light v4.0](https://huggingface.co/HeOCR/heocr-vlm-documents-light/tree/f40d43ce8878bc2296e8755936645e25b3141e56)
  with a local snapshot of `Qwen/Qwen3-VL-8B-Instruct` at `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.
- Heavy mode uses [HeOCR/heocr-vlm-documents v6.0](https://huggingface.co/HeOCR/heocr-vlm-documents/tree/9f560cf768a9018c768e1bb78195d05905a41382).

To supply the adapter yourself, pass a local directory or `hf://OWNER/REPO@COMMIT` with a full commit hash.
The experimental light arm `v5` still requires an explicit adapter.

In the heavy mode the base is a local directory or `hf://Qwen/Qwen3-VL-32B-Instruct@0cfaf48183f594c314753d30a4c4974bc75f3ccb`,
downloaded into the Hugging Face cache. Its config and weight index are checked by SHA-256 on every run and its
other files by size; before a merge every weight shard is checked by SHA-256. The merge runs in its own process and
writes the merged copy under `--vlm-merged-dir` (`VlmConfig(merged_dir=...)`; by default `vlm-merged` in heocr's model
cache, `$HEOCR_MODELS` or `~/.cache/heocr/models`), keyed by the base revision and the adapter's SHA-256; it needs
about 70 GB free there. `--vlm-batch N` sets the pages per vLLM batch (default 32). Without vLLM, without a CUDA GPU,
or with a GPU under 78 GiB, `extract` raises `heocr.VlmUnavailable` (the command line prints the reason and exits with 1)
before heocr reads the document. In the light mode the base must be a local snapshot; when it is a Hugging Face cache
snapshot its revision is checked.

In the record, `options.vlm` names the arm, the model, the base and its revision, the adapter and prompt SHA-256 and
the router; in the heavy mode also `mode`, `engine` (`vllm`), `weights` (`merged-bf16`) and `batch`. Each page read by
the model has `signals.vlm`: its status, whether the second reading was used, which reading was kept and why, the
time and the SHA-256 of the model's text; in the heavy mode the time is the batch's time per page and `batch` is the
batch's size. A page the model's reading replaced has route `vlm` and the flag `vlm_unverified`; its blocks carry no
word or cell coordinates, and heocr's notes on that page go with heocr's reading. A model reading that was kept
although it did not end cleanly is an unread entry (`vlm_truncated`, `vlm_incomplete`, `vlm_loop_stopped`,
`vlm_row_stopped`); a page where the model failed keeps heocr's reading with `vlm_inference_failed`; a missing runtime
or a wrong adapter found while loading is one `vlm_unavailable` entry and heocr's reading stays as it is.
`time_limit` covers the model's pages too; in the heavy mode a batch that has started runs to its end.

### Model card: heocr-vlm-documents v6 (the heavy mode's model)

- **What it is:** a LoRA adapter (rank 16, alpha 32, on the language model's q and v projections, 128 modules) for
  Qwen3-VL-32B-Instruct at revision `0cfaf48183f594c314753d30a4c4974bc75f3ccb`. heocr merges it into a bf16 copy of
  the base and serves that with vLLM. Adapter files: `adapter_model.safetensors` SHA-256
  `fa1ccc7a706df8356661f3757ab4cd1a4a2a03947120b37cd7812d2b6f4a5458`, `adapter_config.json`
  `ea14896a9ba2154177e23e95038c9b036a32a431a7f127bd75474524914b440e`.
- **Task:** a Hebrew document page image in; its text in reading order out, as paragraphs and HTML tables (row and
  column spans), or `<incomplete/>` when it cannot read the page. One fixed prompt (SHA-256 `56151a1b…`).
- **Licence:** the base is Apache-2.0 (Qwen); the adapter is Apache-2.0. vLLM is Apache-2.0.
- **Training:** the v4 recipe of heocr-vlm-documents v4 on the 32B base: one epoch, context 12,288 tokens, target up to
  8,192 tokens, learning rate 1e-4, pages with long targets (2,000 tokens or more) seen twice.
- **Training data:** 1,242 page images; no DEV or test page, and no row sharing a DEV v3 reference value.
  - 738 invented documents rendered by HeOCR's document generator (CC0);
  - 24 rendered pages of HeOCR's own Hebrew text corpus (CC0);
  - 412 rendered table pages from Central Bureau of Statistics spreadsheets (CBS Open Licence);
  - 6 pages of enacted law (no copyright, Israel Copyright Act 5768-2007 s.6);
  - 62 page views (31 table excerpts, 2 views each) from 11 public PDF documents published without an open licence
    (NGO 7, academic 4), used under fair use. They come from a collection of 150 public documents (government and
    municipal 37, NGO 79, academic 34) that went through four screens: commercial publisher, personal data,
    robots.txt and text-and-data-mining opt-outs, and terms of use; 96 passed. Only page images and text are kept, in
    private storage, and the documents are not redistributed. To have a document left out of future training, open
    an issue at https://github.com/HeOCR/heocr/issues.
  - Validation: 47 invented pages.
- **Memorization check:** before release, all 62 page views from the documents without an open licence were cut to
  their top third and read by the merged model. No reading went on beyond what the crop shows: the longest run of
  words not visible in the crop was 49 (threshold 50), and no paragraph was reproduced; on 20 unseen control pages it
  was 4.
- **Evaluation:** not measured on a held-out set yet; a registered test read on real scanned tables is pending.
- **Weights:** [HeOCR/heocr-vlm-documents](https://huggingface.co/HeOCR/heocr-vlm-documents), tag `v6.0`.
- **Limits:** trained and checked on table-heavy document pages; its readings are unverified (no coordinates) and
  routed against heocr's own page; one 80 GB GPU.

## Reading the record

A block of `notice.pdf`, from `heocr notice.pdf -f json`:

```json
{"id": "b0", "kind": "text", "role": "body", "source": "text_layer", "tool": "heocr.pdf", "flags": [], "repairs": []}
```

Its page: `{"index": 0, "class": "T1", "route": "text_layer"}`.

**Where the text came from.**
- `source` is the route: `text_layer`, `office_xml`, `converted_docx` / `converted_xlsx` / `converted_pptx`, `html` or `ocr`.
- `tool` is what read it: `heocr.pdf`, or for OCR, the Tesseract version.
- For a PDF, each page's `class` (T1–T6) and `route` say how it was read.
- An OCR block also has `ocr`: its engine, settings, confidence and `status: "unverified"`. OCR text is never presented as verified.

**Roles.**
- `body` is the document's text.
- `header` and `footer` are running headers, footers and page numbers.
- `footnote`, `endnote` and `comment` are notes, tied to their place by `note_refs`.
- `textbox` holds shapes outside the flow, `navigation` web menus, and `notes` speaker notes.
- Only `body` and `textbox` make up the main flow of `doc.text`. The others follow it, so a reader that only wants the body can filter by role.

**Repairs** fix characters the source meant, but its font or producer broke, such as reversed brackets or `ð` for `נ`. Each one fires only on evidence. It is logged in the block's `repairs`, with the rule, the code points and the counts. `repairs=False` turns them all off.

**Flags** mark where the reading is a guess, or where heocr kept something as read because the evidence was too thin. For example:
- a one-line document with one bracketed phrase can't show whether its producer mirrored brackets, so the block is flagged `rtl_brackets_unverified` and its brackets are left as the layer holds them;
- `unruled_table`: a table inferred from layout alone;
- `ocr_short_for_ink`: ink that OCR left unread; on a photo read piece by piece, text that was found but could not be read;
- `reading_order_unresolved_columns`: side-by-side text in an unknown order.

The full list is in [record.md](record.md).

**`unread`** is what was not read. Each entry has a `scope` (`document`, `page` or `block`), a `reason`, and where possible the `page` and a `bbox`. A document is only fully read when `unread` is empty. Check it before trusting the text as complete.

## Limits: `max_pages` and `time_limit`

`max_pages` (2,000 by default; `--max-pages`) bounds the pages or image frames read from one document, since each may cost an OCR run. The rest become one `unread` entry, and the document is flagged `page_limit_reached`:

```sh
heocr chapters.pdf --no-ocr --max-pages 2
```

```text
heocr: unread: page_limit (pages 3-3 of 3 not read (max_pages=2))
```

`time_limit` (none by default; `--time-limit SECONDS`) is a safety net for the whole document, conversion and OCR included. It is off by default, so the same file always gives the same record, whatever the machine's speed. When set, it is checked before each page, image frame, embedded image and page of number checks. The step under way finishes, since each Tesseract and LibreOffice call has its own timeout. What is left is never dropped:
- pages or frames not read become one `unread` entry with the reason `time_limit`;
- an embedded image not read becomes a `figure` block with its own `time_limit` entry;
- numbers left unchecked flag `numbers_not_checked`.

The document is flagged `time_limit_reached`, and the limit is recorded in `options.time_limit`.

```python
doc = heocr.extract("long-scan.pdf", time_limit=600)
if "time_limit_reached" in doc.flags:
    print([u.detail for u in doc.unread if u.reason == "time_limit"])
```

## The number checks

heocr can read numbers a second time. Every second reading is logged next to the first, and a reviewer or a program can revert it. By default it does so for the numbers of scans, and for text-layer lines whose digit groups look reversed.

**On text-layer PDFs,** `check_numbers` chooses which lines are read again by OCR of their own image:

| `check_numbers` | |
|---|---|
| not given (default), `"suspect"` | Only lines with a reversed-looking digit group (`000,005,8`): the evidence the `reversed_digit_groups` repair needs |
| `"tables"` | Also every table cell with an amount, a percentage or a date |
| `"all"` | Every line and cell with them; trustworthy disagreements are flagged |
| `False` (`--check-numbers off`) | No second reading |

A digit group is repaired only when the second reading confirms one of its two readings (`digit_groups_confirmed`). Otherwise it stays as read, flagged `digit_groups_suspect`. A block whose numbers disagree with the second reading is flagged `number_disagreement`, and one whose numbers could not all be confirmed is flagged `numbers_unconfirmed`.

**On OCR pages,** the numbers of scans and scanned PDF pages are read again by default, and on photos only doubtful ones in short lines and table cells (see below): reading every number of a photo again breaks more of them than it mends, and takes much longer. `--check-numbers suspect` (or `tables`, `all`) reads a photo's numbers again too, and `--check-numbers off` reads all of them once. Words with digits are read again by Tesseract's `eng` model, the number model, which reads digits better than `heb`. So are number segments, cut section labels, and the whole page once more. A reading replaces heb's only on fixed rules:

**On photos,** a figure alone in its table cell is easily read wrong, because the text detector's box around it can take in the ruling line beside it. heocr looks again at a number that was read with a confidence under 90, or whose box other ink runs through. It is cut out by its own ink, without the line, and read by the page's recognizer in two sizes and by the `eng` model:

- **One to three digits that stand alone** become what two of the four readings agree on (the first one counts), unless another reading is sure of something else. The changed ones are in `checks.number_readings` with `lone: true`, and the block is flagged `numbers_from_second_reading`.
- **Where they don't agree,** a table cell with one or two digits is left empty. `unread` then has an entry `table_figure_unconfirmed` with the cell's place and what was read.
- **A longer number** is never changed. One that no second reading bears out is flagged `table_figures_unconfirmed` on its cell or line, its block and the page, and the command line asks to check it.
- the number model must be confident, or the label sequence must vouch for it;
- it never adds text that heb did not read.

Each replacement is in the block's `checks.number_readings`, with both readings, their confidences and the model, and the block is flagged `numbers_from_second_reading`. A reading that was not used is logged with `used: false`.

In scanned tables, each number cell keeps every model's reading in `readings`. A cell whose readings differ, neither confident, is flagged `table_cell_unconfirmed`. When the readings of a cell with one figure disagree on its plus or minus, the mark on the page decides (`table_cell_sign_checked`); if its shape is unclear, the cell is flagged `table_cell_sign_unconfirmed` and listed in `unread` with the readings. When the line reader's figure differs from two readings that agree on another figure, or three readings hold three figures, the cell keeps its text and is flagged `table_cell_figures_differ` and `table_cell_unconfirmed`, with the readings in `unread`. Cells that read as no number in a column of numbers, or as noise, are flagged too, and listed in `unread`.

Without the `eng` model, heb reads the numbers alone, and the document is flagged `numbers_read_with_main_model`.

### Flags for numbers OCR may have missed (experimental)

A number that OCR drops leaves nothing in the text to check. `--ocr-flag-numbers` (`ocr_flag_numbers=True`), off by
default, asks Tesseract's `eng` model about the page image again:
- **a scanned table cell** with ink: where `eng` reads more numbers than the cell's text holds, the cell is flagged
  `number_possibly_missed`;
- **ink outside every word read** on an OCR page: where `eng` reads a number there, `unread` gets a
  `number_possibly_missed` entry with the region's `bbox` (at most 24 regions a page, those with the most ink).

Both readings are kept, and **no text changes**: text, Markdown, CSV, XLSX and DOCX are the same with the option on or
off. Treat a flag as a place to look: `eng` can read letters or marks as digits. **No flag does not mean nothing is
missing**: a number misread in place, or dropped inside a word's box, has no unread ink. The option does not cover
image regions on pages read through their text layer, or the hosted and handwriting readers. It costs one more
Tesseract call per inked table cell and per region; with a `time_limit`, that time can leave later pages unread. Its
thresholds are provisional, and it is not measured on a held-out set yet.

### Fill-in forms with dotted leaders (experimental)

A row of dots beside a label can keep Tesseract from reading the label, value or caption next to it, and the dots come out as junk. `--ocr-drop-leaders` (`ocr_drop_leaders=True`), off by default, paints over long rows (12 or more) of small, evenly spaced dots in the image Tesseract reads. Ellipses, decimal points and shorter rows stay, and table rules are still found on the page as it was. The thresholds were set on made-up pages and are not measured on a held-out set yet, so compare the result with the page.

### Printed tick boxes on scans

OCR has no sign for a tick box, so a scanned form does not say which option was chosen. On scans heocr finds square and round boxes by their shape and writes them in their line, before the option as printed: ☐ empty, ☑ ticked, ☒ crossed. `-f forms` reads these signs.

- A box whose state is not clear gets no sign. `unread` then has a `checkbox_state_unsure` entry with its place.
- A box needs print beside it. One as small as the letters counts only when it is drawn thinner than they are, stands alone, and is not the only one on the page, so that a ם or ס is never taken for a box.
- Boxes in very heavy black-and-white scans, or with broken frames, can be missed. No sign does not mean that there is no box.
- Photographs are not covered.
- `--no-ocr-tick-boxes` (`ocr_tick_boxes=False`) turns it off.

The thresholds are provisional, and not measured on a held-out set yet.

### Numbers written one digit to a box

An ID number, a date or an account number on a form often has a box for each digit, and the lines between them keep OCR from reading it. On scans heocr finds a single row of five or more equal boxes, joined, apart or open at the top. It sets the digits side by side without the lines, and reads them three times.

- The number is written only when there is a digit for every filled box and all three readings agree. Two are enough for nine digits that pass the check digit of an Israeli ID or company number. Nine digits that do not pass it are written too, and their block has the flag `digit_boxes_check_digit`.
- Otherwise nothing is guessed: `unread` has a `digit_boxes_unsure` entry with the place.
- Only digits are read, not letters in boxes. Rows that are part of a larger table are read as a table.
- `--no-ocr-digit-boxes` (`ocr_digit_boxes=False`) turns it off.

The thresholds are provisional, and not measured on a held-out set yet.

### Print under stamps, coloured pens and shading

A stamp over a name joins its letters, and OCR misreads the line or drops it. On scans heocr finds other ink that crosses the print. It takes that ink out of the image Tesseract reads, and leaves the print as it is. There are two choices:

- `colour` (`ocr_under_stamps="colour"`), the default: coloured ink only, on a colour scan.
- `all` (`ocr_under_stamps=True`): also ink that is paler than the print, and grey shading behind a value. On a page copied several times, a thin line can be paler than the rest too, and some of it can be lost.

- What the stamp itself says is read on its own, and given after the page's text when it reads surely (block flag `ocr_stamp_text`).
- A confident reading of the same complete multi-line paragraph replaces its weak first reading in place (block flag `ocr_stamp_text_reconciled`).
- A word under such ink that was not read surely is listed in the page's signal `ocr_under_stamps`, and its block has the flag `covered_by_stamp`. Check such words and figures against the page.
- Ink as dark as the print, such as a black pen or anything on a black-and-white scan or fax, cannot be told from it and stays.
- A full-page sheet of numbers is read in the same way: the ink goes before heocr looks for the sheet's columns.
- `--ocr-under-stamps off` (`ocr_under_stamps=False`) turns it off. Photographs are not covered.
- A page in thin, light print, or whose own print is pale in places (worn toner, a faint copy), is left alone, except for coloured ink.

The thresholds are provisional, and not measured on a held-out set yet.

### Photographed pages

The photo reader needs no download: its text detector and the network that flattens the sheet are in the release wheel.

Tesseract's page layout is made for flat scans. On a photo the sheet is tilted and bent and the light is uneven, so it can drop lines, join table cells or read a table column by column. heocr reads a photo differently:

1. A bent sheet is made flat: a small network ([UVDoc](https://github.com/tanguymagne/UVDoc), MIT licence) tells how it lies on the photo. On a curled or steeply seen sheet the lines stand close together and aslant, and the detector can join or miss them. Such a photo is read both ways, as it lies and flat, and the surer reading stays; a photo of a flat sheet is read once.
2. A text detector (PP-OCRv5 mobile by PaddlePaddle) finds the pieces of text: lines, and the cells of a table.
3. Each piece is cut out along its own bend and read by the page's Tesseract model, in batches.
4. The pieces are put in order by their positions, after the tilt of the sheet is taken off: columns of running text one after the other (also three, or the columns of an open book: its right page first), tables in rows, anything else row by row.

It applies to image files that look like photos: the paper is lighter here and darker there, or the file is a JPEG that names no resolution, as chat apps save them. It applies as well to a PDF page that is one photo and nothing else, with no usable text layer (what a phone scanning app writes): the picture is read at its own resolution as an image file would be, and every box is in the page's coordinates, with its `/Rotate` entry and crop box applied (signal `photo_in_pdf_dpi`). A scan or a PDF scan with clean paper is read as before; only when heocr's own reading of it reports four or more table cells it misread, or 8% of the filled ones (`table_cell_garbled`, `table_cell_not_a_number`), or when a table without lines came out column by column, is it read piece by piece too, and that reading replaces the ordinary one unless the ordinary one has clearly more sure letters (flag `ocr_pieces_for_misread_tables`). Every figure in its tables is then read once more by itself. One that neither the same recognizer in two sizes nor Tesseract's `eng` model bears out is flagged `table_figures_unconfirmed`: the cell (or the line, in a block flagged `ocr_rows`), its block and the page, with the number of such cells and lines in the page signal `ocr_table_figures_unconfirmed`. The command line says so on stderr. Check those figures against the page. A sideways or upside-down photo is turned first: the pieces show which way its lines run, and a small classifier that comes with heocr looks at a few long lines to see where its head is. Only when it can't tell are those lines read both ways up. When the words average under 85 confidence, the page is read the ordinary way too, and the reading with more sure letters stays.

Each piece is made level along its own ink, its leaning letters are stood up, its light is evened out and its edges sharpened before it is read; doubtful pieces, and photos that read badly as a whole, are read again from another preparation. A photo that stays hard to read carries the `ocr_short_for_ink` warning: check its figures against the photo.

The page has the flag `ocr_photo_pieces` and the signal `ocr_pieces`, and `ocr_sheet_flattened` when the reading of the flat sheet stayed. All boxes are those on the photo as it was taken; the box of a line on a curled sheet goes around the whole line. Without the flattener's file the photo is read as the sheet lies, and the document has the flag `sheet_flattener_unavailable` (`heocr --download-model uvdoc_flat_int8` adds it). If the photo detector is missing or cannot be opened, HeOCR reads the photo the ordinary way and flags the document `photo_detector_unavailable`. To add a missing file, run `heocr --download-model ppocrv5_mobile_det`. `--no-ocr-photo-pieces` (`ocr_photo_pieces=False`) turns the photo reader off. Opt-in readers and layouts, and the fixed profiles, are not replaced by it.

Text may be missing when at least a tenth of the text found on the photo, by its length along the lines, gave no words or only doubtful ones (averaging under 60 confidence). The page then has the flag `ocr_short_for_ink`, the status `partial` and an `unread` entry with that share; `coverage.pieces_unread_share` has it on every such page. Other OCR pages measure the ink outside the lines that were read (`coverage.ink_outside_ocr_share`), which on a photo would count the desk and the shadows. Text the detector did not find is not in the share, nor are words that were read wrongly but with confidence.

Tables on a photo are found from the places of the pieces alone, with no ruling lines. A piece that stands under a cell of the row above, one line gap away (the gaps between the lines of a table fall in two groups: inside a cell, and between rows), is the next line of that cell: the cell keeps both lines, joined with a line break, and the row stays one row. Columns that lean on a tilted sheet are followed, and two tables side by side, whose rows are not at the same heights, are two tables.

Known limits: a table whose rows are as close together as the lines of one cell (no ruling lines to tell them apart) keeps one row to a line, as does a table whose cells all wrap alike; a table on a badly curled sheet, whose cells of one row stand at different heights, or with columns that lean differently across the page, may not be found; two tables side by side whose rows happen to stand at the same heights, or one wide table with a wide gap in it that a curled sheet makes look like two, can be read wrongly; and a heading line of one cell right under the table's first row can be taken for the cell's next line.

### Short text the page layout leaves out

On a scan, Tesseract's page layout can leave out a short piece of text: a figure alone in its column, a page number, one word. The same page at another size or angle may have it. So after a scan is read, heocr looks at the ink that no line or table covers. Marks as high as the page's own words, next to each other in a row and with paper around them, are cut out and read by themselves. Frames and rules are taken out first, so a value in a drawn box is found too, and faint print is judged by the page's own ink. When Tesseract took a box with a label and a figure for one doubtful letter, that letter is dropped for what is read in the box.

- A word counts when it is read the same at two sizes, and surely. A figure counts only when the number model (`eng`) reads the same figure too.
- What is read goes between its neighbours of the column when Tesseract read that column by itself, else into the line of its row. The page has the flag `ocr_short_text_recovered`.
- What looks like text and is not read surely goes to `unread` with its box (`ocr_short_text_unread`), and the page's status is `partial`. Without `eng`, that is every figure left out.

It runs on image files and on PDF pages read by OCR, not on photos. A page with nothing left out is read as before. A digit left out in the middle of a line, or inside a word that was read without it, is not found this way. `--no-ocr-recover-lines` (`ocr_recover_lines=False`) turns it off.

### Pages on their side or on their head

A half-turned scan or photo reads as noise, and one on its side reads as noise or as lines standing on end that cannot be laid out. `heocr` reads each page as it stands; when that reading is poor, it reads the page at its three other quarter turns too and takes a turn only when its lines lie flat and it reads far better. The page is then read again that way, with its tables. A photo read piece by piece is turned sooner, from its pieces and the look of a few of its lines (see above), and goes through these readings only when it still reads badly. A page that reads well costs nothing extra; one that reads badly at every turn costs three more readings (four when the first reading was of a straightened page or one without its tables) and stays as it was. The page has the flag `ocr_page_turned` and the signal `ocr_page_turn_degrees`, and every box is in the page's own coordinates.

It applies to page segmentation mode 3 (the default) and the ordinary readers. `--no-ocr-try-turns` (`ocr_try_turns=False`) disables this general retry. `--ocr-try-turns` (`ocr_try_turns=True`) adds the turns to the opt-in readers and layouts too.

### Dense numerical scans

Starting in 0.4.16, OCR automatically tries the bundled numeric lattice and header
grammar on scans that look like a dense table. No extra model download or TableFormer
configuration is required for a release install. Ordinary text, camera images, handwriting
and hybrid routes keep their existing readers. An image-only PDF with tinted cells can still qualify.

The reader verifies the cache and packaged copy of `numeric_lattice.json`. If neither
is usable, the first accepted grid can request the 6,252-byte classifier from the
pinned Hugging Face revision. The request contains no page data. HeOCR checks size
and SHA-256 before caching. Set `HF_HUB_OFFLINE=1` to prevent the request, or run
`heocr --download-model numeric_lattice` to prefill the cache. Documents with a time
limit use local copies only. If the classifier remains unavailable, the reader logs a
warning, keeps the simpler grid and header grammar, and flags `ocr_numeric_lattice_unavailable`.

The reader looks for repeated groups of ink along either axis. It checks a patch at
four rotations for confident numbers, then deskews a copy, suppresses long rules and
reads the sheet in single-block mode. A grid needs at least six supported rows,
three columns and adequate ink coverage. An unsuccessful automatic probe leaves
the original page with the ordinary reader, including TableFormer when configured.
The probe can add four patch OCR calls and one full sheet reading on a candidate.

The lattice scores separators and reading direction. A weak fit keeps the simple grid.
Above the numeric body the reader can merge consecutive centered titles, combine
wrapped labels and fit parent and child labels separated by a rule. The body keeps its
column assignments. Joining wrapped labels can move the first body row. Check the
result against the scan, especially sparse headings, missing columns and totals.

OCR can read a sign or a digit, such as `₪`, `:` or `2`, in a leftover bit of a ruling line.
The reader drops such a word from the table when its box is as thin as the line and no
print of its own, such as a dash or a letter, lies there. Dashes, longer words and signs read together with a real word stay. The table's
`ocr.thin_words_dropped` gives the number of dropped words.

Look for `ocr_numeric_grid`, `ocr_numeric_lattice` and `ocr_numeric_headers` on the page
and table to see which steps succeeded. The lattice digest is recorded without a file
path. Boxes remain in the original page coordinate system.

- Use `--no-ocr-numeric-headers` or `ocr_numeric_headers=False` to keep the grid's original headings.
- Use `--no-ocr-numeric-grid` or `ocr_numeric_grid=False` to skip the entire numeric path.
  `--no-ocr-scan-tables` also disables automatic numeric detection.
- Use `--ocr-numeric-grid` to force a grid attempt on scans that the ink check misses.
  Add `--ocr-table-turns` for an explicit orientation probe. The explicit orientation
  option can also run independently of the numeric grid.
- Use `--ocr-numeric-headers` to request the grid, orientation check and header pass explicitly.

#### Using a custom lattice

To replace the bundled classifier, pass both `ocr_numeric_lattice` (a local JSON file)
and `ocr_numeric_lattice_sha256` (its trusted digest). This requests the grid and
four-way orientation check explicitly. On the CLI, use

```sh
heocr --ocr-numeric-lattice lattice.json --ocr-numeric-lattice-sha256 "$LATTICE_SHA256" scan.pdf
```

To fit a local model from a source checkout, install SciPy in the training environment
and run `python scripts/fit_numeric_lattice.py sheets.jsonl lattice.json`. The output
must be a new file. The script prints the SHA-256 digest. Store it with the model's
training record. Inference uses NumPy and the existing reader dependencies.

Use authorized training sheets only. Keep all views of development sheets separate.
Each JSON line describes one sheet in the same upright, deskewed 300 dpi pixel frame,
with origin at the top left. Use both reading directions across the training set.

- Set `split` to `"train"`, `image` to a grayscale scan path relative to the manifest
  and `rtl` to a boolean indicating whether the first logical column is on the right.
- Provide `words` as OCR observations of the form `[center_x, center_y, width, height, text]`.
- Supply `x` and `y` as ordered lists of column and row boundaries including the outer
  edges, each `[pixel_position, confidence]` with confidence from 0 to 1. For a curved
  boundary use its median position. Lower the confidence for uncertain transfers.

### Latin review on OCR pages

The primary OCR model reads the page. With number checks enabled, the
English page pass can also propose Latin words in mixed Hebrew body text.
HeOCR asks a separate Tesseract reader using the installed stock `heb+eng`
models to confirm the eligible line crop in single-line mode (PSM 7). The
review requires matching text and word boxes. Confident Hebrew words and
protected digits and punctuation keep their original reading.

Selecting `heocr_modern_v1` sets the primary model. The mixed reviewer
continues to use installed stock Hebrew and English. The HeOCR-based mixed
reviewer produced the same fixture outputs in a paired check, so the product
keeps the stock reviewer. If either reviewer model is unavailable or the
review cannot confirm the proposal, the primary reading is retained. This English page pass and its mixed review belong to the number checks of
OCR pages, so `--check-numbers off` turns them off, and a photo has them only with `--check-numbers suspect`, `tables` or `all`.

For a reproducible product run, check the primary route in
`ocr.model_route` and pin the Tesseract binary plus every model recorded in
`producer.components`. A mixed review reports
`tesseract:latin_review_lang`, `tesseract:latin_review:heb.traineddata` and
`tesseract:latin_review:eng.traineddata` when its engine is loaded. These
components can appear even if every proposal is rejected. Applied
replacements are flagged `latin_from_second_reading` on the affected block.

## When something goes wrong

- **Where heocr keeps files:** downloaded models in the model cache (`HEOCR_MODELS`, else `~/.cache/heocr/models`); the tessdata folder each HeOCR Tesseract model runs from (the model and a copy of the installation's `configs`), made once per model, in `HEOCR_TESSDATA_CACHE`, else `~/.cache/heocr/tessdata` (both under `$XDG_CACHE_HOME` when it is set, `%LOCALAPPDATA%\heocr` on Windows). The tessdata cache is safe to delete when no heocr process is running; it is made again as needed. Versions before 0.4.16 left a `heocr-tessdata-*` folder in the system's temporary folder for every call instead; those can be deleted.
- **A tessdata folder of your own** (`TESSDATA_PREFIX`) must hold the `configs` folder of your Tesseract installation, not only models. Without `configs/tsv` Tesseract exits with code 0 but writes no TSV. With a stock model, each page is then flagged `ocr_failed`; with a HeOCR model, the OCR route is unavailable (`ocr_route_unavailable`). The `unread` detail names `configs/tsv`.
- **Checking an integration:** pass your made-up test page through `heocr` and check, in the record, `heocr.validate(record) == []`; the pages' `route`, `coverage.status` and `unread` (`partial` and `unread` mean something is known to be missing; `read` or `ocr` is no guarantee that nothing is, as OCR can drop text without noticing); the document flags (`bundled_model_unavailable` or `routed_model_unavailable` mean another model read it); and the model that read it, `producer.components["tesseract:lang"]`, with its hash in `producer.components["tesseract:<lang>.traineddata"]`, written as `sha256:<64 hex digits>`. Checksum options (`phone_model_sha256`, `crnn_sha256`, the handwriting and specialist pins) accept the digits with or without that prefix.
- **A page you expected text from is empty:** look at `unread` and at the page's `class` and `route`. `ocr_route_unavailable` means Tesseract or its `heb` model was not found. A page that OCR read and got no text from has the page flag `ocr_found_no_text`. Check that flag: the command still exits with 0. When OCR could not start and the document has no text at all, the command says so, also with `-q`, and exits with 1; when Tesseract itself is the cause, the document flag is `tesseract_unavailable`.
- **A photo comes out empty or garbled:** two experimental options may help. Both are off by default, and neither is measured on a held-out set yet, so compare the result with the page.
  - `--ocr-retry-empty` (`ocr_retry_empty=True`) reads a page again when the first reading has no word. The second reading uses Tesseract's local (Sauvola) threshold instead of one level for the whole page. It applies to page segmentation mode 3 (the default) and not to pages read through a table grid.
  - Either option's reading is kept only if its words' confidence averages at least 50. This guards against words read out of textures and blank sheets. The floor was set on made-up pages and the gap it relies on is narrow: on some made-up textures it still let words through, so it can't promise there is no noise.
  - `--ocr-straighten-photos` (`ocr_straighten_photos=True`) applies to image inputs, not PDFs. It looks for a turn of more than 3 degrees (heocr already straightens smaller ones) and less than 44, and turns the image before reading it. It does not handle pages turned by a quarter or half turn. A strongly textured background may mislead it.
- **An office file is not read:** `converter_unavailable` means LibreOffice was not found. `conversion_timeout` means it ran out of time.
- **Brackets, numbers or labels look wrong:** look at the block's `repairs`, `flags` and `checks`, and try `repairs=False` to see the text exactly as extracted.

To report a problem, see [the release notes](release-notes-0.1.0.md#reporting-issues). Never attach a real document or paste its text.
