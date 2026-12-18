# docling-heocr

Use [HeOCR](https://github.com/HeOCR/heocr) as a local Hebrew OCR engine in [Docling](https://docling-project.github.io/docling/concepts/plugins/). The plugin runs recognition on CPU and returns positioned text cells to Docling's standard PDF pipeline.

## Install and use

Use Python 3.11 or newer and install Tesseract with Hebrew language data (`heb`). In the Python environment that runs Docling, install the plugin and run it on a scan.

```sh
python -m pip install docling-heocr
docling --allow-external-plugins --ocr-engine heocr scan.pdf
```

The command writes Markdown. To run Docling's layout and table stages on CPU too, add `--device cpu`. The plugin requires Docling 2.152 or newer in the 2.x series. Loading external plugins enables third-party Python code in the environment, so use a trusted environment.

Hebrew is the default. You can specify `--ocr-lang heb` or `--ocr-lang iso:he`. HeOCR reads embedded Latin text and numbers within Hebrew lines. The plugin does not provide separate recognition models for other languages.

HeOCR uses local models and passes in-memory page images to the installed package. It disables HeOCR's update check, automatic model downloads and VLM use. Docling manages its own layout and table models separately. For offline use, [stage Docling's models](https://docling-project.github.io/docling/usage/advanced_options/#model-prefetching-and-offline-usage) first and set `HF_HUB_OFFLINE=1` before starting Docling.

## Python

```python
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_heocr import HeOcrOptions

options = PdfPipelineOptions(
    allow_external_plugins=True,
    accelerator_options=AcceleratorOptions(device="cpu"),
    do_ocr=True,
    ocr_options=HeOcrOptions(),
)
converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
)
print(converter.convert("scan.pdf").document.export_to_markdown())
```

## Reading order and layout

For a scan with no native text and a bitmap covering at least half the page, the default mode runs one full-page read. On mixed pages Docling selects regions and protects overlapping native text. Use `--ocr-mode full_page` to replace the text layer deliberately.

HeOCR emits logical Unicode. Each line keeps its position, reading direction and embedded number order. Locations are mapped from the OCR crop to page coordinates. Where a table lacks individual cell boxes, the plugin places its text in row bands. Missing recognition confidence is reported conservatively as zero. Check the log for unread-region warnings.

Docling can put separate left-hand blocks first even when OCR delivered the right column first. For scanned Hebrew prose with a continuous gutter, the plugin groups parallel columns into one text region and orders its cells top to bottom within each column, starting on the right. This preserves the reading sequence through Markdown export but may flatten paragraph breaks. Detected headings, tables and other non-prose regions separate groups. The grouping is conservative on irregular layouts, staggered columns and pages with native text. Use `--ocr-option rtl_columns=false` or `HeOcrOptions(rtl_columns=False)` to keep Docling's own layout grouping.

## Tests

After installation, from the [integration source directory](https://github.com/HeOCR/heocr/tree/main/integrations/docling-heocr), run `python -m unittest discover -s tests -v`. The tests use synthetic cells and images, the installed factory and Docling layout postprocessing. They require no downloaded weights, OCR executable or network.

For an end-to-end CLI check, use a Hebrew-capable font with Pillow's RAQM support, local Docling models, Tesseract and the released HeOCR wheel.

```sh
HF_HUB_OFFLINE=1 python tests/check_columns.py "/path/to/Arial.ttf"
```

The check creates an image-only PDF in a temporary directory and requires the shared heading and all 24 invented lines to appear exactly once in the correct Markdown order. Font changes or OCR errors can affect exact matches. No scans or fonts are bundled.
