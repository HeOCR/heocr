# Magazine layout development fixtures

`magazine.py` generates fictional CC0 Hebrew text and procedural illustrations.
There are 60 magazine designs with varied page sizes, text, fonts and block
positions across five families, plus 300 ordinary pages. The ordinary set
includes letters, single-column prose, forms, tables, invoices, two-column reports and contents pages. The first 100 seeds retain the original prose and price-list controls. Each reference contains
the exact text of each line or label in intended reading order and its pixel
box. Photos are represented by procedural illustrations.

The font files are separate. Supply regular and bold fonts in pairs, such as
[Heebo](https://github.com/google/fonts/tree/main/ofl/heebo) and
[Alef](https://github.com/google/fonts/tree/main/ofl/alef), both SIL OFL 1.1.
The reference records the font file hashes. Use the same font and Pillow
versions across comparison runs.

```sh
python tests/synth/magazine.py --font /path/Heebo-Regular.ttf /path/Heebo-Bold.ttf \
  --font /path/Alef-Regular.ttf /path/Alef-Bold.ttf --output /temporary/output --split open
```

Each magazine design has digital and lightly blurred, lower contrast renderings
at 100, 150 and 300 dpi. The ordinary set uses one balanced raster variant per
page. Open pages are seeds 0–29, and closed pages are seeds 30–59. Generate or
read the closed rasters only after the reader and scoring protocol are frozen.

`scripts/magazine_study.py` runs OCR in memory and needs RapidFuzz and the
pinned default HeOCR model. The test suite needs neither. Use
`--all-variants` to score all six rasters per magazine design. By default
the harness selects one balanced raster per design. Point `PYTHONPATH` at
each reader checkout for a before-and-after comparison.

```sh
PYTHONPATH=src python scripts/magazine_study.py \
  --font /path/Heebo-Regular.ttf /path/Heebo-Bold.ttf \
  --font /path/Alef-Regular.ttf /path/Alef-Bold.ttf \
  --split open --all-variants --workers 4 > /temporary/open.jsonl
python scripts/magazine_study.py --summary /temporary/open.jsonl
```

Ordered character error uses Levenshtein edits after folding whitespace and
removing direction controls. Unordered character error allows arbitrary
character reordering before the same edit calculation. Neighbouring reference
lines earn credit when their boxes match separate OCR readings and the first
is emitted before the second. An unmatched or tied pair contributes zero.
Ordinary controls are compared using hashes of the complete records and plain
text with `--compare BEFORE AFTER`. These fixtures provide development
signals. They do not measure real-world OCR performance.
