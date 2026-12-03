# Magazine development fixtures (work in progress)

`magazine.py` writes fictional CC0 Hebrew text and geometric artwork to PNG,
with a JSON reference for each image. Reference boxes use pixel coordinates
from the top left. Text blocks are listed in the intended reading order; picture
and background boxes are separately listed under `objects`. The explicit scan
variant has mild blur and reduced contrast and keeps the same geometry.

The script needs Pillow and openly licensed Hebrew regular and bold TrueType
fonts. For example, Google Fonts' [Heebo, SIL OFL 1.1](https://github.com/google/fonts/blob/main/ofl/heebo/OFL.txt).
Fonts are not distributed here; SHA-256 fingerprints are stored in references.

```sh
python -m tests.synth.magazine --font /path/Heebo-Regular.ttf \
  --bold-font /path/Heebo-Bold.ttf --output /temporary/output --split open
```

The open split is pages 0–29 and the closed split is 30–59. Each is generated
only when explicitly selected, at 100, 150 and 300 dpi, both digital and light
scan. Do not open or generate the closed split until development is frozen.
These are synthetic development signals, not real-world benchmark results.

This is a preliminary fixture, not the requested finished study: it uses two
related templates, repeated invented sentences and a geometric illustration in
place of a photo. More independent layouts and text, verified producer order,
ordinary-page controls, a scoring harness and a frozen holdout protocol are
still needed. Bold is recorded at block level only when a bold font is provided;
this does not establish that OCR recovers bold style.
