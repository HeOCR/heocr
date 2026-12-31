# Try a local reader for one handwriting collection

The Python interface takes individual line pictures and exact corrections in
logical reading order. It works offline with the installed handwriting reader.
It never changes the reader used by ordinary document processing.

```python
from heocr.handwriting_adaptation import Correction, teach, open_reader

# Supply single-frame Pillow images and stable page IDs from your application.
examples = [Correction(image, text, page_id) for image, text, page_id in corrected_lines]
result = teach(examples)
standard = open_reader()
if result.verdict == "personal":
    # First show the comparison, warnings and affected lines to the person.
    if user_accepts(result):
        result.save(new_local_path)
        personal = open_reader(update=new_local_path)
        text, confidence = personal.read(next_line_image)
```

Start with at least five distinct corrected lines. Give every line a page ID
or omit the IDs entirely. The module reserves one complete page near a fifth
of the examples when possible. With a single page or no IDs it reserves a
subset of lines. It never fits again on that subset. A small check or one
using the same page is weak evidence. Preview a separate page before relying
on an update.

The comparison reports total character edits against the reserved text.
Only a strict reduction produces a file. Show the person every line that
got worse, even if the total fell. A wrong correction, another hand, or a
different page may defeat this check. Review the suggested teaching lines
as well. They are disagreements with the fitted reader, not verified errors.
The result's indices are zero-based in input order.

Pass the same `reader=` and `model_dir=` to both functions. The default uses
the installed reader. For `heocr-reader-handwriting-v1.4` or
`heocr-reader-handwriting-experimental-v0.1`, provide a local directory with
the versioned ONNX file and the accompanying
`heocr_lines_handwriting.alphabet.json` and
`heocr_lines_handwriting.priors.json.gz`. The files must match their pins.
No reader is downloaded. Unsupported characters, duplicate images, empty
crops and incompatible updates raise errors. Do not silently change the text.

Keep the update private, off synced storage and scoped to this collection.
Its binary contents are projection coefficients, a reader hash, a format
identifier and a checksum. They can reflect private data. A checksum detects
corruption but cannot authenticate the writer. Use only files you created.
To stop using it, drop the personal object and use the standard reader.
To forget it, also remove the saved file and any copies your application made.

## Suggest a few lines to correct

When the person wants to correct a limited number of lines, you can offer a
batch that spans a variety of predicted characters. Pass the original OCR
strings of candidate lines from one hand, in page order. Keep the line IDs
and pictures in your application. No model is loaded for this step.

```python
from heocr.handwriting_adaptation import suggest_lines

first = suggest_lines(readings)
more = suggest_lines(readings, offered=first, limit=3)
```

The result is a tuple of zero-based indices. The default limit is five.
Reuse the same input order and original readings, including for lines already
offered. Keep the whole history of offered indices when requesting another
batch. A repeated index in that history counts once.

Each step prefers the line adding the most new non-space characters,
including final letters, digits and marks. Ties favour characters seen on
fewer offered lines, then the earlier line. Misread characters can look
novel. Longer lines can take more typing, so keep the option to work in
page order. A suggestion never counts as a correction. Keep the comparison
and explicit choice described above.
