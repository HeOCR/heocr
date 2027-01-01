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
crops and damaged updates raise errors. Do not silently change the text.

## Keep your corrected lines

Saving `hand.bin` also saves `hand.bin.lines` beside it. This second file
contains the line pictures in grayscale, your exact text and page IDs,
including the lines held aside. Both files stay on your computer. Use a
private folder outside cloud sync. Move them together and delete both
when you want to forget the hand. Saving refuses to overwrite either file.

A new reader needs a short teaching session, even if it knows the same
letters. Opening an earlier reader's update gives a `ReaderChangedWarning`
and uses the standard reader. Show that warning to the person. Never claim
a personal reader is active after this warning.

With the new reader installed, run one command in that folder.

```sh
python -m heocr.handwriting_adaptation hand.bin new-hand.bin
```

The command checks the new result on lines kept aside and saves it only
if it wins. It never turns it on. Check the comparison and preview another
page before using the new update. Keep the old files until then.

In Python, `reteach("hand.bin")` returns a fresh comparison just like
`teach(examples)`. Only the companion file is needed. For older updates
saved without one, pass the original pictures and corrections to `teach`.
An application that already saves scans, line boxes and corrected text
can also recreate the examples from those records.

Keep the update private, off synced storage and scoped to this collection.
Its binary contents are projection coefficients, a reader hash, a format
identifier and a checksum. They can reflect private data. A checksum detects
corruption but cannot authenticate the writer. Use only files you created.
To stop using it, drop the personal object and use the standard reader.
To forget it, also remove the saved file and any copies your application made.
