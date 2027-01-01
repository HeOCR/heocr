"""Invented native forms, decorated prose and documents with empty table cells."""

from tests.synth.pdf import PdfPage, TextLine, make_pdf

LABELS = ("משלוח בדואר", "איסוף מהסניף")
ROWS = (650, 618)


def choices(*, title="טופס בקשה", left=False, extra=(), omit=(), grid=False, annotation=False):
    lines = [TextLine(title, 510, 760), TextLine("שם המבקש: ____________", 510, 710)]
    paths = ["1 w"]
    for label, y in zip(LABELS, ROWS):
        lines.append(TextLine(label, 480, y))
        if y not in omit:
            paths.append(f"{392 if left else 488} {y} 12 12 re S")
    if grid:
        paths.extend(["320 610 190 60 re S", "320 640 m 510 640 l S", "488 610 m 488 670 l S"])

    def annotate(objects, pages, new):
        item = new(b"<< /Type /Annot /Subtype /Ink /Rect [488 650 500 662] /InkList [[490 652 498 660]] >>")
        objects[pages[0]] = objects[pages[0]].replace(b"/Type /Page", f"/Type /Page /Annots [{item} 0 R]".encode())

    return make_pdf([PdfPage(lines=lines, vector_paths=paths + list(extra))], add_form=annotate if annotation else None)


def symbols(hollow):
    # The same symbol-font code can look different. Draw its visible face at
    # the leading glyph, without a separate stroked rectangle.
    lines = [TextLine("טופס בקשה", 510, 760), TextLine("שם: ____________", 510, 710)]
    paths = []
    for label, y in zip(LABELS, ROWS):
        lines.append(TextLine("\uf0a8 " + label, 500, y))
        if hollow:
            paths.append(f"1 g 494 {y} 6 10 re f 0 g 494 {y} 6 6 re f 1 g 494.5 {y + .5} 5 5 re f 0 g")
    return make_pdf([PdfPage(lines=lines, font_name="Wingdings", vector_paths=paths)])
