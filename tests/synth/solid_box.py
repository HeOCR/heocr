"""Small PDF notices with independently positioned glyphs and paint operations."""

BOX = "30 130 185 35 re f"


def notice(paint="0 g " + BOX, *, text="ORCHID", mode=0, table=False, form=False, only=False, rotate=0, turn=False, layer=False, before="", clip=""):
    def line(x, y, label, rendering=0):
        return f"BT /F1 14 Tf {rendering} Tr {x} {y} Td ({label}) Tj ET"

    visible = [line(50, 210, "Public notice for the garden"), line(50, 80, "Please use the side gate.")]
    if table:
        visible = [line(50, 180, "Plant"), line(250, 180, "Amount"), line(250, 145, "765"),
                   line(50, 110, "Cactus"), line(250, 110, "432"),
                   "20 95 340 105 re 230 95 m 230 200 l 20 130 m 360 130 l 20 165 m 360 165 l S"]
    if form:
        inside = f"0 0 450 250 re W n {paint}".encode()
        paint = "/Panel Do"
    else:
        inside = b""
    label = line(50, 145, text, mode)
    if clip:
        label = f"q {clip} W n {label} Q"
    stream = "\n".join([*([] if only else visible), before, label, f"q {paint} Q"]).encode()
    if turn:
        # Counter-rotate the stream so the displayed page is upright.
        stream = b"0 1 -1 0 250 0 cm " + stream
    width, height = (250, 450) if turn else (450, 250)
    return _page(stream, width, height, "Helvetica", inside, rotate, layer)


def bars(count, style):
    """One grid of independent labels, each with a separate paint operation."""
    cols = 4 if count == 12 else 10
    if style == "table":
        count *= 2  # one white background per cell, then cover alternate values
    rows = (count + cols - 1) // cols
    streams, covers = [], []
    for i in range(count):
        x, y = 12 + i % cols * 90, 14 + i // cols * 24
        word = "MINT LEAF" if style in ("line", "paragraph") else "MINT"
        label = f"BT /F1 10 Tf {x} {y} Td ({word}) Tj ET"
        width = {"half": 12, "line": 65}.get(style, 34)
        fill = int(style in ("table", "paragraph") or i % 2 == 0)
        bar = f"q {fill} g {x - 3} {y - 4} {width} 15 re f Q"
        if style == "table":
            streams.extend([f"{x - 6} {y - 8} 90 24 re S", bar])
        if style == "paragraph":
            streams.append(f"q 1 g {x - 5} {y - 6} 80 19 re f Q")
        if style == "before":
            streams.append(bar)
            label = f"q {1 - fill} g {label} Q"
        streams.append(label)
        if style == "gap":
            covers.append(f"0 g {x + 40} {y - 4} 34 15 re f")
        elif style not in ("before", "paragraph") and (style != "table" or i % 2 == 0):
            covers.append(bar)
    if style == "later":
        covers.append("0 g 10 11 6 5 re f")
    return _page("\n".join(streams + covers).encode(), cols * 90 + 12, rows * 24 + 12, "Courier")


def _page(stream, width, height, font, inside=b"", rotate=0, layer=False):
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [7 0 R] /D << /BaseState /"
        + (b"ON" if layer else b"OFF") + b" >> >> >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        f"<< /Type /Page /Parent 2 0 R /Rotate {rotate} /MediaBox [0 0 {width} {height}] /Contents 4 0 R ".encode()
        + b"/Resources << /Properties << /Switch 7 0 R >> /Font << /F1 5 0 R >> /XObject << /Panel 6 0 R >> "
        b"/ExtGState << /Fade << /ca 0.5 >> /Mix << /BM /Multiply >> >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        f"<< /Type /Font /Subtype /Type1 /BaseFont /{font} >>".encode(),
        b"<< /Type /XObject /Subtype /Form /BBox [0 0 450 250] /Length %d >>\nstream\n"
        % len(inside) + inside + b"\nendstream",
        b"<< /Type /OCG /Name (Garden) >>",
    ]
    pdf = bytearray(b"%PDF-1.5\n")
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(b"%d 0 obj\n" % i + body + b"\nendobj\n")
    start = len(pdf)
    pdf.extend(b"xref\n0 8\n0000000000 65535 f \n")
    for offset in offsets:
        pdf.extend(b"%010d 00000 n \n" % offset)
    pdf.extend(b"trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % start)
    return bytes(pdf)


def booklet(*, offset=0, cover=True):
    """Alternating page numbers. A box hides the last left-hand folio."""
    import io

    import pypdfium2 as pdf

    buf = io.BytesIO()
    with pdf.PdfDocument.new() as doc:
        for i in range(6):
            x = 40 if i % 2 else 390
            n = 20 + i + (offset if i == 3 else 0)
            paint = f"0 g BT /F1 10 Tf {x} 10 Td ({n}) Tj ET"
            if i == 5:
                paint = (paint + " 1 g 25 5 60 19 re f") if cover else "1 g 25 110 250 60 re f"
            with pdf.PdfDocument(notice(paint, text=f"Line {i}")) as src:
                doc.import_pages(src, [0])
        doc.save(buf)
    return buf.getvalue()
