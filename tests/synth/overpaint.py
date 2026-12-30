"""An invented notice with selectable type below a drawn rectangle."""

def notice(*, cover="1 g 30 130 390 45 re f", again="Garden permit 473", shade="", dx=40, margins=False, amounts=False):
    def text(x, y, value):
        return f"BT /F1 14 Tf {x} {y} Td ({value}) Tj ET"

    def passage(offset):
        return " ".join(text(x + offset, y, label) for x, y, label in [
            (40, 163, "Read this before opening the gate."),
            (40, 146, "Side gate"), (40, 129, "Please leave it by the door."),
            (310, 163, "193" if amounts else "Note A"), (310, 146, "312" if amounts else "East path"), (310, 129, "176" if amounts else "Note B"),
        ])

    stream = "\n".join([
        text(50, 210, "Public notice for the garden"),
        passage(0) if margins else text(50, 145, "Garden permit 473"),
        f"q {cover} Q",
        passage(dx) if margins else f"q {shade} {text(50 + dx, 145, again)} Q" if again else "",
        text(50, 80, "Please use the side entrance."),
    ]).encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 450 250] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> /ExtGState << /Fade << /ca 0.5 >> /Mix << /BM /Multiply >> >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = bytearray(b"%PDF-1.5\n")
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(b"%d 0 obj\n" % i + body + b"\nendobj\n")
    start = len(pdf)
    pdf.extend(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets:
        pdf.extend(b"%010d 00000 n \n" % offset)
    pdf.extend(b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % start)
    return bytes(pdf)
