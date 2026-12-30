"""Invented Hebrew forms with explicit widget dictionaries and flat vector boxes."""

from tests.synth.pdf import PdfPage, TextLine, make_pdf


def _string(value: str) -> str:
    return "<feff" + value.encode("utf-16-be").hex() + ">"


def acro_form(*, xfa: bool = False, stale_check: bool = False, painted_value: bool = False) -> bytes:
    def add(objects, pages, new):
        page, continuation = pages

        def stream(width, height, paint):
            ink = paint.encode()
            return new(f"<< /Subtype /Form /BBox [0 0 {width} {height}] /Length {len(ink)} >>\nstream\n".encode()
                       + ink + b"\nendstream")

        mark_frame = "0.5 w 1 1 12 12 re S"
        off = stream(14, 14, mark_frame)
        on = stream(14, 14, mark_frame + " 2 2 m 12 12 l 2 12 m 12 2 l S")
        wide_frame = "0.5 w 1 1 138 18 re S"
        word = " ".join(f"{x} 6 4 8 re f" for x in (108, 114, 120, 126, 132))
        filled = stream(140, 20, wide_frame + " " + word)
        empty = stream(140, 20, wide_frame)

        def box(x, y, width=140, height=20):
            return f"/Rect [{x} {y} {x + width} {y + height}]"

        def appearance(export, selected):
            return f"/AP << /N << /Off {off} 0 R /{export} {on} 0 R >> >> /AS /{export if selected else 'Off'}"

        def widget(field: str, where: int, rect: str, ap: str = ""):
            return new(f"<< /Type /Annot /Subtype /Widget /P {where} 0 R /F 4 {rect} {field} {ap} >>".encode())

        text = widget(f"/FT /Tx /T (observer) /TU {_string('שם הצופה')} /V {_string('אלומה')} /DV (old)",
                      page, box(200, 590), f"/AP << /N {filled} 0 R >>")
        checked = widget(f"/FT /Btn /T (attach) /TU {_string('צרופה')} /V /Sent", page, box(324, 552, 14, 14),
                         appearance("Sent", not stale_check))
        unchecked = widget(f"/FT /Btn /T (loan) /TU {_string('השאלה')} /V /Off", page, box(324, 522, 14, 14),
                           appearance("Borrow", False))
        combo = widget(f"/FT /Ch /Ff 131072 /T (area) /TU {_string('אזור')} /V (south) /I [1] "
                       f"/Opt [[(north) {_string('צפון')}] [(south) {_string('דרום')}]]", page, box(200, 480),
                       f"/AP << /N {filled} 0 R >>")
        blank = widget("/FT /Tx /T (remarks) /DV (default)", page, box(200, 440), f"/AP << /N {empty} 0 R >>")
        radio = new(b"")
        east = widget(f"/Parent {radio} 0 R", page, box(324, 408, 14, 14), appearance("East", False))
        west = widget(f"/Parent {radio} 0 R", continuation, box(70, 510, 14, 14), appearance("West", True))
        objects[radio] = (f"<< /FT /Btn /Ff 32768 /T (track) /TU {_string('מסלול')} /V /West "
                          f"/Kids [{east} 0 R {west} 0 R] >>").encode()
        xfa_entry = " /XFA [ (template) " + str(new(b"<< /Length 11 >>\nstream\n<template/>\nendstream")) + " 0 R ]" if xfa else ""
        font = new(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        form = new((f"<< /DA (/Helv 10 Tf 0 g) /DR << /Font << /Helv {font} 0 R >> >> "
                    f"/Fields [{text} 0 R {checked} 0 R {unchecked} 0 R {combo} 0 R "
                    f"{blank} 0 R {radio} 0 R]{xfa_entry} >>").encode())
        objects[1] = objects[1][:-2] + f" /AcroForm {form} 0 R >>".encode()
        for where, widgets in ((page, [text, checked, unchecked, combo, blank, east]), (continuation, [west])):
            refs = " ".join(f"{item} 0 R" for item in widgets)
            objects[where] = objects[where][:-2] + f" /Annots [{refs}] >>".encode()

    top = PdfPage(width=500, height=700, crop=(20, 30, 480, 680), lines=[
        TextLine(label, 444, y) for label, y in (("טופס מצפה", 640), ("שם הצופה:", 597), ("צרופה", 556),
                                              ("השאלה", 526), ("אזור", 487), ("הערות", 447), ("מסלול מזרח", 411))
    ])
    if painted_value:
        top.lines.append(TextLine("שם קודם", 327, 597, single_object=True))
        top.vector_paths.append("200 590 140 20 re S")
    return make_pdf([
        top,
        PdfPage(width=500, height=700, rotate=90, lines=[TextLine("המשך", 100, 548)]),
    ], add_form=add)


def xfa_shell() -> bytes:
    def add(objects, pages, new):
        packet = new(b"<< /Length 11 >>\nstream\n<template/>\nendstream")
        form = new(f"<< /Fields [] /XFA {packet} 0 R >>".encode())
        objects[1] = objects[1][:-2] + f" /AcroForm {form} 0 R /NeedsRendering true >>".encode()

    return make_pdf([PdfPage(lines=[TextLine("העתק מודפס", 499, 760)])], add_form=add)


def flat_form() -> bytes:
    lines = [TextLine("רישום מדידות", 535, 752, 18)]
    rows = [
        ("שם האתר:", "גבעת אור", 683, True),
        ("מזהה:", "R-402", 645, False),
        ("כיוון", "מערב", 607, True),
        ("סבב", "07", 569, False),
    ]
    frames = []
    for label, value, y, rtl in rows:
        lines.append(TextLine(label, 470, y + 6, single_object=True))
        lines.append(TextLine(value, 352 if rtl else 286, y + 6, rtl=rtl, single_object=True))
        frames.append(f"250 {y} 118 22 re S")
    # An unrelated boxed caption, a blank field and an unmatched text run.
    lines += [TextLine("תצוגה", 140, 500), TextLine("הערה:", 509, 499), TextLine("נמדד בבוקר", 510, 454)]
    frames += ["64 492 95 24 re S", "250 492 118 22 re S"]
    stacked = PdfPage(lines=[TextLine("מיקום:", 365, 650), TextLine("רכס מערבי", 353, 625, single_object=True),
                             TextLine("קומה שנייה", 353, 607, single_object=True)],
                      vector_paths=["250 600 118 40 re S"])
    return make_pdf([PdfPage(lines=lines, vector_paths=frames), stacked])


def annotated(*, kind="Tx", painted="Reed", stored="Reed", hidden=False, flattened=False, appearance=True):
    """A normal appearance independently editable from the stored answer."""
    def add(objects, pages, new):
        page = pages[0]
        font = new(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        ink = f"BT /Helv 12 Tf 3 6 Td ({painted}) Tj ET".encode()
        stream = new((f"<< /Subtype /Form /BBox [0 0 160 24] /Resources << /Font << /Helv {font} 0 R >> >> "
                      f"/Length {len(ink)} >>\nstream\n").encode() + ink + b"\nendstream")
        widget = kind in ("Tx", "Ch", "Sig")
        subtype = "Widget" if widget else kind
        data = f"/FT /{kind} /T (Answer) /V ({stored})" if widget else "/Contents (private comment)"
        if kind == "Ch":
            data += " /Opt [(Red) (Reed)] /I [1]"
        if kind == "Sig":
            data = "/FT /Sig /T (Signed) /V << /Type /Sig >>"
        ap = f"/AP << /N {stream} 0 R >>" if appearance else ""
        annot = new((f"<< /Type /Annot /Subtype /{subtype} /P {page} 0 R /Rect [190 589 350 613] "
                     f"/F {2 if hidden else 4} {data} {ap} >>").encode())
        objects[page] = objects[page][:-2] + f" /Annots [{annot} 0 R] >>".encode()
        if widget:
            form = new((f"<< /DA (/Helv 12 Tf 0 g) /DR << /Font << /Helv {font} 0 R >> >> "
                        f"/Fields [{annot} 0 R] >>").encode())
            objects[1] = objects[1][:-2] + f" /AcroForm {form} 0 R >>".encode()

    lines = [TextLine(s, 30, y, rtl=False) for s, y in
             [("Visitor registration for the library", 680), ("Applicant", 595), ("Request completed", 530)]]
    if flattened:
        lines.append(TextLine(painted, 193, 595, rtl=False))
    return make_pdf([PdfPage(lines=lines)], add_form=add)


def layers_and_attachment():
    def add(objects, pages, new):
        on = new(b"<< /Type /OCG /Name (Public) >>")
        off = new(b"<< /Type /OCG /Name (Private) >>")
        stream = new(b"<< /Type /EmbeddedFile /Length 4 >>\nstream\nData\nendstream")
        file = new(f"<< /Type /Filespec /F (Example.txt) /EF << /F {stream} 0 R >> >>".encode())
        objects[1] = objects[1][:-2] + (
            f" /Names << /EmbeddedFiles << /Names [(Example.txt) {file} 0 R] >> >>"
            f" /OCProperties << /OCGs [{on} 0 R {off} 0 R] /D << /OFF [{off} 0 R] >> >> >>").encode()
        p = pages[0]
        objects[p] = objects[p].replace(b"/Font <<", b"/Font << /Simple << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> ").replace(b"/Resources <<", (
            f"/Resources << /Properties << /Shown {on} 0 R /Hidden {off} 0 R >>").encode())

    return make_pdf([PdfPage(lines=[TextLine("Library registration form for visitors", 30, 710, rtl=False)],
                             vector_paths=["/OC /Shown BDC BT /Simple 14 Tf 40 620 Td (Public) Tj ET EMC",
                                           "/OC /Hidden BDC BT /Simple 14 Tf 40 590 Td (Secret) Tj ET EMC"])], add_form=add)


def filled_page(*, scan=False):
    """Live widgets over a ruled table or an image with a stamped approval."""
    fields = []
    if scan:
        page = PdfPage(images=[(0, 0, 595, 842)], image_gray=0xFF)
        fields.extend([("Tx", "Reed", 120, 710), ("Btn", "Yes", 120, 650), ("Stamp", "Filed", 120, 590)])
    else:
        xs, ys = (60, 190, 365, 530), (700, 665, 630, 595)
        rules = [(x, ys[-1], x, ys[0]) for x in xs] + [(xs[0], y, xs[-1], y) for y in ys]
        lines = [TextLine("Visitor registration for the library", 60, 760, rtl=False)]
        for i, y in enumerate(ys[1:]):
            lines.extend([TextLine(f"Visitor {i+1}", 70, y+12, rtl=False), TextLine("Name", 195, y+12, rtl=False)])
            fields.extend([("Tx", ("Reed", "Pine", "Ash")[i], 250, y+5),
                           ("Tx", ("East", "South", "West")[i], 380, y+5)])
        page = PdfPage(lines=lines, rules=rules)

    def add(objects, pages, new):
        font = new(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        resources = f"<< /Font << /Helv {font} 0 R >> >>"

        def stream(w, ink):
            return new((f"<< /Subtype /Form /BBox [0 0 {w} 24] /Resources {resources} "
                        f"/Length {len(ink)} >>\nstream\n{ink}\nendstream").encode())

        widgets, annots = [], []
        for i, (kind, value, x, y) in enumerate(fields):
            w = 24 if kind == "Btn" else 100
            data = f"/Subtype /Widget /FT /{kind} /T (Field{i}) /V ({value})"
            if kind == "Btn":
                frame = "1 w 1 1 22 22 re S"
                off, on = stream(w, frame), stream(w, frame + " 3 3 m 21 21 l 3 21 m 21 3 l S")
                normal = f"<< /Yes {on} 0 R /Off {off} 0 R >>"
                data = f"/Subtype /Widget /FT /Btn /T (Field{i}) /V /Yes /AS /Yes"
            else:
                ink = stream(w, f"BT /Helv 12 Tf 3 7 Td ({value}) Tj ET")
                normal = f"{ink} 0 R"
                if kind == "Stamp":
                    data = "/Subtype /Stamp"
            ref = new((f"<< /Type /Annot {data} /P {pages[0]} 0 R /F 4 /Rect [{x} {y} {x+w} {y+24}] "
                       f"/AP << /N {normal} >> >>").encode())
            annots.append(f"{ref} 0 R")
            if kind != "Stamp":
                widgets.append(annots[-1])
        objects[pages[0]] = objects[pages[0]][:-2] + f" /Annots [{' '.join(annots)}] >>".encode()
        form = new(f"<< /DA (/Helv 12 Tf 0 g) /DR {resources} /Fields [{' '.join(widgets)}] >>".encode())
        objects[1] = objects[1][:-2] + f" /AcroForm {form} 0 R >>".encode()

    return make_pdf([page], add_form=add)
