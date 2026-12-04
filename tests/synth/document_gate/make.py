"""Generate 60 newly authored CC0 open gate fixtures. Usage: python make.py DIR."""
import argparse
import io
import json
import zipfile
from datetime import datetime
from email.message import EmailMessage
from email.policy import SMTP
from pathlib import Path

from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches
from lxml import etree as ET
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Font
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches as SlideInches

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("fixtures", type=Path)
parser.add_argument("--font", default=Path.home() / "Library/Fonts/DavidLibre-Regular.ttf", type=Path,
                    help="path to DavidLibre-Regular.ttf for the generated Hebrew images")
args = parser.parse_args()
ROOT = args.fixtures
FONT = args.font
ROOT.mkdir(parents=True, exist_ok=False)
CASES = []
HE = "אריאל פתח את ארון המדידות"
PRE = "דוח הבקרה של ארמון הנחושת"
BODY = "הצוות רשם את תוצאות הבדיקה"


def expect(file, feature, *required, missing=(), order=(), pages=None, flags=(), unread=(), forbid_unread=(), page_breaks=None):
    CASES.append(dict(file=file.name, feature=feature, required=list(required), missing=list(missing),
                      order=list(order), pages=pages, flags=list(flags), unread=list(unread), forbid_unread=list(forbid_unread),
                      **({"page_breaks": page_breaks} if page_breaks is not None else {})))
    return file


def block_image(lines, size=(980, 590), fg="#000000", bg="#ffffff", rgba=False):
    im = Image.new("RGBA" if rgba else "RGB", size, bg)
    draw = ImageDraw.Draw(im)
    for i, line in enumerate(lines):
        rtl = any("\u05d0" <= c <= "\u05ea" for c in line)
        draw.text((size[0] - 85 if rtl else 85, 75 + 81 * i), line,
                  font=ImageFont.truetype(str(FONT), 47), fill=fg,
                  direction="rtl" if rtl else "ltr", anchor="rt" if rtl else "lt")
    return im


def picture(lines):
    f = io.BytesIO()
    block_image(lines).save(f, format="PNG", dpi=(200, 200))
    return f


def zip_patch(path, changes):
    tmp = path.with_suffix(".temporary")
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dest:
        for name in src.namelist():
            data = src.read(name)
            dest.writestr(name, changes[name](data) if name in changes else data)
        for name in set(changes) - set(src.namelist()):
            dest.writestr(name, changes[name](b""))
    tmp.replace(path)


def word(n):
    doc = Document()
    doc.add_heading(PRE)
    file = ROOT / f"word-{n:02}.docx"
    if n == 1:
        p = doc.add_paragraph("חלון ")
        p.add_run("גרעיני").bold = True
        p.add_run(" החרס נפתח")
        expect(file, "run boundaries", PRE, "חלון גרעיני החרס נפתח")
    if n == 2:
        p = doc.add_paragraph()
        p.add_run("תיק ראשון").add_break()
        p.add_run("תיק שני")
        expect(file, "explicit line break", "תיק ראשון", "תיק שני", order=["תיק ראשון", "תיק שני"])
    if n == 3:
        doc.add_paragraph("לפתוח ברז", "List Number")
        doc.add_paragraph("לסגור מגירה", "List Number")
        expect(file, "automatic numbering", "1.", "2.", "לפתוח ברז", "לסגור מגירה")
    if n == 4:
        table = doc.add_table(rows=3, cols=2)
        table.cell(0, 0).merge(table.cell(0, 1)).text = "פרטי השער"
        for col, row, val in [(0, 1, "עמדה צפונית"), (1, 1, "-274.35"), (0, 2, "עמדה דרומית"), (1, 2, "+638.27")]:
            table.cell(row, col).text = val
        expect(file, "merged header with signed values", "פרטי השער", "-274.35", "+638.27")
    if n == 5:
        doc.add_paragraph("דף הקליטה הראשון")
        doc.add_page_break()
        doc.add_paragraph("דף המדידות השני")
        expect(file, "page break", "דף הקליטה הראשון", "דף המדידות השני",
               order=["דף הקליטה הראשון", "דף המדידות השני"], page_breaks=1)
    if n == 6:
        doc.sections[0].header.paragraphs[0].text = "יחידת הובלה"
        doc.sections[0].footer.paragraphs[0].text = "מהדורת אביב"
        doc.add_paragraph(BODY)
        expect(file, "header and footer", BODY, "יחידת הובלה", "מהדורת אביב")
    if n == 7:
        doc.add_paragraph("מצורפת תווית מודפסת")
        doc.add_picture(picture([HE, BODY, "מספר רישום 58317"]), width=Inches(5))
        expect(file, "embedded picture", HE, "58317", "מצורפת תווית מודפסת")
    if n == 8:
        p = doc.add_paragraph("מזהה נראה")
        p.add_run("מזהה מוחבא").font.hidden = True
        expect(file, "hidden run", "מזהה נראה", missing=["מזהה מוחבא"])
    if n == 9:
        p = doc.add_paragraph("גרסה")
        p._p.append(parse_xml(
            f'<w:del {nsdecls("w")} w:id="70" w:author="Copper"><w:r><w:delText> מילה מבוטלת</w:delText></w:r></w:del>'))
        p._p.append(parse_xml(
            f'<w:ins {nsdecls("w")} w:id="71" w:author="Copper"><w:r><w:t xml:space="preserve"> מילה מאושרת</w:t></w:r></w:ins>'))
        expect(file, "tracked edits, final view", "מילה מאושרת", missing=["מילה מבוטלת"])
    if n == 10:
        p = doc.add_paragraph("חתימת המסירה")
        p._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:footnoteReference w:id="1"/></w:r>'))
        expect(file, "footnote reference", "חתימת המסירה", "הפתק המקורי נשמר")
    if n == 11:
        p = doc.add_paragraph("שם המסוף")
        p._p.append(parse_xml(
            f'<w:r {nsdecls("w")} xmlns:v="urn:schemas-microsoft-com:vml">'
            '<w:pict><v:shape style="width:80pt;height:20pt"><v:textbox><w:txbxContent>'
            '<w:p><w:r><w:t>ארגז כחול בשלוחה</w:t></w:r></w:p>'
            '</w:txbxContent></v:textbox></v:shape></w:pict></w:r>'))
        expect(file, "visible legacy text box", "שם המסוף", "ארגז כחול בשלוחה")
    if n == 12:
        p = doc.add_paragraph()
        if hasattr(doc, "add_comment"):
            run = p.add_run("בדיקה כפולה")
            doc.add_comment(run, text="להחזיר את המפתח לגן", author="Copper", initials="C")
        else:
            raise RuntimeError("python-docx 1.2 or newer required")
        expect(file, "comment on body run", "בדיקה כפולה", "להחזיר את המפתח לגן")
    doc.save(file)
    if n == 10:
        rel = "http://schemas.openxmlformats.org/package/2006/relationships"
        ct = "http://schemas.openxmlformats.org/package/2006/content-types"
        def append(data, ns, tag, **kw):
            el = ET.fromstring(data)
            ET.SubElement(el, f"{{{ns}}}{tag}", **kw)
            return ET.tostring(el)
        zip_patch(file, {
            "word/_rels/document.xml.rels": lambda data: append(data, rel, "Relationship", Id="rIdGateNote", Target="footnotes.xml", Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes"),
            "[Content_Types].xml": lambda data: append(data, ct, "Override", PartName="/word/footnotes.xml", ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"),
            "word/footnotes.xml": lambda _: f'<w:footnotes {nsdecls("w")}><w:footnote w:id="1"><w:p><w:r><w:t>הפתק המקורי נשמר</w:t></w:r></w:p></w:footnote></w:footnotes>'.encode(),
        })


def workbook(n):
    book = Workbook()
    sheet = book.active
    sheet.title = "ארון המדידות"
    sheet["A1"] = "מחסן הנחושת"
    file = ROOT / f"excel-{n:02}.xlsx"
    if n == 1:
        sheet.sheet_view.rightToLeft = True
        sheet.append(["קולטן ימני", "קולטן שמאלי"])
        expect(file, "RTL sheet order", "קולטן ימני", "קולטן שמאלי", order=["קולטן ימני", "קולטן שמאלי"])
    if n == 2:
        sheet["A2"] = "משפחת פריטים"
        sheet.merge_cells("A2:D3")
        sheet["B4"] = "כרטיס שומר"
        sheet["D4"] = "כרטיס חוקר"
        expect(file, "merge across empty columns and rows", "משפחת פריטים", "כרטיס שומר", "כרטיס חוקר")
    if n == 3:
        for row, value in [(2, 1279.48), (3, -9324.62), (4, 0)]:
            sheet[f"A{row}"] = value
            sheet[f"A{row}"].number_format = '+#,##0.00;-#,##0.00;"ZERO"'
        expect(file, "positive, negative and zero number formats", "+1,279.48", "-9,324.62", "ZERO")
    if n == 4:
        sheet["A2"] = -2841.73
        sheet["A2"].number_format = '#,##0.00;(#,##0.00)'
        expect(file, "negative accounting parentheses", "(2,841.73)")
    if n == 5:
        sheet["A2"] = 0.06485
        sheet["A2"].number_format = "+0.00%;-0.00%;0.00%"
        expect(file, "signed percentage", "+6.49%")
    if n == 6:
        sheet["A2"] = datetime(2031, 9, 24, 11, 47, 53)
        sheet["A2"].number_format = "yyyy-mm-dd hh:mm:ss"
        sheet["A3"] = datetime(2031, 9, 24, 11, 47, 53, 527000)
        sheet["A3"].number_format = "yyyy-mm-dd hh:mm:ss.000"
        expect(file, "custom timestamps, with and without milliseconds", "2031-09-24 11:47:53", "2031-09-24 11:47:53.527")
    if n == 7:
        sheet["A2"] = "=20+22"
        sheet["B2"] = "=5+7"
        expect(file, "one cached formula, one with no cached value", "42", missing=["20+22", "5+7"])
    if n == 8:
        sheet["A2"] = "הערכה פנימית"
        sheet.row_dimensions[2].hidden = True
        sheet["D1"] = "תיעוד סגור"
        sheet.column_dimensions["D"].hidden = True
        other = book.create_sheet("ארכיון")
        other["A1"] = "עותק ארגז"
        other.sheet_state = "hidden"
        expect(file, "hidden cells and sheets kept and flagged", "הערכה פנימית", "תיעוד סגור", "עותק ארגז")
    if n == 9:
        sheet["A2"] = "00481"
        sheet["A2"].number_format = "@"
        sheet["B2"] = 643
        sheet["B2"].number_format = "000000"
        expect(file, "identifier leading zeroes from text and format", "00481", "000643")
    if n == 10:
        sheet["A2"] = "עטיפת המתכת"
        sheet["A2"].comment = Comment("להניח על המדף הסגול", "Copper")
        expect(file, "worksheet comment", "עטיפת המתכת", "להניח על המדף הסגול",
               forbid_unread=["xlsx_drawing_not_read"])
    if n == 11:
        sheet["A2"] = "אישור ידני"
        sheet["A2"].font = Font(color="FF004080")
        sheet["A2"].hyperlink = "https://example.invalid/gate"
        sheet["A3"] = "אחרי הקישור"
        expect(file, "visible hyperlink label without dereferencing", "אישור ידני", "אחרי הקישור",
               missing=["https://example.invalid/gate"])
    if n == 12:
        from openpyxl.drawing.image import Image as XLImage
        sheet.add_image(XLImage(picture([HE, BODY])), "C5")
        expect(file, "picture limitation reported", "מחסן הנחושת", unread=["xlsx_drawing_not_read"])
    book.save(file)
    if n == 7:
        zip_patch(file, {"xl/worksheets/sheet1.xml": lambda data: data.replace(b"<f>20+22</f><v></v>", b"<f>20+22</f><v>42</v>")})


def box(shapes, x, y, content, width=3.9):
    o = shapes.add_textbox(SlideInches(x), SlideInches(y), SlideInches(width), SlideInches(0.55))
    o.text = content
    return o


def slides(n):
    pres = Presentation()
    slide = pres.slides.add_slide(pres.slide_layouts[6])
    file = ROOT / f"slides-{n:02}.pptx"
    if n == 1:
        box(slide.shapes, 0.5, 2, "מסילה שמאלית")
        box(slide.shapes, 5.2, 2, "מסילה ימנית")
        box(slide.shapes, 4.5, 0.6, "כותרת הישיבה")
        expect(file, "RTL siblings and reading order", "כותרת הישיבה", "מסילה ימנית", "מסילה שמאלית",
               order=["כותרת הישיבה", "מסילה ימנית", "מסילה שמאלית"])
    if n == 2:
        for i, obj in enumerate([slide, pres.slides.add_slide(pres.slide_layouts[6]), pres.slides.add_slide(pres.slide_layouts[6])]):
            box(obj.shapes, 0.8, 1, ["מצב לפנות בוקר", "מצב בשעת האיסוף", "מצב בתום היום"][i])
        expect(file, "presentation slide order", "מצב לפנות בוקר", "מצב בשעת האיסוף", "מצב בתום היום",
               order=["מצב לפנות בוקר", "מצב בשעת האיסוף", "מצב בתום היום"], pages=4)
        pres.slides.add_slide(pres.slide_layouts[6])
    if n == 3:
        group = slide.shapes.add_group_shape()
        box(group.shapes, 1, 2, "שם מגירת השירות")
        nested = group.shapes.add_group_shape()
        box(nested.shapes, 5, 2, "שם מגירת הגיבוי")
        expect(file, "nested group text", "שם מגירת הגיבוי", "שם מגירת השירות",
               order=["שם מגירת הגיבוי", "שם מגירת השירות"])
    if n == 4:
        shape = box(slide.shapes, 0.8, 1, "")
        tf = shape.text_frame
        for i, line in enumerate(["לרכז את הקבלות", "להחזיר את הסרגל"]):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.text = line
            el = OxmlElement("a:buAutoNum")
            el.set("type", "arabicPeriod")
            if i == 0:
                el.set("startAt", "7")
            para._p.get_or_add_pPr().append(el)
        expect(file, "explicit numbered list with start", "7.", "8.", "לרכז את הקבלות", "להחזיר את הסרגל")
    if n == 5:
        table = slide.shapes.add_table(3, 2, SlideInches(0.7), SlideInches(1), SlideInches(8), SlideInches(3)).table
        table.cell(0, 0).merge(table.cell(0, 1))
        for r, c, txt in [(0, 0, "תצפיות"), (1, 0, "סככה צפונית"), (1, 1, "-392.77"), (2, 0, "סככה דרומית"), (2, 1, "+441.86")]:
            table.cell(r, c).text = txt
        expect(file, "table with merged title and signed values", "תצפיות", "-392.77", "+441.86")
    if n == 6:
        box(slide.shapes, 0.8, 1, "כותרת הפרק")
        slide.notes_slide.notes_text_frame.text = "ההערה למנחה נשמרת"
        expect(file, "speaker note", "כותרת הפרק", "ההערה למנחה נשמרת")
    if n == 7:
        slide.shapes.add_picture(picture([HE, BODY, "מספר רישום 75424"]), SlideInches(1), SlideInches(1), width=SlideInches(7))
        expect(file, "slide picture OCR", HE, "75424")
    if n == 8:
        shape = box(slide.shapes, 1, 1, "")
        paragraph = shape.text_frame.paragraphs[0]
        paragraph.add_run().text = "לפני מעבר"
        paragraph.add_line_break()
        paragraph.add_run().text = "אחרי מעבר"
        expect(file, "explicit line break", "לפני מעבר", "אחרי מעבר", order=["לפני מעבר", "אחרי מעבר"])
    if n == 9:
        shape = box(slide.shapes, 1, 1, "ציר מסומן")
        shape.rotation = 90
        box(slide.shapes, 4, 3, "כיתוב רגיל")
        expect(file, "rotated text box", "ציר מסומן", "כיתוב רגיל")
    if n == 10:
        shape = box(slide.shapes, 1, 1, "תווית מקור")
        shape.text_frame.paragraphs[0].runs[0].hyperlink.address = "https://example.invalid/slide"
        expect(file, "visible link label", "תווית מקור", missing=["https://example.invalid/slide"])
    if n == 11:
        from pptx.chart.data import ChartData
        from pptx.enum.chart import XL_CHART_TYPE
        data = ChartData()
        data.categories = ["מסלול אלון", "מסלול גפן"]
        data.add_series("סדרה", (31, 58))
        slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, SlideInches(1), SlideInches(1), SlideInches(6), SlideInches(3), data)
        expect(file, "chart limitation reported", unread=["chart_not_read"])
    if n == 12:
        slide._element.set("show", "0")
        box(slide.shapes, 0.8, 1, "דף טיוטה מוסתר")
        second = pres.slides.add_slide(pres.slide_layouts[6])
        box(second.shapes, 0.8, 1, "דף תפעול מוצג")
        expect(file, "original slide order including hidden slide", "דף טיוטה מוסתר", "דף תפעול מוצג", pages=2)
    pres.save(file)


def mail(n):
    file = ROOT / f"mail-{n:02}.eml"
    subject = "סיכום ביקור בארגזי הכורכר"
    msg = EmailMessage(policy=SMTP)
    msg["Subject"] = subject
    msg["From"] = "Copper Sender <sender@example.invalid>"
    msg["To"] = "Grove Desk <desk@example.invalid>"
    msg["Date"] = "Tue, 8 Oct 2030 11:23:00 +0200"
    message = "מפתח הברונזה יישאר במגירה השנייה"
    if n == 1:
        msg.set_content(message)
        expect(file, "UTF-8 message", message)
    if n == 2:
        msg.set_content(message, charset="cp1255")
        expect(file, "Windows-1255 MIME charset", message)
    if n == 3:
        msg.set_content("", charset="utf-8")
        msg.set_content(f"<p>{message}</p><p>הסדנה סגורה ביום שישי</p>", subtype="html")
        expect(file, "HTML-only body", message, "הסדנה סגורה ביום שישי")
    if n == 4:
        msg.set_content(message)
        msg.add_alternative(f"<p>{message}</p>", subtype="html")
        expect(file, "plain and HTML alternative", message)
    if n == 5:
        msg.set_content("הבקשה אושרה\n\n> בקשה קודמת מבוטלת")
        expect(file, "reply and quoted text", "הבקשה אושרה")
    if n == 6:
        msg.set_content("לפניך הודעה שהועברה")
        inner = EmailMessage(policy=SMTP)
        inner["Subject"] = "הבקשה מהארכיון"
        inner.set_content("הצוהר נבדק שוב")
        msg.add_attachment(inner)
        expect(file, "forwarded message attachment", "לפניך הודעה שהועברה")
    if n == 7:
        msg.set_content(message)
        msg.add_attachment(b"Grove inventory attachment", maintype="text", subtype="plain", filename="inventory.txt")
        expect(file, "plain body with separate document attachment", message)
    if n == 8:
        msg.set_content(f'<p>{message}</p><img src="cid:gate-figure">', subtype="html")
        msg.add_related(picture([HE, BODY]).getvalue(), maintype="image", subtype="png", cid="<gate-figure>")
        expect(file, "HTML body with an inline image", message)
    if n == 9:
        msg.set_content(f"<p>{message}</p><table><tr><td>בית זריעה</td><td>-28.40</td></tr></table>", subtype="html")
        expect(file, "HTML table inside MIME", message, "בית זריעה", "-28.40")
    if n == 10:
        msg.set_content(message + "\nשעת קבלה משוערת: 14:36", cte="quoted-printable")
        expect(file, "quoted-printable wrapping", message, "14:36")
    if n == 11:
        msg.set_content(message, cte="base64")
        expect(file, "base64 transfer encoding", message)
    if n == 12:
        file = file.with_suffix(".html")
        expect(file, "mail already exported as standalone HTML", subject, message)
        file.write_text(f'<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><h1>{subject}</h1><p>{message}</p></html>', encoding="utf-8")
        return
    file.write_bytes(msg.as_bytes())


def image(n):
    lines = [HE, BODY, "החלון הירוק נשאר פתוח", "הידית נבדקה", "מספר רישום 71482"]
    extension = ["png", "jpg", "jpg", "tiff", "png", "bmp", "webp", "gif", "png", "png", "png", "png"][n - 1]
    file = ROOT / f"image-{n:02}.{extension}"
    im = block_image(lines)
    common = dict(dpi=(220, 220))
    if n == 1:
        expect(file, "clean PNG", HE, "71482")
    if n in (2, 3):
        exif = Image.Exif()
        exif[274] = 6 if n == 2 else 3
        im = im.rotate(90 if n == 2 else 180, expand=True)
        im.save(file, quality=94, exif=exif, **common)
        expect(file, "JPEG EXIF quarter turn" if n == 2 else "JPEG EXIF half turn", HE, "71482")
        return
    if n == 4:
        other = block_image([BODY, HE, "תעודת משמרת 68327"])
        im.save(file, save_all=True, append_images=[other], compression="tiff_deflate", **common)
        expect(file, "two TIFF frames in order", "71482", "68327", order=["71482", "68327"], pages=2)
        return
    if n == 5:
        im = block_image(lines, bg=(0, 0, 0, 0), fg=(0, 0, 0, 255), rgba=True)
        expect(file, "RGBA linework over transparency", HE, "71482")
    if n == 6:
        expect(file, "BMP", HE, "71482")
    if n == 7:
        expect(file, "WebP", HE, "71482")
    if n == 8:
        other = block_image([BODY, "קוד 93251"])
        im.save(file, save_all=True, append_images=[other], loop=0, duration=700)
        expect(file, "animation first frame only, with flag", HE, "71482", missing=["93251"], flags=["image_frames_skipped"], pages=1)
        return
    if n == 9:
        im = block_image(["Copper Grove Readings", "Credit  +6,312.90", "Debit   -4,825.70", "Reverse  7,825.11-", "Increase  5,476.63+"])
        expect(file, "leading and trailing signs in an image", "+6,312.90", "-4,825.70", "7,825.11-", "5,476.63+")
    if n == 10:
        im = block_image(["מספר אוסף 58613"])
        expect(file, "one line on an otherwise empty scan", "58613")
    if n == 11:
        im = Image.new("RGB", (1150, 590), "white")
        d = ImageDraw.Draw(im)
        f = ImageFont.truetype(str(FONT), 42)
        for x, y, line in [(1070, 85, "מידע לפני הביקור"), (1070, 190, "שער הגינה פתוח"), (1070, 300, "המחסן הצפוני סגור"),
                           (540, 85, "מידע לאחר הביקור"), (540, 190, "מפקידים את המפתח"), (540, 300, "שומרים עותק ירוק")]:
            d.text((x, y), line, font=f, direction="rtl", fill="#000000", anchor="rt")
        expect(file, "two separately headed Hebrew columns", "מידע לפני הביקור", "המחסן הצפוני סגור", "מידע לאחר הביקור",
               order=["מידע לפני הביקור", "המחסן הצפוני סגור", "מידע לאחר הביקור"])
    if n == 12:
        im = block_image(lines, fg="#55534e", bg="#e9e5dc").rotate(2, fillcolor="#e9e5dc")
        expect(file, "slightly skewed gray print", HE, "71482")
    im.save(file, **common)


for generate in (word, workbook, slides, mail, image):
    for i in range(1, 13):
        generate(i)
(ROOT.parent / "expectations.json").write_text(json.dumps(CASES, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"{len(CASES)} newly authored fixtures")
