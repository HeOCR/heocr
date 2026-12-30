"""Invented, minimal native Office documents for the copy views."""

from io import BytesIO
from zipfile import ZipFile

from heocr.docx.numbering import W
from heocr.pptx import A, P, R


def package(kind, part, **parts):
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("[Content_Types].xml", f'<Types><Override PartName="/{part}" '
                         f'ContentType="application/vnd.openxmlformats-officedocument.{kind}.main+xml"/></Types>')
        for name, xml in parts.items():
            archive.writestr(name, xml)
    return data.getvalue()


TITLE = "סיפורי עצים בגינה"
BODY = "בפינת הגינה צומחים עצים רבים בצל ההר."


def paragraph(text=TITLE, size=34, center=True, bold=True, spacing=0, extra=""):
    align = "center" if center else "right"
    return (f'<w:p><w:pPr><w:jc w:val="{align}"/><w:spacing w:after="{spacing}"/>{extra}</w:pPr>'
            f'<w:r><w:rPr><w:bCs w:val="{int(bold)}"/><w:szCs w:val="{size}"/></w:rPr><w:t>{text}</w:t></w:r></w:p>')


def word(*paras, **parts):
    main = "word/document.xml"
    parts[main] = f'<w:document xmlns:w="{W[1:-1]}"><w:body>{"".join(paras)}</w:body></w:document>'
    return package("wordprocessingml.document", main, **parts)


def line(text, size=3600, props=""):
    return f'<a:p>{props}<a:r><a:rPr sz="{size}"/><a:t>{text}</a:t></a:r></a:p>'


def box(lines, top=20, ph=""):
    return (f'<p:sp><p:nvSpPr><p:cNvPr/><p:cNvSpPr txBox="1"/><p:nvPr>{ph}</p:nvPr></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="127000" y="{top*12700}"/><a:ext cx="7620000" cy="762000"/></a:xfrm></p:spPr>'
            f'<p:txBody><a:bodyPr/>{lines}</p:txBody></p:sp>')


def deck(*slides):
    parts = {}
    ids = links = ""
    ns = f'xmlns:p="{P[1:-1]}" xmlns:a="{A[1:-1]}" xmlns:r="{R[1:-1]}"'
    for i, shapes in enumerate(slides, 1):
        ids += f'<p:sldId r:id="r{i}"/>'
        links += f'<Relationship Id="r{i}" Type="{R[1:-1]}/slide" Target="slides/slide{i}.xml"/>'
        parts[f"ppt/slides/slide{i}.xml"] = f'<p:sld {ns}><p:cSld><p:spTree>{shapes}</p:spTree></p:cSld></p:sld>'
    parts["ppt/_rels/presentation.xml.rels"] = f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{links}</Relationships>'
    main = "ppt/presentation.xml"
    parts[main] = f'<p:presentation {ns}><p:sldIdLst>{ids}</p:sldIdLst><p:sldSz cx="9144000" cy="6858000"/></p:presentation>'
    return package("presentationml.presentation", main, **parts)


def numbering_parts():
    return {
        "word/_rels/document.xml.rels": (
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="n" Type="{R[1:-1]}/numbering" Target="numbering.xml"/></Relationships>'
        ),
        "word/numbering.xml": (
            f'<w:numbering xmlns:w="{W[1:-1]}"><w:abstractNum w:abstractNumId="1">'
            '<w:lvl w:ilvl="0"><w:numFmt w:val="bullet"/><w:lvlText w:val="•"/></w:lvl></w:abstractNum>'
            '<w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num></w:numbering>'
        ),
    }
