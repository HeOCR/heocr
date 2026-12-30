"""A tiny worksheet with explicit row and column addresses."""

from io import BytesIO
from zipfile import ZipFile


def workbook(merges=("A1:C2", "D1:F1"), *, rtl=True, far=False):
    ns = "http://schemas.openxmlformats.org"
    sheet = ns + "/spreadsheetml/2006/main"
    rel = ns + "/officeDocument/2006/relationships"
    root = ns + "/package/2006/relationships"
    refs = "".join(f'<mergeCell ref="{ref}"/>' for ref in merges)
    last = "XFD3" if far else "G3"
    out = BytesIO()
    with ZipFile(out, "w") as z:
        z.writestr("[Content_Types].xml", f'<Types xmlns="{ns}/package/2006/content-types">'
                   '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/></Types>')
        z.writestr("_rels/.rels", f'<Relationships xmlns="{root}"><Relationship Id="r" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{sheet}" xmlns:r="{rel}"><sheets>'
                   '<sheet name="Rates" sheetId="1" r:id="s"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{root}">'
                   f'<Relationship Id="s" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{sheet}">'
                   f'<sheetViews><sheetView workbookViewId="0" rightToLeft="{int(rtl)}"/></sheetViews>'
                   '<sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>מחסן</t></is></c>'
                   '<c r="D1" t="inlineStr"><is><t>עלות</t></is></c></row>'
                   '<row r="3"><c r="A3" t="inlineStr"><is><t>ארגזים</t></is></c>'
                   f'<c r="C3"><v>14</v></c><c r="D3"><v>72</v></c><c r="{last}"><v>27</v></c></row>'
                   f'</sheetData><mergeCells count="{len(merges)}">{refs}</mergeCells></worksheet>')
    return out.getvalue()
