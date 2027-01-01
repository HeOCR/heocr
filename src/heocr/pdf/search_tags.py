"""An optional structure tree for simple scans, linked to the actual invisible text objects.

PDFium writes marked content, but has no tree writer. Only extend the flat, freshly
created PDFium container below. Never find objects by searching inside a source PDF.
"""

from __future__ import annotations

import re
from collections import defaultdict
from contextlib import closing
from io import BytesIO
from xml.sax.saxutils import escape


def _string(text):
    return "<FEFF" + text.encode("utf-16-be").hex() + ">"


def _ref(number):
    return f"{number} 0 R"


def _refs(numbers):
    return "[" + " ".join(map(_ref, numbers)) + "]"


def _language(doc):
    options = doc.options.get("ocr") or doc._ocr_settings or {}
    codes = {"heb": "he", "eng": "en", "ara": "ar", "fra": "fr", "deu": "de", "rus": "ru"}
    return [codes[x] for x in (options.get("lang") or "heb").split("+") if x in codes]


def _paragraphs(doc, blocks, content, lines):
    """Use the ordinary view's paragraph boundaries when all the search runs align."""
    from heocr.paragraphs import view_blocks

    result = []
    pos = 0
    for block, joined in view_blocks(doc, blocks):
        if not joined:
            if pos >= len(blocks) or blocks[pos] is not block:
                return zip(blocks, content)
            result.append((block, content[pos]))
            pos += 1
            continue
        words = block.text.split()
        ids = []
        used = 0
        while used < len(words) and pos < len(blocks) and blocks[pos].kind == "text":
            for index in content[pos]:
                part = lines[index][4].split()
                if part != words[used:used + len(part)]:
                    # Dehyphenation, or a break inside a single source block.
                    return zip(blocks, content)
                ids.append(index)
                used += len(part)
            pos += 1
        if used != len(words):
            return zip(blocks, content)
        result.append((block, ids))
    return result if pos == len(blocks) else zip(blocks, content)


class _Tree:
    def __init__(self, start, languages):
        self.start = start
        self.objects = []
        self.languages = languages
        self.root = self.add()
        self.document = self.add()
        self.children = []
        self.parents = []

    def add(self):
        self.objects.append("")
        return self.start + len(self.objects) - 1

    def set(self, number, body):
        self.objects[number - self.start] = f"<<{body}>>"

    def element(self, role, parent, children, extra=""):
        number = self.add()
        children.append(number)
        self.elements[number] = f"/Type/StructElem/S/{role}/P {_ref(parent)}/Pg {_ref(self.page)}{extra}"
        self.kids[number] = []
        return number

    def runs(self, parent, ids, lines):
        for position, i in enumerate(ids):
            _, _, _, rtl, logical, *_ = lines[i]
            # A reader can concatenate replacement strings without using the
            # visual gaps between positioned words or wrapped lines.
            if position + 1 < len(ids) and logical and not logical[-1].isspace():
                logical += " "
            lang = ""
            if "en" in self.languages and re.search("[a-zA-Z]", logical) and not re.search("[\u0590-\u08ff]", logical):
                lang = "/Lang(en)"
            elif "he" in self.languages and re.search("[א-ת]", logical):
                lang = "/Lang(he)"
            elif "he" in self.languages and re.search("[a-zA-Z]", logical):
                lang = "/Lang(und)"  # Latin script alone does not identify English.
            mode = "RlTb" if rtl else "LrTb"
            attrs = f"/A<</O/Layout/WritingMode/{mode}>>"
            span = self.add()
            self.kids[parent].append(span)
            self.set(span, f"/Type/StructElem/S/Span/P {_ref(parent)}/Pg {_ref(self.page)}/K {i}"
                           f"{lang}{attrs}/ActualText{_string(logical)}")
            self.owners[i] = span

    def table(self, block, ids, lines):
        mode = "RlTb" if block.direction != "ltr" else "LrTb"
        table = self.element("Table", self.document, self.children, f"/A<</O/Layout/WritingMode/{mode}>>")
        positions = defaultdict(list)
        for i in ids:
            row, col, *_ = map(int, lines[i][6].split(","))
            positions[row, col].append(i)
        for r, row in enumerate(block.cells):
            tr = self.element("TR", table, self.kids[table])
            header = r < (block.header_rows or 0)
            for c, cell in enumerate(row):
                attrs = "/Scope/Column" if header else ""
                if cell.colspan > 1:
                    attrs += f"/ColSpan {int(cell.colspan)}"
                if cell.rowspan > 1:
                    attrs += f"/RowSpan {int(cell.rowspan)}"
                td = self.element("TH" if header else "TD", tr, self.kids[tr],
                                  f"/A<</O/Table{attrs}>>" if attrs else "")
                self.runs(td, positions[r, c], lines)

    def add_page(self, doc, page, blocks, lines, pictures):
        self.page = page
        self.elements = {}
        self.kids = {}
        self.owners = [None] * (len(lines) + pictures)
        content = [[] for _ in blocks]
        for i, line in enumerate(lines):
            content[line[2]].append(i)
        listing = None
        for block, ids in _paragraphs(doc, blocks, content, lines):
            if block.kind != "list_item":
                listing = None
            if block.kind == "figure":
                if pictures:
                    figure = self.element("Figure", self.document, self.children)
                    self.owners[len(lines):] = [figure] * pictures
                    marks = " ".join(str(len(lines) + i) for i in range(pictures))
                    self.set(figure, self.elements.pop(figure) + f"/K [{marks}]")
                    pictures = 0
            elif block.cells:
                self.table(block, ids, lines)
            elif ids:
                if block.kind == "list_item":
                    if listing is None:
                        listing = self.element("L", self.document, self.children)
                    item = self.element("LI", listing, self.kids[listing])
                    parent = self.element("LBody", item, self.kids[item])
                else:
                    role, extra = "P", ""
                    if block.kind == "heading" and block.level in range(1, 7):
                        role = f"H{int(block.level)}"
                    elif block.role in ("footnote", "endnote"):
                        role, extra = "Note", f"/ID(note-{self.start + len(self.objects)})"
                    parent = self.element(role, self.document, self.children, extra)
                self.runs(parent, ids, lines)
        for number, entry in self.elements.items():
            self.set(number, entry + "/K " + _refs(self.kids[number]))
        if None in self.owners:
            raise ValueError("Missing structure parent for searchable PDF content")
        self.parents.append(f"{len(self.parents)} {_refs(self.owners)}")

    def finish(self):
        self.set(self.document, f"/Type/StructElem/S/Document/P {_ref(self.root)}/K {_refs(self.children)}")
        parent_tree = self.add()
        self.set(parent_tree, "/Nums[" + " ".join(self.parents) + "]")
        self.set(self.root, f"/Type/StructTreeRoot/K {_ref(self.document)}/ParentTree {_ref(parent_tree)}"
                            f"/ParentTreeNextKey {len(self.parents)}")


def prepare(pdf):
    import pypdfium2.raw as raw

    if (raw.FPDFCatalog_IsTagged(pdf) or pdf.count_attachments() or raw.FPDF_GetFormType(pdf)
            or raw.FPDFBookmark_GetFirstChild(pdf, None)):
        raise ValueError("Tagged output needs a simple scan without existing tags, attachments, forms or bookmarks")
    for i in range(len(pdf)):
        with closing(pdf[i]) as page:
            if raw.FPDFPage_GetAnnotCount(page):
                raise ValueError("Tagged output cannot preserve annotations. Use ordinary searchable PDF output instead")
    return pdf.get_metadata_value("Title")


def mark_scan(pdf, page, blocks, lines):
    """The scan is the visual counterpart of the OCR. Keep known artwork open for description."""
    import pypdfium2.raw as raw

    figure = any(b.kind == "figure" for b in blocks)
    count = 0
    for obj in page.get_objects():
        if obj.type != raw.FPDF_PAGEOBJ_IMAGE or raw.FPDFPageObj_CountMarks(obj):
            raise ValueError("Tagged output needs unmarked scan images. Use ordinary searchable PDF output instead")
        mark = raw.FPDFPageObj_AddMark(obj, b"Figure" if figure else b"Artifact")
        if not mark or (figure and not raw.FPDFPageObjMark_SetIntParam(pdf, obj, mark, b"MCID", len(lines) + count)):
            raise ValueError("Cannot mark the scan image")
        count += 1
    if not count:
        raise ValueError("Tagged output needs a scan image on every page")
    return count if figure else 0


def check_picture(source, result):
    """Refuse a changed crop, rotation or raster after regenerating image streams."""
    import pypdfium2 as pdfium

    with closing(pdfium.PdfDocument(source)) as original, closing(pdfium.PdfDocument(result)) as copy:
        for i in range(len(original)):
            with closing(original[i]) as before, closing(copy[i]) as after:
                if before.get_bbox() != after.get_bbox() or before.get_rotation() != after.get_rotation():
                    raise ValueError("Tagged output would change the page frame")
                scale = min(2, 1800 / max(before.get_size()))
                with closing(before.render(scale=scale)) as a, closing(after.render(scale=scale)) as b:
                    if a.to_pil().tobytes() != b.to_pil().tobytes():
                        raise ValueError("Tagged output would change the scan. Use ordinary searchable PDF output")


def save(doc, pdf, blocks, layout, pictures, title):
    import pypdfium2 as pdfium

    # A new document gives us a flat page tree, no source catalog or previous revisions.
    with closing(pdfium.PdfDocument.new()) as copy:
        copy.import_pages(pdf)
        buf = BytesIO()
        copy.save(buf, version=17)
    data = buf.getvalue()
    end = re.search(rb"startxref\s+(\d+)\s+%%EOF\s*\Z", data[-128:])
    if not end:
        raise ValueError("Cannot locate the PDFium index")
    xref = int(end[1])
    index = BytesIO(data[xref:])
    if index.readline().strip() != b"xref" or not (head := re.fullmatch(rb"0 (\d+)", index.readline().strip())):
        raise ValueError("Unexpected PDFium index")
    count = int(head[1])
    if count > len(data) // 18 or index.readline().split() != [b"0000000000", b"65535", b"f"]:
        raise ValueError("Invalid PDFium index")
    offsets = []
    for number in range(1, count):
        row = index.readline().split()
        if len(row) != 3 or row[1:] != [b"00000", b"n"] or not data.startswith(f"{number} 0 obj".encode(), int(row[0])):
            raise ValueError("Unexpected PDFium object")
        offsets.append(int(row[0]))
    offsets.append(xref)
    if len(offsets) < 4 or not all(a < b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("Invalid PDFium object order")
    # Only read the generated container's own catalog and direct Kids list.
    if not re.fullmatch(rb"1 0 obj\s*<</Pages 2 0 R\s*/Type/Catalog>>\s*endobj\s*", data[offsets[0]:offsets[1]]):
        raise ValueError("Unexpected PDFium catalog")
    pages = re.fullmatch(rb"2 0 obj\s*<</Count \d+/Kids\[((?:\s*\d+ 0 R)+)\s*\]/Type/Pages>>\s*endobj\s*",
                         data[offsets[1]:offsets[2]])
    if not pages:
        raise ValueError("Unexpected PDFium page tree")
    if b"/Creator(PDFium)" not in data[offsets[2]:offsets[3]] or not re.search(
            rb"/Info 3 0 R\b", index.read()):
        raise ValueError("Unexpected PDFium information dictionary")
    ids = [int(x) for x in re.findall(rb"(\d+) 0 R", pages[1])]
    if len(ids) != len(doc.pages) or len(set(ids)) != len(ids):
        raise ValueError("Unexpected PDFium page count")
    tree = _Tree(count, _language(doc))
    catalog = f"/StructTreeRoot {_ref(tree.root)}/MarkInfo<</Marked true>>/ViewerPreferences<</DisplayDocTitle true>>"
    if tree.languages:
        catalog += f"/Lang({tree.languages[0]})"
    additions = {1: catalog}
    if title:
        # Carry the source title into both Info and XMP. Never declare a conformance level.
        title = re.sub(r"[\x00-\x1f\ufffe\uffff]", " ", title)
        additions[3] = "/Title" + _string(title)
        xml = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
               '<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title><rdf:Alt>'
               f'<rdf:li xml:lang="x-default">{escape(title)}</rdf:li>'
               '</rdf:Alt></dc:title></rdf:Description></rdf:RDF></x:xmpmeta>').encode()
        additions[1] += "/Metadata " + _ref(tree.add())
        tree.objects[-1] = f"<</Type/Metadata/Subtype/XML/Length {len(xml)}>>\nstream\n".encode() + xml + b"\nendstream"
    for i, page in enumerate(ids):
        if not 3 < page < count or b"/StructParents" in data[offsets[page-1]:offsets[page]]:
            raise ValueError("Unexpected structure on imported scan")
        additions[page] = f"/StructParents {i} "
        tree.add_page(doc, page, blocks[i], layout[i], pictures[i])
    tree.finish()
    output = bytearray(data[:offsets[0]])
    entries = [b"0000000000 65535 f\r\n"]
    for number, (start, stop) in enumerate(zip(offsets, offsets[1:]), 1):
        entries.append(f"{len(output):010} 00000 n\r\n".encode())
        obj = data[start:stop]
        if number in additions:
            prefix, delim, body = obj.partition(b"<<")
            if not delim or prefix.strip() != f"{number} 0 obj".encode():
                raise ValueError("Expected a generated PDF dictionary")
            obj = prefix + delim + additions[number].encode() + body
        output.extend(obj)
    for number, body in enumerate(tree.objects, count):
        entries.append(f"{len(output):010} 00000 n\r\n".encode())
        output.extend(f"{number} 0 obj\n".encode())
        output.extend(body if isinstance(body, bytes) else body.encode())
        output.extend(b"\nendobj\n")
    pos = len(output)
    output.extend(f"xref\n0 {len(entries)}\n".encode() + b"".join(entries))
    output.extend(f"trailer\n<</Root 1 0 R/Info 3 0 R/Size {len(entries)}>>\nstartxref\n{pos}\n%%EOF\n".encode())
    return bytes(output)
