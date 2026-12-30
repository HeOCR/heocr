"""Read stored fields and visible PDF appearances without running form actions."""

import ctypes
from dataclasses import replace

from heocr.contract import Document, Page, PdfFormField, Unread
from heocr.pdf.frame import frame_of


def _wide(read, *args) -> str:
    size = read(*args, None, 0)
    if size <= 2:
        return ""
    buffer = (ctypes.c_ushort * (size // 2))()
    written = read(*args, buffer, size)
    return bytes(buffer)[:written - 2].decode("utf-16-le", errors="replace") if 2 < written <= size else ""


class AcroForm:
    def __init__(self, pdf, doc: Document) -> None:
        import pypdfium2.raw as raw

        self.handle = None
        self.comments = 0
        self.attachments = set()
        for i in range(raw.FPDFDoc_GetAttachmentCount(pdf)):
            attachment = raw.FPDFDoc_GetAttachment(pdf, i)
            if attachment:
                self._attachment(raw, attachment)
        self.radios: dict[str, tuple[bool, PdfFormField]] = {}
        form_type = pdf.get_formtype()
        if form_type == raw.FORMTYPE_NONE:
            return
        if form_type in (raw.FORMTYPE_XFA_FULL, raw.FORMTYPE_XFA_FOREGROUND):
            doc.flags.append("pdf_xfa_static_fallback")
            doc.unread.append(Unread(scope="document", reason="pdf_xfa_not_read",
                                     detail="XFA data requires an XFA viewer. Static pages and AcroForm widgets were used where available."))
        # Unlike PdfDocument.init_forms(), this does not load XFA in XFA-enabled builds.
        # No JavaScript callback, document action, or page action is installed or invoked.
        self.config = raw.FPDF_FORMFILLINFO(version=2, xfa_disabled=True)
        self.handle = raw.FPDFDOC_InitFormFillEnvironment(pdf, self.config)
        if not self.handle:
            doc.flags.append("pdf_acroform_unread")

    def close(self) -> None:
        if self.handle:
            import pypdfium2.raw as raw

            raw.FPDFDOC_ExitFormFillEnvironment(self.handle)
            self.handle = None

    def _attachment(self, raw, attachment):
        name = _wide(raw.FPDFAttachment_GetName, attachment)
        # Only the embedded display name. Never resolve a path or request its bytes.
        self.attachments.add(name.replace("\\", "/").split("/")[-1])

    def collect(self, doc: Document, page, record: Page, first_field: int) -> None:
        import pypdfium2.raw as raw

        from heocr.pdf.appearance import inside, painted_letters, place

        count = raw.FPDFPage_GetAnnotCount(page)
        if count <= 0:
            return
        frame = frame_of(page)
        if frame.sideways and "text_sideways_on_screen" not in record.flags:
            frame = replace(frame, rotation=frame.page_rotate)
        if self.handle:
            raw.FORM_OnAfterLoadPage(page, self.handle)
        fields = []
        visible = {}
        try:
            for i in range(count):
                annotation = raw.FPDFPage_GetAnnot(page, i)
                if not annotation:
                    continue
                try:
                    kind = raw.FPDFAnnot_GetSubtype(annotation)
                    if kind == raw.FPDF_ANNOT_FILEATTACHMENT:
                        attachment = raw.FPDFAnnot_GetFileAttachment(annotation)
                        if attachment:
                            self._attachment(raw, attachment)
                        continue
                    if kind in (raw.FPDF_ANNOT_LINK, raw.FPDF_ANNOT_POPUP):
                        continue
                    field = self._widget(raw, annotation, record.index, frame) if self.handle else None
                    if field:
                        fields.append(field)
                    hidden = raw.FPDFAnnot_GetFlags(annotation) & (
                        raw.FPDF_ANNOT_FLAG_HIDDEN | raw.FPDF_ANNOT_FLAG_INVISIBLE | raw.FPDF_ANNOT_FLAG_NOVIEW)
                    if raw.FPDFAnnot_HasKey(annotation, b"OC"):
                        # A standalone annotation can have its own visibility
                        # membership outside the page's marked content.
                        doc.unread.append(Unread(scope="page", page=record.index, reason="pdf_appearance_unread",
                                                 detail="Annotation visibility depends on an optional layer."))
                        continue
                    if hidden or (not field and kind not in (raw.FPDF_ANNOT_FREETEXT, raw.FPDF_ANNOT_STAMP)):
                        if kind == raw.FPDF_ANNOT_TEXT or (kind != raw.FPDF_ANNOT_WIDGET and
                                                           _wide(raw.FPDFAnnot_GetStringValue, annotation, b"Contents")):
                            self.comments += 1
                        continue
                    box = field[0]["bbox"] if field else _box(raw, annotation, frame)
                    if not box:
                        continue
                    if field and field[0]["kind"] in ("radio", "checkbox"):
                        state = _wide(raw.FPDFAnnot_GetStringValue, annotation, b"AS")
                        if state and raw.FPDFAnnot_HasKey(annotation, b"AP"):
                            checked = state != "Off"
                            item, selected = field
                            if checked != selected:
                                item["drawn_value"] = checked
                                _warn(doc, record, box)
                            if checked or item["kind"] == "checkbox":
                                place(doc, record, box, "☒" if checked else "☐", "pdf_widget")
                        continue
                    if field and raw.FPDFAnnot_GetFormFieldFlags(self.handle, annotation) & (1 << 13):
                        continue  # password
                    visible[i] = (box, field[0] if field else None)
                finally:
                    raw.FPDFPage_CloseAnnot(annotation)
        finally:
            if self.handle:
                raw.FORM_OnBeforeClosePage(page, self.handle)
        if visible:
            atoms = painted_letters(page, record.index, visible, frame)
            for box, item in visible.values():
                value = inside(atoms, box)
                if item:
                    stored = item.get("display_value", item["value"])
                    if item["kind"] == "listbox" and stored in value.splitlines():
                        value = stored
                    if value and value != stored:
                        item["drawn_value"] = value
                        if item["kind"] != "signature":
                            _warn(doc, record, box)
                if value:
                    place(doc, record, box, value, "pdf_widget" if item else "pdf_annotation")
                elif not item or item["value"]:
                    doc.unread.append(Unread(scope="page", page=record.index, bbox=box,
                                             reason="pdf_appearance_unread", detail="No readable text in the normal appearance."))
        # An appearance painted into the content stream can coexist with its live widget.
        # The interactive value takes precedence when both describe the same field box.
        if fields and len(doc.form_fields) > first_field:
            doc.form_fields[first_field:] = [item for item in doc.form_fields[first_field:]
                                             if not any(_overlaps(item["bbox"], widget["bbox"]) for widget, _ in fields)]
        for item, selected in fields:
            if item["kind"] != "radio":
                doc.form_fields.append(item)
                continue
            key = item.get("name", item["label"])
            old = self.radios.get(key)
            if old is None or (selected and not old[0]):
                self.radios[key] = selected, item

    def _widget(self, raw, annotation, page, frame) -> tuple[PdfFormField, bool] | None:
        if raw.FPDFAnnot_GetSubtype(annotation) != raw.FPDF_ANNOT_WIDGET:
            return None
        handle = self.handle
        kind = {
            raw.FPDF_FORMFIELD_TEXTFIELD: "text",
            raw.FPDF_FORMFIELD_CHECKBOX: "checkbox",
            raw.FPDF_FORMFIELD_RADIOBUTTON: "radio",
            raw.FPDF_FORMFIELD_COMBOBOX: "dropdown",
            raw.FPDF_FORMFIELD_LISTBOX: "listbox",
            raw.FPDF_FORMFIELD_SIGNATURE: "signature",
        }.get(raw.FPDFAnnot_GetFormFieldType(handle, annotation))
        if kind is None:
            return None
        box = _box(raw, annotation, frame)
        if box is None:
            return None
        name = _wide(raw.FPDFAnnot_GetFormFieldName, handle, annotation)
        label = _wide(raw.FPDFAnnot_GetFormFieldAlternateName, handle, annotation).strip() or name.strip()
        if not label:
            return None
        stored = _wide(raw.FPDFAnnot_GetFormFieldValue, handle, annotation)
        selected = False
        value: str | bool = stored
        if kind in ("checkbox", "radio"):
            selected = bool(raw.FPDFAnnot_IsChecked(handle, annotation))
            direct = _wide(raw.FPDFAnnot_GetStringValue, annotation, b"V")
            export = _wide(raw.FPDFAnnot_GetFormFieldExportValue, handle, annotation)
            if direct == "Off" or (direct and export):
                selected = direct != "Off" and direct == export
            stored = direct or stored
            value = selected if kind == "checkbox" else "" if stored == "Off" else stored
        result: PdfFormField = {"kind": kind, "source": "acroform", "label": label, "value": value,
                                "page": page, "bbox": box}
        if name:
            result["name"] = name
        if kind in ("dropdown", "listbox"):
            for index in range(raw.FPDFAnnot_GetOptionCount(handle, annotation)):
                if raw.FPDFAnnot_IsOptionSelected(handle, annotation, index):
                    display = _wide(raw.FPDFAnnot_GetOptionLabel, handle, annotation, index)
                    if display and display != stored:
                        result["display_value"] = display
                    break
        return result, selected

    def finish(self, doc: Document) -> None:
        if self.comments:
            doc.unread.append(Unread(scope="document", reason="pdf_comments", detail=f"Comments outside page text: {self.comments}"))
        for name in sorted(self.attachments):
            doc.unread.append(Unread(scope="document", reason="pdf_attachment", detail=f"Attached file: {name}"))
        doc.form_fields.extend(item for _, item in self.radios.values())
        doc.form_fields.sort(key=lambda item: (item["page"], item["bbox"][1],
                                              -item["bbox"][2] if doc._rtl else item["bbox"][0]))


def _overlaps(box: list[float], widget: list[float]) -> bool:
    w = min(box[2], widget[2]) - max(box[0], widget[0])
    h = min(box[3], widget[3]) - max(box[1], widget[1])
    return w > 0 and h > 0 and w * h >= 0.8 * (box[2] - box[0]) * (box[3] - box[1])


def _box(raw, annotation, frame):
    rect = raw.FS_RECTF()
    if not raw.FPDFAnnot_GetRect(annotation, ctypes.byref(rect)):
        return None
    x0, y0, x1, y1 = frame.box(rect.left, rect.bottom, rect.right, rect.top)
    box = [max(0.0, x0), max(0.0, y0), min(frame.width, x1), min(frame.height, y1)]
    if not (round(box[0], 2) < round(box[2], 2) and round(box[1], 2) < round(box[3], 2)):
        return None
    return box


def _warn(doc, record, box):
    doc.unread.append(Unread(scope="page", page=record.index, bbox=box, reason="pdf_field_appearance_differs",
                             detail="The displayed answer differs from the stored field value. The text follows the page."))
