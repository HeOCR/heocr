"""Read stored PDF widget values without rendering or running form actions."""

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

    def collect(self, doc: Document, page, record: Page, first_field: int) -> None:
        if not self.handle:
            return
        import pypdfium2.raw as raw

        count = raw.FPDFPage_GetAnnotCount(page)
        if count <= 0:
            return
        frame = frame_of(page)
        if frame.sideways and "text_sideways_on_screen" not in record.flags:
            frame = replace(frame, rotation=frame.page_rotate)
        # The control-level APIs need a page view; the notification does not execute page actions.
        raw.FORM_OnAfterLoadPage(page, self.handle)
        try:
            fields = []
            for i in range(count):
                annotation = raw.FPDFPage_GetAnnot(page, i)
                if not annotation:
                    continue
                try:
                    item = self._widget(raw, annotation, record.index, frame)
                    if item is not None:
                        fields.append(item)
                finally:
                    raw.FPDFPage_CloseAnnot(annotation)
        finally:
            raw.FORM_OnBeforeClosePage(page, self.handle)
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
        }.get(raw.FPDFAnnot_GetFormFieldType(handle, annotation))
        if kind is None:
            return None
        rect = raw.FS_RECTF()
        if not raw.FPDFAnnot_GetRect(annotation, ctypes.byref(rect)):
            return None
        x0, y0, x1, y1 = frame.box(rect.left, rect.bottom, rect.right, rect.top)
        box = [max(0.0, x0), max(0.0, y0), min(frame.width, x1), min(frame.height, y1)]
        if not (round(box[0], 2) < round(box[2], 2) and round(box[1], 2) < round(box[3], 2)):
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
        if kind == "dropdown":
            for index in range(raw.FPDFAnnot_GetOptionCount(handle, annotation)):
                if raw.FPDFAnnot_IsOptionSelected(handle, annotation, index):
                    display = _wide(raw.FPDFAnnot_GetOptionLabel, handle, annotation, index)
                    if display and display != stored:
                        result["display_value"] = display
                    break
        return result, selected

    def finish(self, doc: Document) -> None:
        doc.form_fields.extend(item for _, item in self.radios.values())
        doc.form_fields.sort(key=lambda item: (item["page"], item["bbox"][1],
                                              -item["bbox"][2] if doc._rtl else item["bbox"][0]))


def _overlaps(box: list[float], widget: list[float]) -> bool:
    w = min(box[2], widget[2]) - max(box[0], widget[0])
    h = min(box[3], widget[3]) - max(box[1], widget[1])
    return w > 0 and h > 0 and w * h >= 0.8 * (box[2] - box[0]) * (box[3] - box[1])
