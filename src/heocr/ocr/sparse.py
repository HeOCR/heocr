"""Warn about a page made up entirely of doubtful OCR fragments."""

from __future__ import annotations

from heocr.contract import Block, Document, Unread
from heocr.pdf.reader import PIECES_SURE, _judged_by


def _only_scraps(blocks: list[Block]) -> bool:
    """A speck can score like a real folio. Never use this to discard text."""
    letters = symbols = 0
    for block in blocks:
        info = block.ocr or {}
        if block.kind != "text" or block.source != "ocr":
            return False
        if info.get("engine") != "tesseract" and not (info.get("engine") == "crnn" and info.get("layout_engine") == "tesseract"):
            return False
        score = _judged_by(block)
        if score is None or not 0 <= score < PIECES_SURE:
            return False
        # Count digits too, and bound even a reading made entirely of punctuation.
        for word in block.text.split():
            symbols += len(word)
            if symbols > 16:
                return False
            count = sum(c.isalnum() for c in word)
            letters += count
            if count > 2 or letters > 4:
                return False
    return symbols > 0


def warn(doc: Document) -> None:
    """Inspect the final page, after all rereads. A table or other source rules it out."""
    pages = {p.index: [] for p in doc.pages if p.page_class == "T5" and p.route == "ocr"}
    if not pages:
        return
    for block in doc.blocks:
        if block.page in pages:
            pages[block.page].append(block)
    for page in doc.pages:
        if page.index not in pages or "ocr_possible_noise" in page.flags or not _only_scraps(pages[page.index]):
            continue
        page.flags.append("ocr_possible_noise")
        if page.coverage.get("status") == "ocr":
            page.coverage["status"] = "partial"
        doc.unread.append(Unread(scope="page", reason="ocr_possible_noise", page=page.index,
                                 detail="OCR found only uncertain fragments. Check the image before using them as text."))
