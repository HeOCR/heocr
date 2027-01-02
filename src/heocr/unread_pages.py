"""Which pages were not read at all, and the one line that says so to a person.

``Document.unread`` is for programs. The Word file is for people, who otherwise can't see that a page is
missing. A page counts here only if nothing on it was read: a page read in part, or a blank page, gets no
line. The wording is fixed, so the DOCX reader can tell HeOCR's own line from the document's text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from heocr.contract import Document

STYLE = "heocrUnread"  # the line's paragraph style in the Word file
STYLE_NAME = "heocr unread page"  # LibreOffice keeps a style's name, but not its id, when it saves the file
REASON = "unread_page_note"  # the line, read back from a Word file HeOCR wrote

_DECKS = ("pptx", "ppt", "odp")
# The reason in plain words: Hebrew, English. ``{pages}`` is the plural noun with its article.
_WHY = {
    "scan_ocr_off": ("זו סריקה, והקריאה נעשתה בלי OCR", "it is a scan, and OCR was turned off"),
    "scan_no_ocr": ("זו סריקה, ולא היה OCR זמין", "it is a scan, and OCR was not available"),
    "ocr_off": ("הטקסט דורש OCR, והקריאה נעשתה בלי OCR", "its text needs OCR, and OCR was turned off"),
    "no_ocr": ("הטקסט דורש OCR, ולא היה OCR זמין", "its text needs OCR, and OCR was not available"),
    "ocr_failed": ("ה-OCR נכשל", "OCR failed"),
    "no_text": ("לא נמצא טקסט שאפשר לקרוא", "no readable text was found"),
    "damaged": ("לא היה אפשר לפתוח את התוכן", "its content could not be opened"),
    "hidden": ("מוסתר במצגת", "hidden in the presentation"),
    "time_limit": ("נגמר הזמן שהוקצב לקריאה", "the time limit was reached"),
    "page_limit": ("הקריאה הוגבלה במספר {pages}", "the number of {pages} to read was limited"),
    "other": ("הקריאה נכשלה", "reading failed"),
}
_REASONS = {
    "ocr_failed": "ocr_failed",
    "ocr_found_no_text": "no_text",
    "ocr_short_for_ink": "no_text",
    "pdf_page_no_text": "no_text",
    "pdf_page_unreadable": "damaged",
    "image_unreadable": "damaged",
    "slide_missing": "damaged",
    "time_limit": "time_limit",
}
# Singular, plural, plural with its article, and the verb for one and for several.
_HEBREW = {False: ("עמוד", "עמודים", "העמודים", "לא נקרא", "לא נקראו"),
           True: ("שקופית", "שקופיות", "השקופיות", "לא נקראה", "לא נקראו")}
_ENGLISH = {False: ("Page", "Pages"), True: ("Slide", "Slides")}


@dataclass
class Run:
    """Pages ``first``..``last`` (from 0), next to one another and unread for the same reason."""

    first: int
    last: int
    why: str
    deck: bool = False
    written: str | None = None  # the line as an earlier Word file had it

    def line(self, hebrew: bool) -> str:
        return self.written or f"[{self.sentence(hebrew)}]"

    def sentence(self, hebrew: bool) -> str:
        many = self.last > self.first
        a, b = self.first + 1, self.last + 1
        why = _WHY[self.why][0 if hebrew else 1]
        if hebrew:
            one, several, the, was, were = _HEBREW[self.deck]
            if self.why == "hidden" and self.deck:
                why = "מוסתרות במצגת" if many else "מוסתרת במצגת"
            if many:
                why = why.replace("זו סריקה", "אלה סריקות")
            return (f"{several} {a} עד {b} {were}" if many else f"{one} {a} {was}") + ": " + why.format(pages=the)
        one, several = _ENGLISH[self.deck]
        if many:
            why = why.replace("it is a scan", "they are scans").replace("its ", "their ")
        return (f"{several} {a} to {b} were" if many else f"{one} {a} was") + " not read: " + why.format(pages=several.lower())


def is_deck(doc: "Document") -> bool:
    return doc.format in _DECKS or any(b.slide is not None for b in doc.blocks)


def unread_runs(doc: "Document") -> list[Run]:
    """The pages of which nothing was read, in order, those next to one another with one reason together."""
    deck = is_deck(doc)
    filled = {b.page if b.page is not None else (b.slide or 0) - 1
              for b in doc.blocks if b.kind != "figure" and (b.text.strip() or b.label or b.cells)}
    pages = {page.index: page for page in doc.pages}
    entries: dict[int, list] = {}
    for item in doc.unread:
        if item.scope == "page" and item.page is not None and item.reason != REASON:
            entries.setdefault(item.page, []).append(item)
    runs: list[Run] = []
    for index in range(max([doc.page_count or 0, *(i + 1 for i in pages), *(i + 1 for i in entries)])):
        if index in filled:
            continue
        why = _why(doc, index, pages.get(index), entries.get(index, []))
        if why is None:
            continue
        if runs and runs[-1].last == index - 1 and runs[-1].why == why:
            runs[-1].last = index
        else:
            runs.append(Run(index, index, why, deck))
    for item in doc.unread:
        if item.reason == REASON and item.detail:
            runs.append(Run(item.page or 0, item.page or 0, "other", deck, item.detail))
    return sorted(runs, key=lambda run: run.first)


def _why(doc: "Document", index: int, page, entries: list) -> str | None:
    """The reason a page without text is unread, or None when it is blank or was never asked for."""
    if page is None and not entries:
        # Not in the record: a limit stopped the reading before it.
        whole = {item.reason for item in doc.unread if item.scope == "document"}
        if "page_limit" in whole and ("time_limit" not in whole or index >= doc._max_pages):
            return "page_limit"
        return "time_limit" if "time_limit" in whole else None
    status = page.coverage.get("status") if page is not None else "unread"
    if status == "nothing_to_read" or (status != "unread" and not entries):
        return None
    flags = page.flags if page is not None else []
    if "hidden_slide" in flags:
        return "hidden"
    if "slide_missing" in flags:
        return "damaged"
    for item in entries:
        if item.reason == "ocr_route_unavailable":
            scan = page is not None and page.page_class in ("T4", "T5") and "text_may_be_vector_paths" not in flags
            return ("scan_" if scan else "") + ("ocr_off" if doc._ocr_settings is None else "no_ocr")
        if item.reason in _REASONS:
            return _REASONS[item.reason]
    return "other"


def _pattern() -> re.Pattern:
    lines = []
    for deck in (False, True):
        for hebrew in (True, False):
            for why in _WHY:
                for last in (7, 8):
                    line = re.escape(Run(7, last, why, deck).line(hebrew))
                    lines.append(re.sub(r"(?<!\d)[89](?!\d)", r"\\d+", line))
    return re.compile("|".join(dict.fromkeys(lines)))


_LINE = _pattern()


def is_line(text: str) -> bool:
    """Whether ``text`` is exactly a line this module writes."""
    return _LINE.fullmatch(text.strip()) is not None
