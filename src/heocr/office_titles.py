"""Promote only an isolated, unambiguous visual title. Never move a block."""

from collections import Counter
import re

from heocr.contract import Block

# As in the native PDF reader, require a short line of words, away from
# numbering, form fields, links and captions. A question is often bold too.
_FIELD = re.compile(
    r"^(?:טופס|שם|תאריך|כתובת|טלפון|שעה|חתימה|פרטי|טבלה|איור|תרשים|נספח|סעיף|שאלה|תשובה|תודה|"
    r"האם|מי|מה|מתי|מדוע|כיצד|איך|איפה|כמה|איזה|אילו|איזו|נא|סמן|סמנו|ציין|ציינו|כתוב|כתבו|מלא|מלאו)\b"
)


def _title(text: str) -> bool:
    return (8 <= len(text) <= 110 and len(text.split()) >= 2
            and len(re.findall("[א-ת]", text)) >= 8 and text[0].isalpha()
            and not text.endswith((".", ":", ";", ",", "!"))
            and not _FIELD.search(text) and not re.search(r"[\d?@_\n\t]|https?:|www\.|^\w[.)]", text))


def mark(blocks: list[Block], candidates: list[Block]) -> None:
    """Reject repetitions across the file and competition within a page or slide."""
    if not candidates:
        return
    counts = Counter(" ".join(b.text.split()) for b in blocks)
    pages = Counter((b.page, b.slide) for b in blocks if b.kind == "heading")
    pages.update((b.page, b.slide) for b in candidates)
    for b in candidates:
        if (pages[b.page, b.slide] == 1 and counts[" ".join(b.text.split())] == 1
                and b.kind == "text" and b.role == "body" and not b.label and not b.note_refs
                and not b.fields and _title(b.text.strip())):
            b.kind = "heading"
            b.level = 1
            b.flags.append("office_visual_title")
