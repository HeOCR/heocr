"""Recognise a saved HTML document without interpreting scripts or loading other parts."""

from __future__ import annotations

from heocr import office_switches

import codecs
import re

# Longest first because the little-endian UTF-32 marker begins with the UTF-16 marker.
BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32-le"), (codecs.BOM_UTF32_BE, "utf-32-be"),
    (codecs.BOM_UTF16_LE, "utf-16-le"), (codecs.BOM_UTF16_BE, "utf-16-be"),
    (codecs.BOM_UTF8, "utf-8"),
)
_HTML = re.compile(rb"\A(?:\xef\xbb\xbf)?\s*(?:<\?xml[^>]{0,200}\?>\s*)?(?:<!--.*?-->\s*)*<(?:!doctype\s+html|html[\s>]|head[\s>]|body[\s>])", re.I | re.S)
_START = re.compile(rb"<(?:!doctype\s+html|html|head|body)(?=[\s>])", re.I)
_SCRIPT = re.compile(rb"<script(?=[\s>])", re.I)
_END = re.compile(rb"</script\s*>", re.I)
_SPACE = re.compile(rb"\s*")
_XML = re.compile(rb"<\?xml[^>]{0,200}\?>", re.I)


def html_start(body: bytes) -> bool:
    """Skip complete prefix elements once. A tag inside a comment or script is no evidence."""
    if not office_switches.SAVED_WEB:
        return bool(_HTML.match(body[:4096]))
    prefix = body[:65536]
    for bom, codec in BOMS:
        if prefix.startswith(bom):
            prefix = prefix[len(bom):].decode(codec, "replace").encode("utf-8")
            break
    pos = _SPACE.match(prefix).end()
    if xml := _XML.match(prefix, pos):
        pos = xml.end()
    while True:
        pos = _SPACE.match(prefix, pos).end()
        if prefix.startswith(b"<!--", pos):
            end = prefix.find(b"-->", pos + 4)
            if end < 0:
                return False
            pos = end + 3
        elif _SCRIPT.match(prefix, pos):
            start = prefix.find(b">", pos)
            if start < 0 or not (close := _END.search(prefix, start + 1)):
                return False
            pos = close.end()
        else:
            return bool(_START.match(prefix, pos))


def archive_root(body: bytes) -> tuple[bytes, str | None] | None:
    """Read only the first, explicit HTML root of a browser MHTML snapshot.

    Do not route general multipart mail to the HTML reader, descend into
    other parts, or treat a later frame as the document.
    """
    if not office_switches.SAVED_WEB or b"multipart/related" not in body[:16384].lower():
        return None
    from email.parser import BytesHeaderParser

    def headers(start):
        end = re.search(rb"\r?\n\r?\n", body[start:start + 16384])
        if not end:
            return None, start
        return BytesHeaderParser().parsebytes(body[start:start + end.start()]), start + end.end()

    outer, pos = headers(0)
    if not outer or outer.get_content_type() != "multipart/related" or any(k in outer for k in ("To", "Cc", "Bcc")):
        return None
    sender = str(outer.get("From", "")).strip()
    if sender or not outer.get("Snapshot-Content-Location"):
        if not re.fullmatch(r"<?Saved by (?:Blink|WebKit|Microsoft Internet Explorer[^<>]*)>?", sender, re.I):
            return None
    boundary = outer.get_boundary()
    if not isinstance(boundary, str) or not boundary or len(boundary) > 70 or not boundary.isascii() or not boundary.isprintable():
        return None
    sep = re.compile(rb"(?m)^--" + re.escape(boundary.encode()) + rb"(--)?[ \t]*\r?$")
    first = sep.search(body, pos, pos + 16384)
    if not first or first[1]:
        return None
    part, start = headers(first.end() + 1)
    if not part or part.get_content_type() != "text/html" or part.get_content_disposition() == "attachment":
        return None
    if outer.get_param("start") and outer.get_param("start") != part.get("Content-ID"):
        return None
    if part.get("Content-Transfer-Encoding", "7bit").strip().lower() not in (
        "7bit", "8bit", "binary", "base64", "quoted-printable"
    ):
        return None
    last = sep.search(body, start)
    if not last:
        return None
    part.set_payload(body[start:last.start()])
    data = part.get_payload(decode=True)
    if not data or not html_start(data):
        return None
    return data, part.get_content_charset()
