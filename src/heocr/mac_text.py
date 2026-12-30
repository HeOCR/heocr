"""Limited macOS text fallback for DOC and RTF when LibreOffice is absent."""

from __future__ import annotations

import re
import subprocess

from heocr.contract import Block, Document, Unread, time_left, time_limit_reached
from heocr.convert import CONVERT_TIMEOUT

# The system importer gets the bytes on stdin, with no document URL, writable
# output directory or network access. Never retry without the sandbox.
_PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(deny file-read-data (subpath "/Users") (subpath "/Volumes")
                     (subpath "/private/tmp") (subpath "/private/var/folders"))
"""
_WARNING = (
    "Only text was read with macOS textutil. Tables, notes and fields lost their structure. "
    "For a full reading, open the file in Word or LibreOffice and save a copy as DOCX."
)
# OfficeArt image records (MS-ODRAW, OfficeArtBlip): header instance/type
# and declared payload size. A drawing or a Data stream alone need not be a picture.
_BLIP = re.compile(rb"(?:[\x40\x50]\x3d\x1a|[\x60\x70]\x21\x1b|[\x20\x30]\x54\x1c|"
                   rb"[\xa0\xb0]\x46\x1d|[\x00\x10]\x6e\x1e|[\x80\x90]\x7a\x1f|"
                   rb"[\x40\x50]\x6e\x29|[\x20\x30]\x6e\x2a)\xf0(.{4})", re.S)


def _pictures(body: bytes, fmt: str) -> bool:
    if fmt == "rtf":
        return bool(re.search(rb"\\(?:pict|shppict|nonshppict)\b", body, re.I))
    return any(0 < int.from_bytes(m[1], "little") <= len(body) - m.end() for m in _BLIP.finditer(body))


def read_text(body: bytes, doc: Document) -> None:
    doc.options["convert"] = {"engine": "textutil", "to": "text"}
    doc.components["textutil"] = "macOS system utility"
    limit = time_left(doc)
    if limit is not None and limit <= 0:
        time_limit_reached(doc, "document not converted")
        doc.flags.append("not_read")
        return
    timeout = (doc._convert_settings or {}).get("timeout", CONVERT_TIMEOUT)
    if limit is not None:
        timeout = min(limit, timeout)
    argv = ["/usr/bin/sandbox-exec", "-p", _PROFILE, "/usr/bin/textutil", "-convert", "txt",
            "-format", doc.format, "-noload", "-encoding", "UTF-8", "-stdin", "-stdout"]
    try:
        result = subprocess.run(argv, input=body, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                cwd="/", timeout=timeout, check=True,
                                env={"PATH": "/usr/bin:/bin", "HOME": "/var/empty", "TMPDIR": "/var/empty", "LANG": "en_US.UTF-8"})
        text = result.stdout.decode("utf-8-sig")
    except subprocess.TimeoutExpired:
        doc.unread.append(Unread("document", "conversion_timeout", detail="macOS textutil timed out. Save a copy as DOCX and try again."))
        doc.flags.append("not_read")
        return
    except (OSError, subprocess.CalledProcessError, UnicodeError):
        doc.unread.append(Unread("document", "conversion_failed", detail="macOS could not read this file safely. Save a copy as DOCX and try again."))
        doc.flags.append("not_read")
        return

    pictures = "\ufffc" in text or _pictures(body, doc.format)
    text = text.replace("\ufffc", "").replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if text.strip():
        for line in text.split("\n"):
            if line.strip():
                doc.blocks.append(Block(kind="text", text=line, source="textutil", tool="textutil"))
        doc.flags.append("textutil_text_only")
        message = _WARNING
    else:
        doc.flags.append("not_read")
        message = "macOS textutil found no text. Open the file in Word or LibreOffice and save a copy as DOCX."
    if pictures:
        message += " Embedded pictures were not read."
    doc.unread.append(Unread("document", "image_not_read" if pictures else "office_text_only", detail=message))
