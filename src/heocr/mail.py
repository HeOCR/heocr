"""Read one saved email. No mailbox, network or external viewer."""

from __future__ import annotations

import codecs
import re
from dataclasses import dataclass, field
from email.errors import MessageError
from email.header import decode_header
from email.message import Message
from email.parser import BytesHeaderParser
from itertools import groupby
from typing import Callable
from urllib.parse import unquote

from heocr import _updates, htmlread, office_switches
from heocr.contract import Block, Document, Unread, time_left, time_limit_reached, time_up
from heocr.identify import identify
from heocr.ocr.bidi import logical_with_order

MAX_MESSAGE = 64 * 1024**2
MAX_PARTS = 256
MAX_PARSE_BYTES = 3 * MAX_MESSAGE
MAX_DEPTH = 16
MAX_ATTACHMENTS = 32
MAX_ATTACHMENT_BYTES = 32 * 1024**2
MAX_ATTACHMENT_DEPTH = 2
_FIELDS = ("From", "To", "Cc", "Date", "Subject")
_BAD = (ValueError, LookupError, MessageError, OverflowError, RecursionError)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HEBREW = re.compile("[א-ת]")


def _notice(doc, reason, detail=None):
    doc.unread.append(Unread(scope="block", reason=reason, detail=detail))


def _flag(doc, flag):
    if flag not in doc.flags:
        doc.flags.append(flag)


def _decode(data: bytes, label: str | None, doc: Document, *, html=False) -> str:
    label = (label or "").strip().lower().replace("_", "-")
    if not label and html:
        match = htmlread._META_CHARSET.search(data[:4096])
        if match:
            label = match[1].decode("ascii", "ignore").lower()
    visual = label in htmlread._VISUAL
    if visual or label in ("iso-8859-8-i", "iso-8859-8-e", "logical", "csiso88598i"):
        codec = "iso8859-8"
    else:
        codec = label or "utf-8"
    try:
        name = codecs.lookup(codec).name
        if not name.startswith(("utf-", "iso8859-", "cp12", "ascii", "koi8", "shift_jis", "gb", "big5", "euc_")):
            raise LookupError
        value = data.decode(name)
    except (LookupError, UnicodeError):
        _flag(doc, "encoding_assumed")
        try:
            value = data.decode("utf-8")
        except UnicodeError:
            value = data.decode("cp1255", "replace")
        visual = False
    if "\ufffd" in value:
        _flag(doc, "undecodable_bytes_replaced")
    if label == "iso-8859-8-e":
        # Explicit direction uses ECMA-48 start/end reversed string controls.
        value = re.sub(r"(?:\x9b|\x1b\[)([012]?)\]", lambda m: {"1": "\u202b", "2": "\u202a"}.get(m[1], "\u202c"), value)
        _flag(doc, "email_explicit_direction")
    value = _CONTROL.sub("", value.removeprefix("\ufeff"))
    if visual:
        _flag(doc, "email_visual_order")
        if not html:
            value = _logical(value)
    return value


def _logical(text):
    return "\n".join(logical_with_order(line)[0] if _HEBREW.search(line) else line for line in text.split("\n"))


def _header(value, doc):
    raw = re.sub(r"\r?\n[ \t]+", " ", str(value))
    try:
        chunks = decode_header(raw)
    except _BAD:
        _flag(doc, "email_header_damaged")
        chunks = [(raw, None)]
    parts = []
    for data, label in chunks:
        if isinstance(data, str):
            data = data.encode("utf-8", "surrogateescape")
        parts.append(_decode(data, label, doc))
    decoded = " ".join("".join(parts).split())
    if not decoded and raw.strip():
        _flag(doc, "email_header_damaged")
        return _decode(raw.encode("utf-8", "surrogateescape"), None, doc)
    return decoded


def _block(doc, value, flag):
    doc.blocks.append(Block("text", text=value, source="email", tool="heocr.mail", flags=[flag]))


def _plain(doc, value):
    for para in re.split(r"\n[ \t]*\n+", value.replace("\r\n", "\n").replace("\r", "\n")):
        for quoted, lines in groupby(para.split("\n"), lambda line: line.lstrip().startswith(">")):
            chunk = "\n".join(lines).strip("\n")
            if chunk.strip():
                _block(doc, chunk, "email_quote" if quoted else "email_body")


def _parts(raw, boundary):
    """Separate only this envelope. A forwarded message stays opaque until requested."""
    if not boundary or len(boundary) > 70:
        raise ValueError("invalid MIME boundary")
    marker = rb"(?m)^--" + re.escape(boundary.encode("ascii")) + rb"(--)?[ \t]*(?:\r?\n|$)"
    start = None
    for match in re.finditer(marker, raw):
        if start is not None:
            yield raw[start:match.start()].removesuffix(b"\n").removesuffix(b"\r")
        if match[1]:
            return
        start = match.end()
    if start is not None:
        yield raw[start:]
    raise ValueError("unterminated MIME boundary")


@dataclass
class _Part:
    headers: Message
    data: bytes
    kind: str
    name: str
    cid: str
    text: str = ""
    load: Callable[[], bytes] | None = None
    size: int | None = None
    visual: bool = False

    @property
    def length(self):
        return self.size if self.size is not None else len(self.data)

    def contents(self):
        if self.load is not None:
            self.data, self.load = self.load(), None
        return self.data


@dataclass
class _Budget:
    parts: int = 0
    files: int = 0
    size: int = 0
    pages: int = 0
    images: int = 0
    parsed: int = 0


@dataclass
class _Envelope:
    doc: Document
    budget: _Budget
    depth: int
    files: list[_Part] = field(default_factory=list)

    def parse(self, raw, level=0):
        self.budget.parts += 1
        self.budget.parsed += len(raw)
        if self.budget.parts > MAX_PARTS or level > MAX_DEPTH or self.budget.parsed > MAX_PARSE_BYTES:
            raise ValueError("MIME nesting or part limit")
        if time_up(self.doc):
            time_limit_reached(self.doc, "email partly read")
            return []
        # Header-only parsing prevents the library from recursively opening
        # message/rfc822 files or interpreting a delivery report as headers.
        if len(raw) > 256 * 1024 and not re.search(rb"\r?\n\r?\n", raw[:256 * 1024]):
            raise ValueError("mail header too long")
        header = BytesHeaderParser().parsebytes(raw)
        if not level:
            values = {key.lower(): val for key, val in header.raw_items()}
            lines = [f"{key}: {_header(values[key.lower()], self.doc)}" for key in _FIELDS if key.lower() in values]
            if lines:
                _block(self.doc, "\n".join(lines), "email_headers")
        kind = header.get_content_type()
        name = _header(header.get_filename() or "", self.doc).replace("\\", "/").split("/")[-1]
        cid = str(header.get("Content-ID", "")).strip().strip("<>")
        data = header.get_payload(decode=True) or b""
        if header.defects:
            _flag(self.doc, "email_header_damaged")
        # The part owns the transfer-decoded bytes from here on.
        header.set_payload(None)
        part = _Part(header, data, kind, name, cid)
        disposition = header.get_content_disposition()
        picture = kind.startswith("image/") and (cid or disposition == "inline")
        if disposition == "attachment" or (level and name and not picture):
            self.files.append(part)
            return []
        if kind.startswith("multipart/"):
            choices = []
            # A missing closing boundary does not invalidate earlier parts.
            try:
                for child in _parts(part.data, header.get_boundary()):
                    if time_up(self.doc):
                        time_limit_reached(self.doc, "email partly read")
                        break
                    choices.extend(self.parse(child, level + 1))
            except _BAD as exc:
                if not choices:
                    raise
                _notice(self.doc, "email_unreadable", type(exc).__name__)
            if kind == "multipart/alternative" or (
                len(choices) == 2 and {p.kind for p in choices} == {"text/plain", "text/html"}
            ):
                return self.alternative(choices)
            return choices
        if kind in ("text/plain", "text/html"):
            charset = header.get_content_charset()
            if kind == "text/html":
                meta = htmlread._META_CHARSET.search(part.data[:4096])
                charset = charset or (meta[1].decode("ascii", "ignore").lower() if meta else None)
                part.visual = charset in htmlread._VISUAL
            part.text = _decode(part.data, charset, self.doc, html=kind == "text/html")
            return [part]
        if picture and not cid:
            return [part]
        self.files.append(part)
        return []

    def alternative(self, choices):
        plain = next((p for p in choices if p.kind == "text/plain" and p.text.strip()), None)
        html = next((p for p in reversed(choices) if p.kind == "text/html"), None)
        if html and plain:
            tree = htmlread._Builder()
            try:
                tree.feed(html.text)
                tree.close()
            except (htmlread._Truncated, AssertionError, ValueError):
                return [plain]
            shown = htmlread._raw_text(tree.root)
            pictures = [e for e in tree.root.iter() if e.tag == "img" and not htmlread._hidden(e)
                        and e.attrs.get("src", "").lower().startswith(("cid:", "data:"))]
            # Outlook expands links into long angle-bracketed destinations
            # in the fallback. They say nothing about the length on screen.
            unexpanded = re.sub(r"(?i)<(?:https?://|mailto:|tel:|cid:)[^<>]*>", "", plain.text)
            visible = "".join(shown.split())
            fallback = "".join(unexpanded.split())
            if len(visible) <= len(fallback):
                if not pictures:
                    return [plain]
                # Generated separators, direction marks and image labels
                # can also make a fallback longer than the illustrated body.
                labels = "".join(e.attrs.get("alt", "") for e in pictures)
                words = re.compile(r"[^\W_]+")
                content = set(words.findall(shown + " " + labels))
                if fallback != visible and any(word not in content for word in words.findall(unexpanded)):
                    return [plain]
        return [html or plain] if html or plain else choices[:1]

    def read(self, raw, *, outlook=False):
        if outlook:
            from heocr.outlook import message

            self.render(message(raw, self))
        else:
            try:
                body = self.parse(raw)
            except _BAD:
                # Complete attachment parts can precede the first body part.
                if self.files and office_switches.PARTIAL_MAIL:
                    self.render([])
                raise
            self.render(body)

    def html(self, text, image=None, *, visual=False):
        # A stale meta tag must not reinterpret the decoded message.
        htmlread.read_html(codecs.BOM_UTF8 + text.encode(), self.doc, inline_image=image,
                           text_node=_logical if visual else None)

    def render(self, body):
        related = {p.cid: p for p in self.files if p.cid and p.kind.startswith("image/")
                   and p.headers.get_content_disposition() != "attachment"}

        def image(cid):
            part = related.get(unquote(cid))
            if part is None:
                return None
            if part in self.files:
                self.files.remove(part)
            self.budget.images += 1
            if self.budget.images > MAX_PARTS:
                _notice(self.doc, "email_image_limit")
            elif part.length > htmlread.MAX_DATA_URI_BYTES:
                _notice(self.doc, "image_too_large")
            else:
                try:
                    return part.contents()
                except _BAD as exc:
                    _notice(self.doc, "image_not_read", type(exc).__name__)
            return None

        for part in body:
            if time_up(self.doc):
                time_limit_reached(self.doc, "email body partly read")
                return
            if part.kind == "text/plain":
                _plain(self.doc, part.text)
            elif part.kind == "text/html":
                self.html(part.text, image, visual=part.visual)
            else:
                from heocr.docx.reader import image_blocks

                self.doc.blocks.extend(image_blocks(self.doc, part.data, "body", None, source="email", tool="heocr.mail"))
        for part in self.files:
            self.attachment(part)

    def attachment(self, part):
        doc, budget = self.doc, self.budget
        size = part.length
        _block(doc, f"Attachment: {part.name or '(unnamed)'} ({part.kind}, {size} bytes)", "email_attachment")
        if not doc.options.get("email_attachments"):
            _flag(doc, "email_attachments_not_read")
            return
        budget.size += size
        budget.files += 1
        if time_up(doc):
            time_limit_reached(doc, "email attachment not read")
        elif self.depth >= MAX_ATTACHMENT_DEPTH or budget.files > MAX_ATTACHMENTS or budget.size > MAX_ATTACHMENT_BYTES:
            _notice(doc, "email_attachment_limit")
        else:
            try:
                self.open_file(part)
            except _BAD as exc:
                _notice(doc, "email_attachment_not_read", type(exc).__name__)

    def open_file(self, part):
        from heocr.api import extract

        doc = self.doc
        kind = identify(part.contents()).format
        if kind in ("eml", "msg") or part.kind == "message/rfc822":
            _Envelope(doc, self.budget, self.depth + 1).read(part.data, outlook=kind == "msg")
        elif part.kind == "text/html" and kind in ("text", "html", "unknown"):
            charset = part.headers.get_content_charset()
            self.html(_decode(part.data, charset, doc, html=True), visual=charset in htmlread._VISUAL)
        elif part.kind == "text/plain" and kind in ("text", "unknown"):
            _plain(doc, _decode(part.data, part.headers.get_content_charset(), doc))
        elif self.budget.pages >= doc._max_pages:
            _notice(doc, "email_attachment_limit")
        else:
            settings = doc._ocr_settings
            remaining = time_left(doc)
            if remaining == 0:
                time_limit_reached(doc, "email attachment not read")
                return
            child = extract(
                part.data, convert=False, repairs=doc.options.get("repairs", True),
                max_pages=doc._max_pages - self.budget.pages, time_limit=remaining,
                ocr=settings is not None, tesseract=(settings or {}).get("cmd"), vlm=None,
            )
            self.budget.pages += len(child.pages)
            if child.text.strip():
                _block(doc, child.text.rstrip("\n"), "email_attachment_body")
            if child.unread or not child.text.strip():
                _notice(doc, "email_attachment_not_read", ", ".join(dict.fromkeys(u.reason for u in child.unread)) or "no text")


def read_email(body: bytes, doc: Document) -> None:
    if len(body) > MAX_MESSAGE:
        _notice(doc, "email_too_large")
    else:
        token = _updates.offline.set(True)
        try:
            _Envelope(doc, _Budget(), 0).read(body, outlook=doc.format == "msg")
        except _BAD as exc:
            _notice(doc, "email_unreadable", type(exc).__name__)
        finally:
            _updates.offline.reset(token)
    if not doc.blocks:
        _flag(doc, "not_read")
