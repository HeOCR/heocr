"""Saved Outlook mail (MS-OXMSG). Read message properties, never activate OLE objects."""

from __future__ import annotations

import struct
from datetime import datetime, timedelta, timezone
from email.message import Message
from email.parser import HeaderParser
from email.utils import format_datetime

from heocr.identify import _END, _FREE, _ole_layout
from heocr.mail import MAX_PARTS, _CONTROL, _FIELDS, _Part, _block, _decode, _flag, _header, _notice


def _chain(first, table, limit):
    seen = set()
    while first not in (_END, _FREE):
        if first >= len(table) or first in seen or len(seen) >= limit:
            raise ValueError("invalid Outlook sector chain")
        seen.add(first)
        yield first
        first = table[first]


class _Storage:
    """A bounded view of the root and its direct recipient and attachment storages."""

    def __init__(self, raw):
        size, sector, fat, first, count = _ole_layout(raw)
        self.sector, self.fat, self.size = sector, fat, size
        if struct.unpack_from("<H", raw, 32)[0] != 6 or struct.unpack_from("<I", raw, 56)[0] != 4096:
            raise ValueError("invalid mini sector layout")
        directory = b"".join(sector(i) for i in _chain(first, fat, 16384 * 128 // size))
        if not directory or directory[66] != 5:
            raise ValueError("missing Outlook root")
        self.directory = directory
        self.visited = {0}
        start, length = struct.unpack_from("<II", raw, 60)
        mini = b"".join(sector(i) for i in _chain(start, fat, min(length, count // 8 + 1)))
        self.mini = [item[0] for item in struct.iter_unpack("<I", mini)]
        # Index the mini stream by sector. Do not materialise attachment bytes.
        self.small = list(_chain(self.location(directory)[0], fat, count))
        self.remaining = len(raw)

    @staticmethod
    def location(entry):
        return struct.unpack_from("<IQ", entry, 116)

    def children(self, parent=None):
        if parent is None:
            parent = self.directory
        stack = [struct.unpack_from("<I", parent, 76)[0]]
        entries = {}
        while stack:
            i = stack.pop()
            if i == _FREE:
                continue
            if i in self.visited or i >= len(self.directory) // 128:
                raise ValueError("damaged Outlook directory")
            self.visited.add(i)
            entry = self.directory[i * 128:(i + 1) * 128]
            length = struct.unpack_from("<H", entry, 64)[0]
            if not 2 <= length <= 64 or entry[66] not in (1, 2):
                raise ValueError("invalid Outlook property")
            name = entry[:length - 2].decode("utf-16-le")
            entries[name] = entry
            stack.extend(struct.unpack_from("<II", entry, 68))
        return entries

    def read(self, entry):
        if entry is None:
            return b""
        first, n = self.location(entry)
        if entry[66] != 2 or n > self.remaining:
            raise ValueError("invalid Outlook stream")
        self.remaining -= n
        if not n:
            return b""
        if n < 4096:
            pieces = []
            for i in _chain(first, self.mini, (n + 63) // 64):
                idx, offset = divmod(i * 64, self.size)
                if idx >= len(self.small):
                    raise ValueError("mini sector outside Outlook root")
                pieces.append(self.sector(self.small[idx])[offset:offset + 64])
            data = b"".join(pieces)
        else:
            data = b"".join(self.sector(i) for i in _chain(first, self.fat, (n + self.size - 1) // self.size))
        if len(data) < n:
            raise ValueError("truncated Outlook property")
        return data[:n]


def _fixed(data, skip):
    return {data[i:i + 4][::-1].hex().upper(): int.from_bytes(data[i + 8:i + 16], "little")
            for i in range(skip, len(data) - 15, 16)}


def message(raw, envelope):
    doc = envelope.doc
    storage = _Storage(raw)
    root = storage.children()
    props = _fixed(storage.read(root.get("__properties_version1.0")), 32)
    cp = props.get("3FDE0003", 0) & 0xFFFFFFFF
    charset = {65001: "utf-8", 28598: "iso-8859-8", 38598: "iso-8859-8-i"}.get(cp, f"cp{cp}" if cp else None)

    def value(entries, key):
        stream = entries.get("__substg1.0_" + key + "001F")
        if stream is not None:
            return _CONTROL.sub("", storage.read(stream).decode("utf-16-le", "replace"))
        data = storage.read(entries.get("__substg1.0_" + key + "001E"))
        return _decode(data, charset, doc) if data else ""

    transport = HeaderParser().parsestr(value(root, "007D"))
    headers = {key: _header(transport[key], doc) for key in _FIELDS if transport[key]}
    subject = value(root, "0037")
    if subject:
        headers["Subject"] = subject
    if "From" not in headers:
        name = value(root, "0C1A")
        addr = value(root, "5D01") or value(root, "0C1F")
        headers["From"] = f"{name} <{addr}>" if name and addr and addr != name else name or addr
    if "Date" not in headers:
        ticks = props.get("00390040") or props.get("0E060040")
        if ticks:
            try:
                headers["Date"] = format_datetime(datetime(1601, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=ticks // 10))
            except OverflowError:
                _flag(doc, "email_header_damaged")
    recipients = {"To": [], "Cc": []}
    for name, entry in sorted(root.items()):
        if not name.startswith(("__recip_version1.0_#", "__attach_version1.0_#")) or entry[66] != 1:
            continue
        envelope.budget.parts += 1
        if envelope.budget.parts > MAX_PARTS:
            raise ValueError("too many Outlook parts")
        children = storage.children(entry)
        if name.startswith("__recip"):
            row = _fixed(storage.read(children.get("__properties_version1.0")), 8)
            kind = row.get("0C150003", 0) & 0xFFFFFFFF
            if kind in (1, 2):
                label = value(children, "39FE") or value(children, "3003") or value(children, "3001")
                if label:
                    recipients["To" if kind == 1 else "Cc"].append(label)
            continue
        filename = value(children, "3707") or value(children, "3704") or value(children, "3001")
        filename = " ".join(filename.replace("\\", "/").split("/")[-1].split())
        mime = "".join(value(children, "370E").lower().split()) or "application/octet-stream"
        cid = value(children, "3712").strip("<>")
        stream = children.get("__substg1.0_37010102")
        if stream is None:
            _notice(doc, "email_embedded_object", filename or None)
            continue
        size = storage.location(stream)[1]
        envelope.files.append(_Part(Message(), b"", mime, filename, cid,
                                    size=size, load=lambda stream=stream: storage.read(stream)))
    for key, tag in (("To", "0E04"), ("Cc", "0E03")):
        if key not in headers:
            headers[key] = ", ".join(recipients[key]) or value(root, tag)
    lines = [f"{key}: {' '.join(headers[key].split())}" for key in _FIELDS if headers.get(key)]
    if lines:
        _block(doc, "\n".join(lines), "email_headers")
    plain = value(root, "1000")
    html = value(root, "1013")
    if not html:
        data = storage.read(root.get("__substg1.0_10130102"))
        if data:
            html = _decode(data, charset, doc, html=True)
    choices = [_Part(Message(), b"", kind, "", "", text) for kind, text in
               (("text/plain", plain), ("text/html", html)) if text.strip()]
    if charset == "iso-8859-8" and html.strip() and not root.get("__substg1.0_1013001F"):
        choices[-1].visual = True
    if not choices:
        _notice(doc, "email_body_not_read", "No plain or HTML body. Save as EML or print to PDF.")
    return envelope.alternative(choices)
