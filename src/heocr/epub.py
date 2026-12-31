"""Read an EPUB in memory. Only manifest content can supply a chapter or picture."""

from __future__ import annotations

import io
import posixpath
import re
import zipfile
import zlib
from dataclasses import replace
from urllib.parse import quote, unquote, urlsplit

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException

from heocr import htmlread
from heocr.contract import Document, Unread, time_limit_reached, time_up
from heocr.docx.reader import MAX_EXPANDED_BYTES, MAX_MEMBERS, MAX_PART_BYTES, image_blocks

_HTML = {"application/xhtml+xml", "text/html"}
_ERRORS = (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile, NotImplementedError,
           zlib.error, ElementTree.ParseError, DefusedXmlException)


def _local(base: str, href: str) -> str:
    """Resolve a relative IRI without letting normalization hide an escape above the root."""
    try:
        uri = urlsplit(href)
        path = unquote(uri.path, errors="strict")
    except ValueError:
        return ""
    if uri.scheme or uri.netloc or path.startswith("/") or "\\" in path or ":" in path or "\0" in path:
        return ""
    if not path:
        return base if href.startswith("#") else ""
    path = posixpath.normpath(posixpath.join(posixpath.dirname(base), path))
    return "" if path in (".", "..") or path.startswith("../") else path


class _Book:
    def __init__(self, archive: zipfile.ZipFile, doc: Document):
        self.archive = archive
        self.doc = doc
        self.remaining = MAX_EXPANDED_BYTES
        self.items = {}
        self.types = {}
        self.queue = []
        self.scheduled = set()
        self.ids = {}
        self.notes = set()
        self.linked = set()
        self.targets = {}
        self.calls = set()

    def read(self, name, limit=MAX_PART_BYTES):
        info = self.archive.getinfo(name)
        if info.file_size > min(limit, self.remaining):
            raise ValueError("size limit")
        self.remaining -= info.file_size
        return self.archive.read(info)

    def schedule(self, name, number):
        if name not in self.scheduled:
            self.queue.append((name, number))
            self.scheduled.add(name)

    def package(self):
        root = ElementTree.fromstring(self.read("META-INF/container.xml"))
        opf = root.find("./{*}rootfiles/{*}rootfile")
        path = _local("", opf.get("full-path", "")) if opf is not None else ""
        package = ElementTree.fromstring(self.read(path))
        for item in package.findall("./{*}manifest/{*}item"):
            name = _local(path, item.get("href", ""))
            if name and item.get("id"):
                self.items[item.get("id")] = name
                self.types[name] = item.get("media-type", "")
        spine = package.findall("./{*}spine/{*}itemref")
        if not spine or len(spine) > MAX_MEMBERS:
            raise ValueError("invalid spine")
        supplements = []
        for i, ref in enumerate(spine, 1):
            name = self.items.get(ref.get("idref"))
            if not name or name not in self.archive.NameToInfo:
                self.warn("epub_missing_part", f"spine item {i} is missing")
            elif self.types[name] not in _HTML:
                self.warn("epub_unsupported_part", f"spine item {i} is not HTML")
            elif ref.get("linear") == "no":
                supplements.append((name, i))
            else:
                self.schedule(name, i)
        for name, i in supplements:
            self.schedule(name, i)

    def warn(self, reason, detail):
        self.doc.unread.append(Unread(scope="document", reason=reason, detail=detail))

    def key(self, path, fragment):
        # No archive paths or arbitrary markup in generated Markdown anchors.
        return self.ids.setdefault((path, fragment), f"epub{len(self.ids) + 1}")

    def link(self, href, is_call):
        try:
            uri = urlsplit(href)
        except ValueError:
            return ""
        if uri.scheme == "mailto" or (uri.scheme in ("https", "http") and uri.netloc):
            return quote(href, safe=":/?&=+#%@.,~-_")
        name = _local(self.path, href)
        if not name:
            return ""
        if name not in self.types or name not in self.archive.NameToInfo:
            self.warn("epub_missing_part", f"link in part {self.number} has no local target")
            return ""
        key = self.key(name, unquote(uri.fragment))
        if is_call:
            self.calls.add(key)
        if self.types[name] in _HTML:
            self.schedule(name, len(self.queue) + 1)
        return "#" + key

    def visit(self, walker, element, ctx):
        """Additional handling at visible HTML elements. Ordinary flow stays with the web reader."""
        attrs = element.attrs
        tag = element.tag
        ident = attrs.get("id") or (attrs.get("name") if tag == "a" else None)
        roles = set(attrs.get("epub:type", "").split() + attrs.get("role", "").split())
        if ident:
            if tag in htmlread.BLOCK or tag in htmlread.HEADINGS:
                walker.flush()
            key = self.key(self.path, ident)
            note = roles & {"footnote", "endnote", "doc-footnote", "doc-endnote"}
            if note:
                walker.flush()
            self.positions.setdefault(key, (walker.blocks, len(walker.blocks)))
            if note:
                before = len(walker.blocks)
                note_ctx = replace(ctx, role="footnote")
                walker.blocks.extend(htmlread._Walker(walker.r, note_ctx).run(element, note_ctx))
                for block in walker.blocks[before:]:
                    block.role, block.note_id = "footnote", key
                    self.notes.add(key)
                return True
        if tag == "a" and attrs.get("href"):
            href = self.link(attrs["href"].strip(), bool(roles & {"noteref", "doc-noteref"}))
            pieces, start = walker.pieces, len(walker.pieces)
            walker.children(element, ctx)
            if href and pieces is walker.pieces and len(pieces) > start:
                walker.links.append((start, len(pieces), href))
            return True
        if tag == "img" and not attrs.get("src", "").lower().startswith("data:"):
            name = _local(self.path, attrs.get("src", ""))
            if not name:
                return False  # HTML records a remote or unsafe image without fetching it.
            walker.flush()
            try:
                if not self.types.get(name, "").startswith("image/"):
                    raise KeyError
                data = self.read(name, htmlread.MAX_DATA_URI_BYTES)
            except _ERRORS:
                self.warn("image_not_read", f"missing or unreadable image in part {self.number}")
            else:
                walker.blocks.extend(image_blocks(self.doc, data, ctx.role, None, source="html", tool=htmlread.TOOL))
            return True
        return False

    def attach(self, block, pieces, links):
        # HTML folds whitespace and optionally removes bidi marks. Map only the
        # link boundaries, using the non-space characters retained on both sides.
        drop = r"\s|[\u200e\u200f\u061c]" if self.doc.options.get("repairs", True) else r"\s"
        boundaries = [0]
        for s in pieces:
            boundaries.append(boundaries[-1] + len(re.sub(drop, "", s)))
        needed = {k for first, last, _ in links for k in (boundaries[first], boundaries[last] - 1)}
        offsets = {i: m.start() for i, m in enumerate(re.finditer(r"\S", block.text)) if i in needed}
        for first, last, href in links:
            a, b = boundaries[first], boundaries[last]
            if a < b and a in offsets and b - 1 in offsets:
                block.links.append(dict(start=offsets[a], end=offsets[b - 1] + 1, href=href))

    def chapter(self, name, number):
        self.path, self.number = name, number
        self.positions = {}
        start = len(self.doc.blocks)
        before = len(self.doc.flags)
        evidence = self.doc.format_evidence
        htmlread.read_html(self.read(name), self.doc, book=self)
        self.doc.format_evidence = evidence
        flags = self.doc.flags[before:]
        del self.doc.flags[before:]
        for flag in flags:
            if flag not in ("not_read", "no_text") and flag not in self.doc.flags:
                self.doc.flags.append(flag)
        if start < len(self.doc.blocks):
            self.targets[self.key(name, "")] = self.doc.blocks[start]
        for key, (blocks, i) in self.positions.items():
            if i < len(blocks):
                self.targets[key] = blocks[i]

    def resolve(self):
        missing = set()
        for block in self.doc.blocks:
            for owner in [block, *(c for row in block.cells or [] for c in row)]:
                for link in owner.links:
                    if not link["href"].startswith("#"):
                        continue
                    key = link["href"][1:]
                    target = self.targets.get(key)
                    if not target:
                        missing.add(key)
                        continue
                    if key in self.calls and target.role == "body" and target.kind == "text":
                        target.role, target.note_id = "footnote", key
                        self.notes.add(key)
                    if key in self.notes:
                        if owner.note_refs is None:
                            owner.note_refs = []
                        owner.note_refs.append(dict(kind="footnote", id=key, offset=link["start"]))
                    elif key not in self.linked:
                        self.linked.add(key)
                        target.anchors.append(key)
        if missing:
            self.warn("epub_link_unresolved", f"{len(missing)} link targets were not found")

    def run(self):
        self.package()
        # Nonlinear notes can be reached from earlier or later chapters. Each
        # archive member is visited at most once, even through cyclic links.
        for name, number in self.queue:
            if time_up(self.doc):
                time_limit_reached(self.doc, "remaining book parts not read")
                break
            try:
                self.chapter(name, number)
            except _ERRORS:
                self.warn("epub_unreadable_part", f"could not read part {number}")
        self.resolve()


def _protected(archive):
    # The EPUB standard also uses encryption.xml for obfuscated fonts.
    # We never read font bytes. Any other algorithm or unclear entry fails closed.
    name = "META-INF/encryption.xml"
    if name not in archive.NameToInfo:
        return False
    try:
        data = ElementTree.fromstring(archive.read(name)).findall(".//{*}EncryptedData")
    except _ERRORS:
        return True
    obfuscation = {"http://www.idpf.org/2008/embedding", "http://ns.adobe.com/pdf/enc#RC"}
    for entry in data:
        methods = entry.findall("{*}EncryptionMethod")
        refs = entry.findall("{*}CipherData/{*}CipherReference")
        if len(methods) != 1 or methods[0].get("Algorithm") not in obfuscation or len(refs) != 1:
            return True
        target = _local("", refs[0].get("URI", ""))
        if target not in archive.NameToInfo or not target.lower().endswith((".ttf", ".otf", ".woff", ".woff2")):
            return True
    return not data


def read_epub(body: bytes, doc: Document) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            infos = archive.infolist()
            if (len(infos) > MAX_MEMBERS or sum(i.file_size for i in infos) > MAX_EXPANDED_BYTES
                    or any(i.file_size > MAX_PART_BYTES for i in infos)):
                doc.unread.append(Unread("document", "epub_too_large", detail="EPUB exceeds the ZIP member or size limit"))
            elif any(i.flag_bits & 1 for i in infos) or _protected(archive):
                doc.unread.append(Unread("document", "epub_encrypted", detail="Use an unencrypted copy of this book."))
            elif len(archive.NameToInfo) != len(infos):
                raise ValueError("duplicate members")
            else:
                _Book(archive, doc).run()
    except _ERRORS:
        doc.unread.append(Unread("document", "epub_unreadable", detail="Could not read the EPUB container, package or spine."))
    if not doc.blocks:
        doc.flags.append("not_read" if doc.unread else "no_text")
