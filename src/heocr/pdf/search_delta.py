"""Keep unchanged image streams in the original revision of a PDFium save."""

from __future__ import annotations

import re
from io import BytesIO


def compact(source: bytes, saved: bytes) -> bytes:
    """Remove duplicate image objects from PDFium's incremental cross-reference table.

    PDFium serializes loaded objects, even when the editor only added text.
    Only scan the generated revision, using its offsets, never looking for
    object delimiters inside binary streams. A /Prev entry must remain.
    """
    if not saved.startswith(source):
        raise ValueError("PDFium could not preserve the original PDF bytes")
    end = re.search(rb"startxref\s+(\d+)\s+%%EOF\s*\Z", saved[-128:])
    if not end:
        raise ValueError("Invalid incremental PDF trailer")
    start = int(end[1])
    if start <= len(source) or not saved.startswith(b"xref", start):
        # PDFium may use a cross-reference stream. Keep that revision intact.
        return saved
    lines = BytesIO(saved[start:])
    lines.readline()
    offsets = []
    while True:
        line = lines.readline().strip()
        if line == b"trailer":
            break
        if not re.fullmatch(rb"\d+ \d+", line):
            raise ValueError("Invalid incremental PDF index")
        first, count = map(int, line.split())
        for number in range(first, first + count):
            row = lines.readline().split()
            if len(row) != 3:
                raise ValueError("Invalid incremental PDF entry")
            if row[2] == b"n":
                offsets.append((int(row[0]), number, int(row[1])))
    trailer = lines.read().rsplit(b"startxref", 1)[0]
    if not re.search(rb"/Prev\s+\d+", trailer):
        raise ValueError("Missing link to the original PDF")
    result = bytearray(source)
    result.extend(b"\n")
    index = {}
    offsets.sort()
    for i, (offset, number, generation) in enumerate(offsets):
        stop = offsets[i + 1][0] if i + 1 < len(offsets) else start
        if not len(source) <= offset < stop <= start:
            raise ValueError("Invalid incremental PDF offsets")
        obj = saved[offset:stop]
        prefix = f"{number} {generation} obj".encode()
        if not obj.startswith(prefix):
            raise ValueError("PDF object and index disagree")
        header, _, rest = obj.partition(b"stream\r\n")
        if rest and re.search(rb"/Subtype\s*/Image\b", header):
            # Never discard a newly promoted inline image. Require the old
            # indirect object and its exact encoded data in the source.
            payload = rest.rsplit(b"\r\nendstream", 1)[0]
            original = re.search(rb"(?m)^" + prefix + rb"\b", source)
            if original and payload:
                # Check that the payload belongs to that image, not simply
                # to some other object whose number ends with these digits.
                marker = re.match(rb"\s*<<(?:(?!endobj|stream).)*?>>\s*stream\r?\n",
                                  source[original.end():original.end() + 16384], re.S)
                if (marker and re.search(rb"/Subtype\s*/Image\b", marker[0])
                        and source.startswith(payload, original.end() + marker.end())):
                    continue
        index[number] = (len(result), generation)
        result.extend(obj)
    pos = len(result)
    result.extend(b"xref\n")
    for number, (offset, generation) in sorted(index.items()):
        result.extend(f"{number} 1\n{offset:010} {generation:05} n \n".encode())
    result.extend(b"trailer\n" + trailer + b"startxref\n%d\n%%%%EOF\n" % pos)
    return bytes(result)
