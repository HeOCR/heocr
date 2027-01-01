"""Compare a centred Word paragraph to the body type immediately below it."""

from __future__ import annotations

from itertools import groupby
import re

from heocr.docx.numbering import W
from heocr.docx.styles import Styles
from heocr.office_titles import mark


def _amount(value: str) -> int:
    return int(value) if value.isdecimal() and len(value) <= 5 else 0


def _format(p, style, styles: Styles):
    props = [p.find(W + "pPr"), *(s.ppr for s in styles.chain(style))]

    def prop(name, attr="val"):
        for source in props:
            field = source.find(W + name) if source is not None else None
            if field is not None and W + attr in field.attrib:
                return field.get(W + attr)
        return ""

    sizes = []
    bold = True
    for run in p.findall(W + "r"):
        text = "".join(t.text or "" for t in run.findall(W + "t"))
        if not text.strip():
            continue
        rpr = run.find(W + "rPr")
        ref = rpr.find(W + "rStyle") if rpr is not None else None
        rstyle = ref.get(W + "val") if ref is not None else None

        hebrew = bool(re.search("[א-ת]", text))

        def value(name):
            field = styles.run_property(rpr, rstyle, style, name, complex_script=hebrew)
            return field.get(W + "val", "1") if field is not None else ""

        sizes.append(_amount(value("sz")))
        bold &= value("b") not in ("", "0", "off", "false")
    return (prop("jc") == "center", bool(sizes) and bold, min(sizes, default=0),
            max(sizes, default=0), _amount(prop("spacing", "after")))


def mark_titles(blocks, paragraphs, styles: Styles) -> None:
    candidates = []
    for _, group in groupby(blocks, key=lambda b: b.page):
        page = [b for b in group if b.text.strip() or b.kind == "table"]
        # Word only gives us explicit breaks. Do not infer where a long
        # stream paginates or search deep into it for emphasized sentences.
        top = []
        for i, b in enumerate(page[:5]):
            if id(b) not in paragraphs or b.kind != "text":
                continue
            p, style = paragraphs[id(b)]
            centered, bold, size, _, space = _format(p, style, styles)
            if centered and bold:
                top.append((i, size, space))
        if len(top) != 1:
            continue
        i, size, space = top[0]
        if i + 1 >= len(page):
            continue
        b, body = page[i:i + 2]
        if (id(body) not in paragraphs or body.kind not in ("text", "list_item")
                or len(body.text.split()) < 2 or any(len(prev.text.split()) >= 6 for prev in page[:i])):
            continue
        centered, _, _, body_size, body_space = _format(*paragraphs[id(body)], styles)
        if len(body.text.split()) < 4 and (i + 2 >= len(page) or page[i + 2].kind not in ("text", "list_item")):
            continue
        # Font sizes are half-points and paragraph spacing is in twips.
        if not centered and ((body_size and size >= body_size + 2) or space >= body_space + 120):
            candidates.append(b)
    mark(blocks, candidates)
