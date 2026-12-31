"""Isolated artwork in a scan. Only the optional Word view uses these pixels."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageFilter

from heocr.ocr.pieces import _components

# Work at about a pixel per point and keep only small, bounded inline images.
_MAX_BYTES = 16 * 1024 * 1024
_MAX_PAGE = 4
_MAX_EDGE = 1200


@dataclass
class Picture:
    box: tuple[float, float, float, float]
    data: bytes


def _boxes(blocks, unread):
    for block in blocks:
        if block.kind == "table":
            yield block.bbox
            continue
        found = False
        for line in block.lines or ():
            if line.text.strip():
                found = True
                yield line.bbox
        if not found and (block.text.strip() or block.label):
            yield block.bbox
    for item in unread:
        if item.bbox:
            yield item.bbox


def _clear(box, boxes):
    x, y, r, b = box
    return all(other and (r <= other[0] or b <= other[1] or x >= other[2] or y >= other[3]) for other in boxes)


def _artwork(mask, top, page_width, page_height):
    """A textured plate, compact masthead emblem, or isolated pen stroke."""
    h, w = mask.shape
    fill = mask.mean()
    across = (mask[:, 1:] != mask[:, :-1]).sum() / h
    down = (mask[1:] != mask[:-1]).sum() / w
    if w >= page_width * .2 and h >= page_height * .1:
        return fill > .45 and min(across, down) >= 5
    if top < page_height * .14 and .55 <= w / h <= 1.65:
        return .20 < fill < .91 and min(across, down) >= 3 and max(across, down) >= 5
    return (top > page_height * .2 and 1.7 < w / h < 4 and .055 < fill < .18
            and 2.4 <= min(across, down) and max(across, down) < 6)


def _crops(image, width, height, boxes):
    import numpy as np

    if not (180 <= width <= 1200 and 240 <= height <= 1600 and width < height):
        return
    sx, sy = image.width / width, image.height / height
    if min(sx, sy) < 1 or abs(sx - sy) > .01 * sx:
        return
    gray = image.resize((round(width), round(height)), Image.Resampling.BOX).convert("L")
    ink = np.asarray(gray) < 199
    if ink.mean() > .24:
        return
    # Join nearby strokes *before* testing text overlap. Masking words first
    # would let an overlapping stamp through in several pieces.
    regions = np.asarray(gray.filter(ImageFilter.MinFilter(3))) < 199
    # Bound the number of horizontal runs on a screen of scattered dots.
    if np.count_nonzero(regions[:, 1:] & ~regions[:, :-1]) > 60_000:
        return
    for ys, starts, ends in _components(regions):
        x, y, r, b = map(int, (starts.min() + 1, ys.min() + 1, ends.max(), ys.max()))
        if not (24 <= r - x <= .76 * width and 20 <= b - y <= .38 * height and x >= 3 and y >= 3
                and r <= width - 3 and b <= height - 3):
            continue
        box = (x - 2, y - 2, r + 2, b + 2)
        if not _clear(box, boxes) or not _artwork(ink[y:b, x:r], y, width, height):
            continue
        # Leave white space on all sides. Two adjacent components can have
        # intersecting bounding rectangles even when their pixels never meet.
        margin = ink[y - 2:b + 2, x - 2:r + 2]
        if margin.sum() > ink[y:b, x:r].sum() + 2:  # ignore isolated dust pixels
            continue
        crop = image.crop(tuple(round(v * s) for v, s in zip(box, (sx, sy, sx, sy))))
        crop.thumbnail((_MAX_EDGE, _MAX_EDGE))
        out = BytesIO()
        crop = crop.convert("RGB")
        crop.info.clear()  # no source metadata or thumbnail
        crop.save(out, "PNG")
        yield Picture(box, out.getvalue())


class ScanPictures:
    """Keep just the cuts from the selected reading, never a full page."""

    def __init__(self):
        self.frame = None
        self.pages = {}
        self.remaining = _MAX_BYTES

    def collect(self, page, blocks, unread):
        if (self.frame is None or self.remaining <= 0 or page.route != "ocr"
                or {"ocr_page_turned", "ocr_photo_straightened", "hw_page_turned"} & set(page.flags)
                or not any(b.source == "ocr" and b.text.strip() for b in blocks)):
            return
        boxes = list(_boxes(blocks, unread))
        cuts = []
        for pic in _crops(self.frame, page.width, page.height, boxes):
            if len(pic.data) > self.remaining:
                break
            cuts.append(pic)
            boxes.append(pic.box)
            self.remaining -= len(pic.data)
            if len(cuts) >= _MAX_PAGE:
                break
        if cuts:
            self.pages[page.index] = (page, cuts)


def numbered(doc):
    """Stable package identifiers, including when a page was retried."""
    number = 0
    for page in doc.pages:
        saved = doc._docx_pictures.pages.get(page.index)
        if saved and saved[0] is page:
            for pic in saved[1]:
                number += 1
                yield number, page, pic


def placements(doc, body):
    """Put a cut before its following paragraph. Never split a joined paragraph."""
    from collections import defaultdict

    before = defaultdict(list)
    blocks, unread, flow = defaultdict(list), defaultdict(list), defaultdict(list)
    for block in doc.blocks:
        blocks[block.page].append(block)
    for item in doc.unread:
        unread[item.page].append(item)
    for block in body:
        if block.kind != "figure" and (block.text or block.cells):
            flow[block.page].append(block)
    for number, page, pic in numbered(doc):
        i = page.index
        if not flow[i] or not _clear(pic.box, _boxes(blocks[i], unread[i])):
            continue
        # A letterhead can sit level with the first line of an address.
        if pic.box[1] < page.height * .14:
            following = flow[i][0]
        else:
            following = next((b for b in flow[i] if b.bbox and b.bbox[1] >= pic.box[3]), None)
            if following is None or any(not b.bbox for b in flow[i]):
                continue
        before[id(following)].append((number, pic))
    return before


def drawing(number, picture, page_break, hebrew):
    """One inline DrawingML picture. Source coordinates are points."""
    text_width = 9026  # twips, A4 portrait between one-inch margins
    x, y, right, bottom = picture.box
    width, height = right - x, bottom - y
    # Don't move a large plate into the gutter or silently shrink it.
    if width * 20 > text_width or height > 600:
        return ""
    inset = max(0, min(round((x - 72) * 20), text_width - round(width * 20)))
    size = f'cx="{round(width * 12700)}" cy="{round(height * 12700)}"'
    alt = "תמונה מהסריקה" if hebrew else "Picture from the scan"
    br = "<w:pageBreakBefore/>" if page_break else ""
    ns = "http://schemas.openxmlformats.org/drawingml/2006"
    return (
        f'<w:p><w:pPr><w:keepNext/>{br}<w:bidi w:val="0"/><w:spacing w:after="0" w:line="240" w:lineRule="auto"/>'
        f'<w:ind w:left="{inset}"/><w:jc w:val="left"/></w:pPr><w:r><w:drawing>'
        f'<wp:inline xmlns:wp="{ns}/wordprocessingDrawing" xmlns:a="{ns}/main" xmlns:pic="{ns}/picture">'
        f'<wp:extent {size}/><wp:docPr id="{number}" name="Scan {number}" descr="{alt}"/>'
        f'<a:graphic><a:graphicData uri="{ns}/picture"><pic:pic><pic:nvPicPr>'
        f'<pic:cNvPr id="{number}" name="Scan {number}"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="rIdScan{number}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext {size}/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData>'
        '</a:graphic></wp:inline></w:drawing></w:r></w:p>'
    )


def attach(doc, files):
    """Only package pixels for drawings actually written to the body."""
    import re

    used = set(re.findall(r'r:embed="rIdScan([0-9]+)"', files["word/document.xml"]))
    if not used:
        return
    types = "[Content_Types].xml"
    rels = "word/_rels/document.xml.rels"
    files[types] = files[types].replace("<Override ", '<Default Extension="png" ContentType="image/png"/><Override ', 1)
    links = []
    for number, _, pic in numbered(doc):
        if str(number) in used:
            name = f"media/scan{number}.png"
            files["word/" + name] = pic.data
            links.append(f'<Relationship Id="rIdScan{number}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{name}"/>')
    files[rels] = files[rels].replace("</Relationships>", "".join(links) + "</Relationships>")
