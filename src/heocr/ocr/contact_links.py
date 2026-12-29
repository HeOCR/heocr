"""Read dark printed link targets between light contacts on a scan.

Some web prints show both an address and its parenthesized link target.
The page reader can see only the light words. Never expand a link from the
visible label alone, or treat the symbols on either side as digits.
"""

import re

from PIL import ImageOps

from heocr.contract import Unread, time_up
from heocr.ocr.contact_fields import _EMAIL
from heocr.ocr.tesseract import OcrUnavailable


def _gap(gray, source):
    words = source.words
    if (len(words) not in (2, 3) or len(words) == 3 and words[0].text != "-"
            or any(w.inserted or w.unconfirmed for w in words)
            or source.text != " ".join(w.text for w in words)):
        return None
    mail, phone = words[-2:]
    if not (_EMAIL.fullmatch(mail.text) and re.fullmatch(r"[0-9]{2,4}-[0-9]{6,8}", phone.text)):
        return None
    x, y, r, bottom = map(round, source.bbox)
    left, right = round(mail.bbox[2]), round(phone.bbox[0])
    h = bottom - y
    if not (12 <= h <= 128 and 0 <= x < left < right < r <= gray.width and h <= y < bottom <= gray.height - 2
            and 10 * h <= right - left <= min(50 * h, 3000)
            and min(mail.bbox[3], phone.bbox[3]) - max(mail.bbox[1], phone.bbox[1]) >= h / 2):
        return None
    box = (left, y - 2, right, bottom + 2)
    gap = gray.crop(box)
    hist = gap.histogram()
    fill = max(range(256), key=hist.__getitem__)
    area = gap.width * gap.height
    if not (65 <= fill <= 165 and sum(hist[fill - 15:fill + 16]) >= .55 * area
            and .04 * area <= sum(hist[:fill // 2]) <= .35 * area):
        return None
    for word in (mail, phone):
        ink = gray.crop(tuple(map(round, word.bbox)))
        if sum(ink.histogram()[fill + 55:]) < .05 * ink.width * ink.height:
            return None
    return box, fill


def _targets(result):
    if len(result.lines) != 1:
        return None
    words = sorted(result.lines[0].words, key=lambda w: w.bbox[0])
    if not 2 <= len(words) <= 4 or any(w.inserted or w.unconfirmed for w in words):
        return None
    mail = re.match(r"\(mailto:([^()]+)\)", words[0].text)
    if not mail or not _EMAIL.fullmatch(mail[1]) or words[0].text[mail.end():] not in ("", ")"):
        return None
    # A split inside the number is allowed only as corroboration of a whole word.
    for tail in (words[-1:], words[-2:]):
        if (tail[0].bbox[0] <= words[0].bbox[2]
                or any(len(w.text) > 1 for w in words[1:-len(tail)])
                or len(tail) == 2 and tail[1].bbox[0] - tail[0].bbox[2] > tail[0].bbox[3] - tail[0].bbox[1]):
            continue
        number = "".join(w.text for w in tail)
        if re.fullmatch(r"\(TEL:[0-9]{8,12}\)", number):
            return mail[0], number, len(tail) == 1, words[0].confidence, min(w.confidence for w in tail)
    return None


def _confirmed(votes, source):
    a, b = map(_targets, votes)
    if not a or not b or a[:2] != b[:2] or not (a[2] or b[2]):
        return None
    mail, tel = source.words[-2:]
    if a[1][5:-1] != tel.text.replace("-", ""):
        return None
    address = a[0][8:-1]
    # A low underscore in the light text can be read as a detached dash.
    # Preserve that original reading. Only the dark target supplies its prefix.
    if address != mail.text and not (len(source.words) == 3 and re.fullmatch(
            r"[a-zA-Z]{1,4}_" + re.escape(mail.text), address)):
        return None
    return a[0], a[1], min(a[3], b[3]), min(a[4], b[4])


def _above(gray, source, fill):
    """A second, sometimes overprinted URL just above the phone."""
    _, y, r, bottom = map(round, source.bbox)
    h = bottom - y
    x = max(0, round(source.words[-1].bbox[0]) - 3 * h)
    mask = gray.crop((x, y - h, min(gray.width, r + 10 * h), y)).point(lambda p: 255 if p < fill / 2 else 0)
    box = mask.getbbox()
    if box and box[1] > 0 and box[3] - box[1] >= .45 * h and box[2] - box[0] > 6 * h:
        return x + box[0], y - h + box[1], x + box[2], y - h + box[3]
    return None


def _occupied(box, scale, others):
    """A different line or table already accounts for this ink."""
    x, y, right, end = (v / scale for v in box)
    return any(a < right and x < c and min(d, end) - max(b, y) >= .5 * min(d - b, end - y)
               for a, b, c, d in others)


def review(doc, engine, gray, blocks, readings, scale, page):
    """At most one local batch per page. Return added non-space characters and unread regions."""
    layout = {tuple(round(v) for v in row.bbox): row for row in readings if "@" in row.text}
    for block in blocks:
        if (block.kind != "text" or len(block.lines or ()) != 1 or block.checks or block.repairs
                or (block.ocr or {}).get("engine") != "tesseract" or "@" not in block.text):
            continue
        line, = block.lines
        source = layout.get(tuple(round(v * scale) for v in line.bbox))
        if (not source or source.text != line.text or line.text != block.text or line.words
                or line.number_boxes or line._inserted or source.number_readings or source.numbers_replaced):
            continue
        candidate = _gap(gray, source)
        if not candidate or time_up(doc):
            continue
        box, fill = candidate
        others = [b.bbox for b in blocks if b is not block and b.bbox]
        others.extend(u.bbox for u in doc.unread if u.page == page and u.bbox)
        if _occupied(box, scale, others):
            continue
        above = _above(gray, source, fill)
        if above and _occupied(above, scale, others):
            above = None
        areas = [box, above] if above else [box]
        crops = [ImageOps.expand(gray.crop(area).point(lambda p: 0 if p < fill * factor else 255), 15, fill=255)
                 for area in areas for factor in (.45, .6)]
        try:
            votes = engine.recognize_batch(crops, round(scale * 72), psm=7)
        except OcrUnavailable:
            return 0, 0
        if len(votes) != len(crops):
            return 0, 0
        pending = []
        added = 0
        if confirmed := _confirmed(votes[:2], source):
            mail, tel, cm, ct = confirmed
            prefix, number = line.text.rsplit(" ", 1)
            block.text = line.text = f"{prefix} {mail} {tel} {number}"
            block.flags.append("ocr_contact_links_recovered")
            scores = [(w.text, w.confidence) for w in source.words]
            scores[-1:-1] = [(mail, cm), (tel, ct)]
            if line._words:
                line._words = tuple(scores)
            block.ocr.update(words=len(scores), mean_confidence=round(sum(s for _, s in scores) / len(scores), 2))
            added = len(mail) + len(tel)
        elif any(re.search(r"mailto:|TEL:", row.text) for vote in votes[:2] for row in vote.lines):
            pending.append(box)
        if above and all(any(re.search(r"https?://", row.text) for row in v.lines) for v in votes[2:]):
            pending.append(above)
        for area in pending:
            doc.unread.append(Unread(scope="part_line", reason="ocr_contact_link_unread", page=page,
                                     bbox=[v / scale for v in area], detail="Printed link target not confirmed"))
        return added, len(pending)
    return 0, 0
