"""Handwritten lines at default settings: a one-line image is read by the handwriting reader as well, and the surer
reading of the line is kept.

heocr reads every image with its print readers first, as before. An image is then looked at again when it is one line:

- it went through the line-crop route (read as one line); or
- the print readers read it as one line with less text than its ink holds (``ocr_short_for_ink``), and it is at least
  ``MIN_LINE_ASPECT`` times as wide as it is high; or
- the print readers found no text at all in an image at least ``NO_TEXT_LINE_ASPECT`` times as wide as it is high.

The handwriting reader (heocr-reader-handwriting v1.7, bundled) reads the whole image as one line, and the print line
reader (HeOCR's own reader of printed lines, the one the line-crop route uses) reads it as one line too. The surer
reading of the line wins (0.4.9):

- when the print line reader gives a reading, the handwriting reading is kept only when its confidence is higher
  (``PRINT_LINE_MARGIN``). Otherwise, when the page reading was weak, the print line reading replaces it when it is
  richer (more Hebrew words, or as many and more Hebrew letters);
- when the print line reader gives no reading (under its own minimum confidence), the handwriting reading is kept when
  it is richer than the page reading, or, when it is not, only when it is sure (``HANDWRITING_SURE``);
- a page reading with points on at least ``POINTED_SHARE`` of its letters is pointed print and is never replaced by
  the handwriting reader, which writes no points;
- a line-crop reading with no router score, or a score at least ``PRINT_SURE``, keeps its print reading. In the
  interval from ``WEAK_SCORE`` up to ``PRINT_SURE``, the handwriting reader must also meet
  ``SCORED_CROP_HANDWRITING_SURE``. A richer reading alone can come from splitting printed words in an unfamiliar
  typeface or language.

A handwriting reading never replaces the page's reading when the print readers found number boxes or a table with print in its
cells there, or when the image cannot hold handwriting (``writing_ink``). Where the image leaves that in doubt, the reading is kept and marked
(``UNSURE``). A refused reading leaves a warning unless print reads the line surely. So does a weaker handwriting reading of
an image that plainly holds handwriting (``writing_ink.YES``): the print reading stays there, but it is not to be trusted.
Whatever is replaced, a warning that the new reading does not answer stays in the document (``ANSWERED``).

An image in which the print readers found no text at all may hold several lines that textured or stained paper hid
from the page reader. When the lines show once the paper is flattened (``line_crop.line_bands``), each band is read as
one line instead of the whole image (0.4.10): the handwriting reader reads one line, so reading two as one loses one.
In each band the print line reader's reading is kept when it is at least as sure as the handwriting reader's.

Since 0.4.21 the handwriting reader is weighed on more lines (``LOOSE_LINE``, ``WEAK_COMPARE``). Those swaps are not made
when the line router finds the image plainly print, or when the handwriting reading holds less than ``KEPT_LETTERS`` of
the print reading's letters: old print on stained or noisy paper would lose its text.

A line the handwriting reader takes from print is checked once more with the reader before it (v1.2 of
heocr-reader-handwriting, a download): the same choice is made on v1.2's reading of the line, and when v1.2 would have left the line on
print, v1.7's text is kept and marked ``handwriting_line_unsure`` however sure v1.7 is (0.4.31). A band read by hand is
marked when v1.2 reads it less surely than print. Without v1.2 (offline, a time limit, a failed load) every line taken
to handwriting is marked and the document is flagged ``handwriting_check_unavailable``. The non-commercial reader has
no second opinion.

A page read as more than one line never goes to the handwriting reader. The limits were set on development lines only
(printed line panels of training scans, pointed and synthetic old print, lines of Rashi script, and handwritten lines of
training writers).

``extract(..., handwriting_lines=False)`` or ``heocr --no-handwriting-lines`` keeps the print reading in every case.
The experimental Kraken route (``handwriting=HandwritingConfig(...)``) is separate and is not changed by this.
"""

from __future__ import annotations

import re

from heocr.contract import Block, Line, Page, Unread, time_up
from heocr.ocr import line_router, writing_ink

WEAK_SCORE = 0.5  # the router's line score under which a line-crop reading counts as weak (the print line reading may replace it)
MIN_LINE_ASPECT = 1.0  # width over height: an image read as at most one line outside the line-crop route is looked at again only when this wide (DEV, 12-10)
NO_TEXT_LINE_ASPECT = 2.5  # ... and an image in which the print readers found no text at all only when this wide, as in 0.4.8.4
ALPHABET_SHA256 = "d00ffb524423761a8aebeccce8be07ecda30cedbfb198c4b89428ef2526f5668"
PRIORS_SHA256 = "56d466b04a7765ca1ed8503d80506bd7005897c5ff3b864524c42f971772812a"
CHECK_PRIORS_SHA256 = "8ad5e9c9c482fe7edb9a8108cc2ecca77cd888b895c7aa2223657d43a96e64b3"  # the decoder priors of v1.2, the second opinion
PRINT_LINE_MARGIN = 0.0  # the handwriting reading wins only when its confidence beats the print line reader's by more than this (DEV, 12-09)
HANDWRITING_SURE = 0.86  # when the print line reader gives no reading, a handwriting reading that is not richer is kept only this sure (DEV, 12-10)
PRINT_READ_SURE = 0.86  # a print line reading this sure needs no warning when the handwriting reading was refused
PRINT_SURE = 0.7  # the upper router limit for a handwriting override of a scored crop (DEV, 12-11)
SCORED_CROP_HANDWRITING_SURE = 0.86  # minimum handwriting confidence to override a non-weak, scored crop
POINTED_SHARE = 0.5  # a print reading with points on at least this share of its letters is pointed print, which the handwriting reader cannot write
LOOSE_LINE = True  # a line-shaped image is looked at again whatever the print read looks like (see ``_one_line``, ``_line_count``)
WEAK_COMPARE = True  # a weak print reading gives way to the handwriting reading unless the print line reader is surer
ROUTER = True  # the line router (ocr/line_router.py) names more handwritten lines; without its file it says nothing
LINE_SHAPED = 3.0  # width over height from which an image counts as line-shaped for the checks of ``LOOSE_LINE``
KEPT_LETTERS = 0.5  # a swap that only the wider checks (0.4.21) allow must keep this share of the print reading's letters
SAME_LINE_OVERLAP = 0.3  # print "lines" of a line-shaped image whose vertical ranges overlap by this share of the shorter one are one line
TOOL = "heocr-reader-handwriting v1.7"
ROW_HEIGHT = 0.6  # the rows between two rules of one ledger: at least this share of the tallest
TIGHT_ROW = 4 / 3  # a row this many times as high once the rules are painted over had been cut too tight
AUTO_LINE_ASPECT = 6.0  # require a horizontally cropped image before checking its full ink band
# What a new reading of the whole line answers. Every other warning of the print readers (a number in boxes, a tick box)
# stands: the new reading does not say what was there.
ANSWERED = frozenset({"ocr_found_no_text", "ocr_short_for_ink", "ocr_short_text_unread", "ocr_line_unread"})
DOUBTED = "The line may hold handwriting that was not read surely"
TEXT_UNSURE = 0.75  # a kept handwriting reading under this confidence is marked: it can be made up, or badly read
UNSURE = "handwriting_line_unsure"  # the text comes from the handwriting reader, but the image may hold no handwriting, or the reader is unsure of it
_LETTER = re.compile("[א-ת]")
_POINT = re.compile("[\u05b0-\u05bc\u05c1\u05c2\u05c7]")


def enabled(doc) -> bool:
    return bool(doc._handwriting_lines and doc._ocr_settings is not None)


def is_auto_line(image) -> bool:
    """Require a wide crop and one horizontal ink band, including an edge-line veto."""
    from heocr.ocr.line_crop import text_band

    return (image.width >= AUTO_LINE_ASPECT * image.height
            and text_band(image, allow_cut_neighbours=False) is not None)


def read_auto_line(doc, page: Page, image, scale: float) -> bool:
    """Read a detected line whole. Return False so ordinary OCR can handle a declined line."""
    decision = {"eligible": is_auto_line(image), "chosen": False}
    page.signals["handwriting_auto_line"] = decision
    if not decision["eligible"] or time_up(doc):
        return False
    text, confidence, status = _read_whole_line(doc, image)
    if status is not None:
        if status == "handwriting_reader_failed":
            page.flags.append(status)
        return False
    decision["chosen"] = True
    _replace(doc, page, page.index, len(doc.blocks), len(doc.unread), scale, text, confidence,
             _tool(doc), "heocr-reader-handwriting", "handwriting_reader")
    doc.pages.append(page)
    return True


def _reader(doc):
    """The document's handwriting reader, loaded once; None, with a document flag, when it cannot run here."""
    key = "_handwriting_lines_reader"
    if key not in doc.__dict__:
        reader = None
        if doc._handwriting_nc:
            try:
                from heocr.ocr.handwriting_nc import load, primary_pin

                reader, tool, pins = load(None if doc._handwriting_nc is True else doc._handwriting_nc,
                                          half_char_lm=doc._handwriting_nc_half_char_lm)
                doc.__dict__["_handwriting_lines_tool"] = tool
                doc.components[f"handwriting_reader:{tool}"] = primary_pin(pins)
                doc.components["handwriting_reader_licence"] = reader.licence
            except Exception:  # a missing download or a wrong file keeps the print reading
                reader = None
                doc.flags.append("handwriting_reader_unavailable")
            doc.__dict__[key] = reader
            return reader
        try:
            from heocr.models import HANDWRITING_READER, bundled_dir, locate
            from heocr.ocr.handwriting_reader import HandwritingLineReader

            model = locate(HANDWRITING_READER)
            data = bundled_dir()
            reader = HandwritingLineReader(
                model, data / "heocr_lines_handwriting.alphabet.json", data / "heocr_lines_handwriting.priors.json.gz",
                alphabet_sha256=ALPHABET_SHA256, priors_sha256=PRIORS_SHA256)
            doc.components[f"handwriting_reader:{HANDWRITING_READER.public_id}"] = f"sha256:{HANDWRITING_READER.sha256}"
        except Exception:  # a missing model, onnxruntime or numpy keeps the print reading
            doc.flags.append("handwriting_reader_unavailable")
        doc.__dict__[key] = reader
    return doc.__dict__[key]


def _taken(why, text, written, confidence, printed, print_only, fewer_lines) -> bool:
    """Whether a handwriting reading (``written``, ``confidence``) takes the line from the print reading ``text``, before
    the image and form checks. The surer reader of the line wins: the print line reader (``printed``) when it reads the
    line at least as surely, the handwriting reader otherwise. When the print line reader gives no reading at all (under
    its own minimum confidence), the handwriting reading is kept when it is richer than the print reading, or, when it is
    not, only when it is sure (``HANDWRITING_SURE``). A pointed print reading is never replaced: the handwriting reader
    writes no points."""
    words, letters = _measure(written)
    print_words, print_letters = _measure(text)
    if letters == 0 or _pointed(text):
        chosen = False
    elif printed is None:
        chosen = (words, letters) > (print_words, print_letters) or confidence >= HANDWRITING_SURE
    else:
        chosen = confidence > printed.confidence + PRINT_LINE_MARGIN
    if why["reason"] == "line_crop":
        chosen = (chosen and why.get("print_score", PRINT_SURE) < PRINT_SURE
                  and confidence >= SCORED_CROP_HANDWRITING_SURE)
    elif why["reason"] == "line_crop_weak" and WEAK_COMPARE and not print_only:
        # the router scores the print reading as weak: the handwriting reading is kept unless the print line reader reads
        # the line more surely; when that reader gives no reading, the handwriting reader reads a line it can read
        surer = letters > 0 and not _pointed(text) and (printed is None or confidence > printed.confidence + PRINT_LINE_MARGIN)
        chosen = chosen or (surer and letters >= KEPT_LETTERS * print_letters)
    elif why["reason"] in ("line_image_text", "line_image_router") or fewer_lines:
        chosen = chosen and letters >= KEPT_LETTERS * print_letters
    return chosen


def _second_reading(doc, image):
    """The reading (text, confidence) of the handwriting reader before v1.7 (v1.2, ``HANDWRITING_CHECK_READER``), or None
    when it cannot run here (not downloaded and no download allowed, or no network): the document then has the flag
    ``handwriting_check_unavailable``, and every line taken to handwriting is marked. Loaded once, the first time a line
    is taken to handwriting. The NC reader a user asks for has no second opinion (see the callers)."""
    key = "_handwriting_check_reader"
    if key not in doc.__dict__:
        reader = None
        try:
            from heocr.models import HANDWRITING_CHECK_READER, bundled_dir
            from heocr.ocr.crnn import _specialist_path
            from heocr.ocr.handwriting_reader import HandwritingLineReader

            data = bundled_dir()
            reader = HandwritingLineReader(
                _specialist_path(doc, HANDWRITING_CHECK_READER), data / "heocr_lines_handwriting.alphabet.json",
                data / "heocr_lines_handwriting_v1_2.priors.json.gz", model_sha256=HANDWRITING_CHECK_READER.sha256,
                alphabet_sha256=ALPHABET_SHA256, priors_sha256=CHECK_PRIORS_SHA256)
            doc.components[f"handwriting_check:{HANDWRITING_CHECK_READER.public_id}"] = f"sha256:{HANDWRITING_CHECK_READER.sha256}"
        except Exception:  # a missing download, onnxruntime or numpy: every line taken to handwriting is marked
            reader = None
        if reader is None and "handwriting_check_unavailable" not in doc.flags:
            doc.flags.append("handwriting_check_unavailable")
        doc.__dict__[key] = reader
    reader = doc.__dict__[key]
    if reader is None:
        return None
    try:
        return reader.read(image)
    except Exception:
        return None


def _tool(doc) -> str:
    """The name of the handwriting reader in the record: the bundled one, or the NC reader the user asked for."""
    return doc.__dict__.get("_handwriting_lines_tool", TOOL)


def _measure(text: str) -> tuple[int, int]:
    from heocr.ocr.routes import _HEBREW_WORD, _plain

    return len(_HEBREW_WORD.findall(_plain(text))), len(_LETTER.findall(text))


def _pointed(text: str) -> bool:
    letters = len(_LETTER.findall(text))
    return letters > 0 and len(_POINT.findall(text)) >= POINTED_SHARE * letters


def _still_unread(entries) -> list:
    """The warnings that a new reading of the line does not answer."""
    return [entry for entry in entries if entry.reason not in ANSWERED]


def _form(page: Page, blocks) -> bool:
    """The print readers found a printed form or table here: number boxes, or a grid with print in its cells. An empty
    grid is no such sign: a ledger or a form filled in by hand has one too, and the image itself decides there."""
    return bool(page.signals.get("ocr_digit_boxes")) or any(
        block.kind == "table" and block.text and block.text.strip() for block in blocks)


def _tell_unread(doc, page: Page, first_unread: int) -> None:
    """Report the line as unread: its handwriting reading was refused though the image can hold handwriting, or though it
    has ink for letters and print read nothing. The print reading that stays holds less. A warning that already says so
    is enough."""
    if any(entry.page == page.index and entry.reason in ANSWERED for entry in doc.unread[first_unread:]):
        return
    doc.unread.append(Unread(scope="line", reason="ocr_line_unread", page=page.index, bbox=[0.0, 0.0, page.width, page.height],
                             detail=DOUBTED))
    if "ocr_line_unread" not in page.flags:
        page.flags.append("ocr_line_unread")
    page.coverage.update(ocr_line_unread=page.coverage.get("ocr_line_unread", 0) + 1, status="partial")


def _mark_unsure(doc, page: Page, blocks, bbox) -> None:
    """Say that the handwriting reading in ``blocks`` was kept in doubt."""
    for block in blocks:
        block.flags.append(UNSURE)
    if UNSURE not in page.flags:
        page.flags.append(UNSURE)
    doc.unread.append(Unread(scope="line", reason=UNSURE, page=page.index, bbox=bbox,
                             detail="The text was read as handwriting, but the image may hold none, or the reader was not sure of it"))


def _one_line(doc, page: Page, text: str, lines: int, image, print_only: bool = False) -> dict | None:
    """Why this frame is one line to read again with the handwriting reader, or None when it is not one line.
    ``print_only``: the line router finds the image plainly print, so the wider checks of ``LOOSE_LINE`` do not apply."""
    if page.signals.get("ocr_line_crop"):
        route = doc.options.get("ocr", {}).get("model_route") or {}
        score = (route.get("scores") or {}).get(route.get("domain"))
        if not text.strip():
            return {"reason": "line_crop_no_text", "weak": True}
        weak = score is not None and score < WEAK_SCORE
        return {"reason": "line_crop_weak" if weak else "line_crop", "weak": weak,
                **({"print_score": score} if score is not None else {})}
    if not text.strip():
        if image.width >= NO_TEXT_LINE_ASPECT * image.height:
            return {"reason": "line_image_no_text", "weak": True}
        return None
    if lines <= 1 and image.width >= MIN_LINE_ASPECT * image.height:
        if "ocr_short_for_ink" in page.flags:
            return {"reason": "line_image", "weak": True}
        if LOOSE_LINE and not print_only and image.width >= LINE_SHAPED * image.height:
            # print readers read text that is not short for the ink: on a line-shaped image the handwriting reader is
            # still weighed against them (the surer reading wins; a pointed print reading is never replaced)
            return {"reason": "line_image_text", "weak": False}
    if ROUTER and image.width >= MIN_LINE_ASPECT * image.height and line_router.handwritten_line(image):
        return {"reason": "line_image_router", "weak": False}  # the router calls it one line of handwriting
    return None


def _line_count(blocks, scale: float, image) -> int:
    """The lines the print readers found, with those of a line-shaped image that sit on one another counted as one
    (a slanted or tall hand read as two stacked lines)."""
    boxes = [line.bbox for block in blocks for line in (block.lines or ()) if line.bbox]
    count = sum(len(block.lines or ()) or 1 for block in blocks)
    if not LOOSE_LINE or count < 2 or len(boxes) != count or image.width < LINE_SHAPED * image.height:
        return count
    spans = sorted((box[1], box[3]) for box in boxes)
    merged = 1
    top, bottom = spans[0]
    for upper, lower in spans[1:]:
        overlap = min(bottom, lower) - max(top, upper)
        if overlap < SAME_LINE_OVERLAP * min(bottom - top, lower - upper):
            merged += 1
            top, bottom = upper, lower
        else:
            top, bottom = min(top, upper), max(bottom, lower)
    return merged


def _print_line(doc, image):
    """The print line reader's reading of the whole image as one line, or None when it cannot read it here."""
    from PIL import ImageOps

    from heocr.ocr import crnn, routes
    from heocr.ocr.regions import paper_level

    reader = crnn.line_reader_for(doc, routes.model_for(routes.DEFAULT_DOMAIN))
    if reader is None:
        return None
    framed = ImageOps.expand(image, border=max(4, image.height // 8), fill=paper_level(image))
    try:
        reading = reader.read_many([framed], word_confidence=True)[0]
    except Exception:
        return None
    if reading is None or not reading.text.strip() or reading.confidence is None:
        return None
    return reading, reader.version


def _between_rules(image, bands):
    """``bands``, or the rows of a ledger where its rules stood in the way. Dark rules can pass for lines of their own:
    then the rows are what lies between them. They can also hide the paler ends of the rows: then a row found without
    them is taken when it holds all of a band found with them, so no line is ever cut in two. Rows that were all found
    well stay as they are."""
    from heocr.ocr.line_crop import line_bands

    def writing(rows):
        return [row for row in rows if row[1] > row[0]
                and writing_ink.letter_places(image.crop((0, row[0], image.width, row[1]))) >= writing_ink.MIN_LETTERS]

    found = writing(bands)
    if not found:
        gaps = [(upper[1], lower[0]) for upper, lower in zip(bands, bands[1:])]
        tallest = max(bottom - top for top, bottom in gaps)
        # rows are about as high as each other: a thin strip is the foot of a line that a rule runs through
        rows = writing([(top, bottom) for top, bottom in gaps if bottom - top >= ROW_HEIGHT * tallest])
        return rows if len(rows) >= 2 else bands
    plain = writing_ink.without_rules(image)
    rows = [] if plain is None else line_bands(plain)
    around = [next(((top, bottom) for top, bottom in rows if top <= band[0] and band[1] <= bottom), None) for band in found]
    if len(rows) < 2 or None in around:
        return bands
    tight = any(row[1] - row[0] >= TIGHT_ROW * (band[1] - band[0]) for band, row in zip(found, around))
    if not tight and len(rows) <= len(bands) and all(writing_ink.rows_can_be_handwriting(
            [image.crop((0, top, image.width, bottom)) for top, bottom in bands])):
        return bands  # every row was found well: other edges would only read some letters differently
    return rows


def _read_bands(doc, page, index, image, scale, first_block, first_unread, reader) -> bool:
    """Read a frame of several lines in which the print readers found no text band by band, and keep the readings.
    Return False, leaving the document as it was, when the paper shows fewer than two lines or no band reads."""
    from heocr.ocr.line_crop import line_bands

    bands = line_bands(image)
    if len(bands) >= 2:
        bands = _between_rules(image, bands)
    if len(bands) < 2:
        return False
    crops = [image.crop((0, top, image.width, bottom)) for top, bottom in bands]
    read = []
    for band in crops:
        try:
            read.append(reader.read(band) if reader is not None else ("", 0.0))
        except Exception:
            read.append(("", 0.0))
    # the router can waver on one row of a handwritten picture: such a row is judged with the others
    judged = writing_ink.judge_rows(crops, [confidence for _, confidence in read])
    readings, missed, doubted, unsure = [], [], [], []
    for (top, bottom), band, (written, confidence), can_be in zip(bands, crops, read, judged):
        printed = _print_line(doc, band)
        if _measure(written)[1] and can_be == writing_ink.NO:
            if printed is not None and printed[0].confidence < min(confidence, PRINT_READ_SURE):
                doubted.append((top, bottom))  # the weaker print reading stays, and the check can be wrong
            written, confidence = "", 0.0  # letters made up for a rule, a box or specks
        if printed is not None and (printed[0].confidence >= confidence or _measure(written)[1] == 0):
            readings.append((printed[0].text, printed[0].confidence, printed[1], "heocr-line-reader", "print_line_reader", top, bottom))
        elif _measure(written)[1] > 0:
            readings.append((written, confidence, _tool(doc), "heocr-reader-handwriting", "handwriting_reader", top, bottom))
            second = None if doc._handwriting_nc else _second_reading(doc, band)  # would v1.2 have taken the band too? (as in ``reconsider``)
            moved = not doc._handwriting_nc and (second is None or _measure(second[0])[1] == 0
                                                 or printed is not None and printed[0].confidence >= second[1])
            if can_be == writing_ink.MAYBE or confidence < TEXT_UNSURE or moved:
                unsure.append(len(readings) - 1)
        else:
            missed.append((top, bottom))
    page.signals["handwriting_lines"] = {"reason": "line_image_no_text", "bands": len(bands), "read": len(readings),
                                         "readers": [reading[4] for reading in readings],
                                         "chosen": any(reading[4] == "handwriting_reader" for reading in readings)}
    if not readings:
        return False
    del doc.blocks[first_block:]
    doc.unread[first_unread:] = _still_unread(doc.unread[first_unread:])
    for text, confidence, tool, engine, flag, top, bottom in readings:
        bbox = [0.0, top / scale, page.width, bottom / scale]
        doc.blocks.append(Block(
            kind="text", source="ocr", tool=tool, page=index, text=text, bbox=bbox, direction="rtl", lines=[Line(text, bbox)],
            ocr={"status": "unverified", "engine": engine, "lang": "heb", "dpi": round(scale * 72, 1),
                 "words": len(text.split()), "mean_confidence": round(100 * confidence, 2)},
            flags=["ocr_unverified", "ocr_line_bands", flag]))
    for top, bottom in missed:  # never silent: a band neither reader read
        doc.unread.append(Unread(scope="line", reason="ocr_found_no_text", page=index, bbox=[0.0, top / scale, page.width, bottom / scale],
                                 detail="a line of the image contains ink but neither line reader returned text"))
    for top, bottom in doubted:
        doc.unread.append(Unread(scope="line", reason="ocr_line_unread", page=index, bbox=[0.0, top / scale, page.width, bottom / scale],
                                 detail=DOUBTED))
    page.route = "ocr"
    page.flags[:] = [f for f in page.flags if f != "ocr_found_no_text"] + ["ocr_line_bands"] + sorted({reading[4] for reading in readings})
    page.coverage.update(chars_ocr=sum(len(reading[0]) for reading in readings), status="ocr")
    page.signals["ocr_engine"] = ",".join(sorted({reading[3] for reading in readings}))
    for i in unsure:
        _mark_unsure(doc, page, [doc.blocks[first_block + i]], doc.blocks[first_block + i].bbox)
    return True


def _replace(doc, page, index, first_block, first_unread, scale, text, confidence, tool, engine, flag):
    del doc.blocks[first_block:]
    doc.unread[first_unread:] = _still_unread(doc.unread[first_unread:])
    bbox = [0.0, 0.0, page.width, page.height]
    doc.blocks.append(Block(
        kind="text", source="ocr", tool=tool, page=index, text=text, bbox=bbox, direction="rtl",
        lines=[Line(text, bbox)],
        ocr={"status": "unverified", "engine": engine, "lang": "heb", "dpi": round(scale * 72, 1),
             "words": len(text.split()), "mean_confidence": round(100 * confidence, 2)},
        flags=["ocr_unverified", flag]))
    page.route = "ocr"
    page.flags[:] = [f for f in page.flags if f != "ocr_found_no_text"] + [flag]
    page.coverage.update(chars_ocr=len(text), status="ocr")
    page.signals["ocr_engine"] = engine


def _read_whole_line(doc, image):
    """Read the frame and return its text, confidence, and any failure reason."""
    reader = _reader(doc)
    if reader is None:
        return "", 0.0, "handwriting_reader_unavailable"
    try:
        text, confidence = reader.read(image)
    except Exception:  # Keep backend details out of the record.
        return "", 0.0, "handwriting_reader_failed"
    return text, confidence, None if text.strip() else "handwriting_reader_no_text"


def read_declared_line(doc, page: Page, image, scale: float) -> None:
    """Read the caller's single line without a print detector or confidence comparison."""
    doc.pages.append(page)
    text, confidence, status = _read_whole_line(doc, image)
    chosen = status is None
    page.signals["handwriting_lines"] = {"reason": "declared_nc_line", "chosen": chosen}
    if chosen:
        page.coverage["chars_read"] = 0
        _replace(doc, page, page.index, len(doc.blocks), len(doc.unread), scale, text, confidence,
                 _tool(doc), "heocr-reader-handwriting", "handwriting_reader")
    else:
        page.flags.append(status)
        page.coverage.update(chars_read=0, status="unread")
        doc.unread.append(Unread(scope="page", reason=status, page=page.index))


def reconsider(doc, index: int, image, scale: float, first_block: int, first_unread: int, first_page: int) -> None:
    """Look again at the frame just read (pages ``first_page:``) when it is one line that the print readers read
    badly or when it is a line crop, and keep a handwriting reading that passes the confidence and print guards.
    ``image`` is the frame in grey, as read."""
    if len(doc.pages) != first_page + 1 or time_up(doc):
        return
    page = doc.pages[first_page]
    blocks = [block for block in doc.blocks[first_block:] if block.text and block.text.strip()]
    text = " ".join(block.text for block in blocks)
    # Old print on stained or noisy paper scores as a weak print reading too. The checks of 0.4.21 weigh the handwriting
    # reader on many more lines, so they need a line that is not plainly print, and a reading that does not lose the text.
    print_only = ROUTER and image.width >= MIN_LINE_ASPECT * image.height and line_router.plainly_print(image)
    found = sum(len(block.lines or ()) or 1 for block in blocks)
    lines = found if print_only else _line_count(blocks, scale, image)
    why = _one_line(doc, page, text, lines, image, print_only)
    if why is None:
        return
    reader = _reader(doc)
    form = _form(page, doc.blocks[first_block:])
    if why["reason"] == "line_image_no_text" and not form and _read_bands(doc, page, index, image, scale, first_block, first_unread, reader):
        return
    if reader is None:
        return
    try:
        written, confidence = reader.read(image)
    except Exception:
        page.flags.append("handwriting_reader_failed")
        return
    words, letters = _measure(written)
    print_words, print_letters = _measure(text)
    printed = _print_line(doc, image)
    printed, printed_tool = printed if printed is not None else (None, None)
    chosen = _taken(why, text, written, confidence, printed, print_only, lines < found)
    weak = why.pop("weak")
    can_be = (writing_ink.judge(image, confidence, over_print=why["reason"] == "line_crop") if chosen else writing_ink.NO)
    print_sure = printed is not None and printed.confidence >= PRINT_READ_SURE and _measure(printed.text)[1] > 0
    # the print reading stays though neither reader is sure and the image plainly holds handwriting: say so
    doubted = (not chosen and not form and not print_only and not print_sure and letters > 0 and not _pointed(text)
               and why.get("print_score", 0.0) < PRINT_SURE and writing_ink.judge(image) == writing_ink.YES)
    if chosen and (form or can_be == writing_ink.NO):
        chosen = False  # a line reader finds letters in boxes, rules and specks too: the image must speak for writing
        why["veto"] = "form" if form else "no_writing"
        # the check can be wrong: say so, unless print reads the line surely
        doubted = not print_sure or form and can_be == writing_ink.YES
    page.signals["handwriting_lines"] = {**why, "words": words, "print_words": print_words, "letters": letters,
                                         "print_letters": print_letters, "confidence": round(confidence, 4),
                                         "chosen": chosen}
    if printed is not None:
        line_words, line_letters = _measure(printed.text)
        kept = (not chosen and not form and weak and line_letters > 0
                and (line_words, line_letters) > (print_words, print_letters))
        page.signals["print_line"] = {"words": line_words, "letters": line_letters,
                                      "confidence": round(printed.confidence, 4), "chosen": kept}
        if kept:
            _replace(doc, page, index, first_block, first_unread, scale, printed.text, printed.confidence,
                     printed_tool, "heocr-line-reader", "print_line_reader")
    if doubted:
        _tell_unread(doc, page, first_unread)
    if not chosen:
        return
    # v1.7 is surer than v1.2 on lines of either kind: a line that v1.2 would have left on print is marked, however sure
    # v1.7 and the router are, so that no printed line moves to handwriting without a word
    second = None if doc._handwriting_nc else _second_reading(doc, image)
    moved = not doc._handwriting_nc and (second is None or not _taken(why, text, *second, printed, print_only, lines < found))
    page.signals["handwriting_lines"]["second_opinion"] = None if second is None else round(second[1], 4)
    _replace(doc, page, index, first_block, first_unread, scale, written, confidence, _tool(doc), "heocr-reader-handwriting",
             "handwriting_reader")
    if can_be == writing_ink.MAYBE or confidence < TEXT_UNSURE or moved:
        _mark_unsure(doc, page, doc.blocks[first_block:], [0.0, 0.0, page.width, page.height])
