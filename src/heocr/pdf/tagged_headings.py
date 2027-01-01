"""Headings a PDF names itself, in its structure tags, as ``heading`` blocks.

A tagged PDF (Word and LibreOffice write one by default) marks each heading ``H1`` to ``H6``. The tag points at the
marked content on the page, and so at characters. This pass splits the text-layer block that holds the heading and
gives the heading its ``level``. No word changes: the plain-text view keeps the original blocks.

The size and weight of letters alone name no heading here: on real pages most bold or larger lines are none.
But authors also give a heading style to answers in a form, definitions and whole sentences, so a tag counts only where
the page bears it out:

- its characters fill whole lines, and nothing else stands on those lines (a run-in heading stays in its paragraph);
- these lines follow each other in one body block, at most ``_MAX_LINES`` of them: some files tag every paragraph as a heading;
- it holds a letter, at most ``_MAX_LETTERS`` letters and digits, and at most ``_LEAD`` if it ends as a sentence does
  (``_SENTENCE`` where it is numbered);
- nearly all of it stands out from the page's other text: larger, or bold or of another colour where that
  text is not. A sentence with only its first words in bold does not;
- a reader can see it: white letters on white paper name nothing;
- it is not a running header or footer: nearly the same text at the same height near the edge of several pages (of both
  pages, in a file of two), or tagged text in the outer margin of several pages, where the document's other text seldom
  reaches. One page alone shows no repeat, so its tag counts;
- it does not read as something else: a statement that ends in a full stop, a call with an exclamation mark in letters of
  about the text's size, a remark in brackets, a web address, a numbered caption, a line of a table of contents or a form's
  blank, a letter's address or greeting, a term defined in brackets ("hereinafter"), a deadline, a form's signature line or
  instruction, or words that lead in what follows ("as follows:");
- it stands where a heading does: no other text lies under it; other text follows it on the page, unless it is in the page's largest letters; it is not
  the last line of a paragraph that looks the same, nor one of three or more tags right under one another (a greeting);
- it is not the name of a public body on the first two pages, a date, or smaller print on a cover page;
- it is not the label of one field, with a drawn blank beside it;
- it is not a name that the file's style puts under every title, nor a section's name in a banner over larger titles, at one
  height on several pages.

A level is the tag's own, also where the levels skip one. An empty tag, or one whose text is not on the page, gives nothing.
"""

from collections import Counter, defaultdict
from contextlib import closing
import ctypes
from difflib import SequenceMatcher
import math
import re

from heocr.contract import Block, Document, Line, time_up
from heocr.pdf.document_roles import _split_safe
from heocr.pdf.frame import frame_of
from heocr.pdf.list_items import _build
from heocr.pdf.pdfium_lock import PDFIUM

_HEADING = re.compile(r"H([1-6]?)|Title")
_MAX_LINES = 3
_MAX_LETTERS = 120
_SENTENCE = 60  # a longer one that ends as a sentence does is a sentence
_LEAD = 40  # and one that ends in a colon leads in what follows, unless it has a number of its own
_LARGER = 1.1
_TITLE = 1.25  # times the size of most of the page's text: letters that a title may be in
_SHARE = .9  # of a heading's characters: a footnote sign in it may look otherwise
_MIN_BODY = 60  # characters of other text a page needs for a comparison
_FORCE_BOLD = 1 << 18  # font descriptor flag
_SEEN = 40  # grey levels, of 255 in one colour, between a letter and what is around it, at least
_SCALE = 2.0  # pixels per point of the page image that shows whether a heading can be seen
_MARGIN = .07  # of the page's height, at its top and bottom, where running headers and footers stand (real page-top headings: from .075)
_RUNNING = 3  # pages with tagged text there, at least
_EDGE = .1  # of the page's height: text repeated within it, at one height, is a running header or footer (``furniture.BAND``)
_LEVEL = 3.0  # points between the heights of one running header on two pages, at most
_ALIKE = .8  # of the characters, digits aside, that two pages' running headers share, at least
_STATEMENT = re.compile(r"[^.]\.[\"'\u05f4\u201d)\]]*\Z")
_CALL = re.compile(r"![\"'\u05f4\u201d)\]]*\Z")  # a call to the reader; a title in much larger letters may end so
_ASIDE = re.compile(r"[()][^()]*[()]")  # a remark in brackets, also where the file has them mirrored
_ADDRESS = re.compile(r"https?:|www\.|\w@\w")
_CAPTION = re.compile(r"(?:תרשים|לוח|טבלה|איור|תמונה|גרף|figure|fig\.|table|chart)\s+(?:מס['\u05f3]\s*)?[\d\ufffd]|(?:תרשים|טבלה|איור|תמונה|גרף|figure|table|chart)\s*:", re.I)
_LEADERS = re.compile(r"\.{4}|\u2026{2}|(?:[.\u00b7] ){4}|_{4}")  # a line of a table of contents, or a blank to fill in
_FORMULA = re.compile(r"(?:לכבוד|אל|א\.?ג\.?נ|ג\.?א\.?נ|(?:אדון|גברת|אדונים|לקוחות|תושבים) נכבד(?:ים|ה)?|שלום רב|בברכה|בברכה רבה|בכבוד רב|תודה|תודה רבה|dear sirs?|sincerely|regards)\W*", re.I)  # of a letter
_TO = re.compile(r"(?:לכבוד|dear|to)\W*", re.I)  # the line above an address
_DEFINES = re.compile(r"\W(?:להלן|hereinafter|hereafter)\W", re.I)  # a term defined in brackets: running text
_UNTIL = re.compile(r"\A(?!.*\d[./-]\d{1,2}[./-]\d{2,4}\W.*\d[./-]\d{1,2}[./-]).*(?<!\w)(?:עד|until|by)\W*(?:ל|יום|לתאריך|ליום)?\W*\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\W*\Z", re.I)  # a deadline, not a period
_SIGNED = re.compile(r"(?:ולראיה\W|(?:חתימה|חתימת ה?\w+|signature)\W*\Z|(?:חובה|יש|נא) (?:למלא|לצרף|לחתום|לסמן)\W)", re.I)  # a form's signature line or instruction
_FOLLOWS = re.compile(r"(?:כדלקמן|כדלהלן|כלהלן|להלן|הבא|הבאה|הבאים|הבאות)\W*[:;]\W*\Z")  # leads in what follows
_NAMED = re.compile(  # a public body, by how its name starts: on a cover or a letterhead it says whose document this is
    r"(?:מדינת ישראל|ה?משרד|ה?רשות|ה?מועצה (?:ה?מקומית|ה?אזורית|ה?דתית)|עיריית|ה?עירייה|ה?אוניברסיטה|אוניברסיטת|ה?מכללה|מכללת|ה?מוסד|"
    r"הביטוח הלאומי|בית ה?חולים|נציבות|הכנסת|מי?נהל|ה?אגף|ה?מחלקה|מחלקת|ה?חטיבה|חטיבת|ה?פקולטה|ה?עמותה|עמותת|קרן|ה?חברה|חברת|"
    r"בנק|מבקר המדינה|state of israel|ministry of|(?:the )?(?:municipality|university|department) of)(?!\w)", re.I)
_NAME = 60  # letters and digits of such a name, at most
_FRONT = 2  # the first pages, where such names stand by themselves
_COVER = 300  # letters and digits on a cover page, at most: only its largest letters are a title
_MONTH = ("ינואר|פברואר|מרץ|מרס|אפריל|מאי|יוני|יולי|אוגוסט|ספטמבר|אוקטובר|נובמבר|דצמבר|תשרי|ח?שוון|מרחשוון|כסלו|טבת|שבט|אדר|ניסן|אייר|סיו?ון|"
          "תמוז|אב|אלול|january|february|march|april|may|june|july|august|september|october|november|december")
_YEAR = r"ה?תש[א-ת]?[\"'\u05f3\u05f4\u201d][א-ת]?(?!\w)"
_DATE = re.compile(rf"(?=.*(?:(?<!\w)[בה]?(?:{_MONTH})(?!\w)|{_YEAR}))(?:\W|\d|[בה]?(?:{_MONTH})(?!\w)|{_YEAR}|(?<!\w)[א-ל][\"\u05f4]?[א-ט]?(?!\w))+", re.I)
_BLANK = 40.0  # points of a drawn line beside a label, at least: a blank to fill in
_AFTER = 20  # letters and digits of other text that follow a heading on its page, at least, unless it is the page's largest text
_NEXT = .8  # of the line's height: the gap to the line before it in the same paragraph, at most
_FULL = .4  # of the page's width: a line that a paragraph goes on from, at least
_STACK = 3  # tags one under another, of the same look or level: a greeting, a list, a logo
_BELOW = 3.0  # of the line's height: the gap between a title and what belongs to it, at most
_BANNER = .15  # of the page's height: a banner with a section's name
_MAX_ELEMENTS = 20000  # structure elements looked at on one page


def _type(raw, element) -> str:
    size = raw.FPDF_StructElement_GetType(element, None, 0)
    if not 2 <= size <= 128:
        return ""
    value = ctypes.create_string_buffer(size)
    raw.FPDF_StructElement_GetType(element, value, size)
    return value.raw.decode("utf-16-le", errors="replace").rstrip("\0")


def _content_ids(raw, element) -> set[int]:
    """The marked-content ids below one element."""
    ids: set[int] = set()
    stack = [element]
    left = _MAX_ELEMENTS
    while stack and left > 0:
        element = stack.pop()
        left -= 1
        ids.update(raw.FPDF_StructElement_GetMarkedContentIdAtIndex(element, i)
                   for i in range(max(0, raw.FPDF_StructElement_GetMarkedContentIdCount(element))))
        for i in range(max(0, raw.FPDF_StructElement_CountChildren(element))):
            if child := raw.FPDF_StructElement_GetChildAtIndex(element, i):
                stack.append(child)
            else:
                ids.add(raw.FPDF_StructElement_GetChildMarkedContentID(element, i))
    return {i for i in ids if i >= 0}


def _tags(raw, page) -> list[tuple[int, set[int]]]:
    """The page's heading tags: (level, marked-content ids)."""
    tree = raw.FPDF_StructTree_GetForPage(page.raw)
    if not tree:
        return []
    try:
        found = []
        stack = [raw.FPDF_StructTree_GetChildAtIndex(tree, i) for i in range(max(0, raw.FPDF_StructTree_CountChildren(tree)))]
        left = _MAX_ELEMENTS
        while stack:
            element = stack.pop()
            if not element:
                continue
            left -= 1
            if left < 0:
                return []
            if m := _HEADING.fullmatch(_type(raw, element)):
                if ids := _content_ids(raw, element):
                    found.append((int(m.group(1) or 1), ids))
                continue
            stack.extend(raw.FPDF_StructElement_GetChildAtIndex(element, i) for i in range(max(0, raw.FPDF_StructElement_CountChildren(element))))
        return found
    finally:
        raw.FPDF_StructTree_Close(tree)


def _look(raw, text, index: int) -> tuple[bool, float, tuple[int, ...]]:
    """How one character is drawn: (bold, size on the page, colour)."""
    name = ctypes.create_string_buffer(128)
    flags = ctypes.c_int()
    raw.FPDFText_GetFontInfo(text.raw, index, name, 128, flags)
    matrix = raw.FS_MATRIX()
    scale = math.hypot(matrix.c, matrix.d) if raw.FPDFText_GetMatrix(text.raw, index, matrix) else 1.0
    colour = tuple(ctypes.c_uint() for _ in range(4))
    known = raw.FPDFText_GetFillColor(text.raw, index, *colour)
    return (b"bold" in name.value.lower() or bool(flags.value & _FORCE_BOLD), raw.FPDFText_GetFontSize(text.raw, index) * scale,
            tuple(c.value for c in colour[:3]) if known else ())


def _other_colour(ink: tuple[int, ...], paint: tuple[int, ...]) -> bool:
    return len(ink) != len(paint) or any(abs(a - b) >= _SEEN for a, b in zip(ink, paint))


def _stands_out(looks: Counter, body: Counter) -> bool:
    """Whether nearly all characters of a heading are larger than the page's other text, or bold or of another colour where that is not."""
    if sum(body.values()) < _MIN_BODY:
        return True  # a title page
    size = Counter()
    bold = Counter()
    colour = Counter()
    for (heavy, points, paint), n in body.items():
        size[round(points, 1)] += n
        bold[heavy] += n
        colour[paint] += n
    usual, plain, paint = size.most_common(1)[0][0], not bold.most_common(1)[0][0], colour.most_common(1)[0][0]
    apart = sum(n for (heavy, points, ink), n in looks.items() if points >= _LARGER * usual or (heavy and plain) or _other_colour(ink, paint))
    return apart >= _SHARE * sum(looks.values())


def _heading_lines(raw, page, tags: list[tuple[int, set[int]]], lines: list[Line]) -> tuple[dict[int, tuple[int, int]], dict[int, list], dict[int, tuple]]:
    """``id(line)`` -> (tag number, level) for the lines that one heading tag fills, where all of the tag's lines are filled;
    each tag's character boxes; and ``id(line)`` -> how most of the line's characters are drawn."""
    owner = {content: number for number, (_, ids) in enumerate(tags) for content in ids}
    frame = frame_of(page)
    on_line: dict[int, set[int | None]] = defaultdict(set)
    lost: set[int] = set()  # tags with a character outside every line
    looks: dict[int | None, Counter] = defaultdict(Counter)
    boxes: dict[int, list] = defaultdict(list)
    drawn: dict[int, Counter] = defaultdict(Counter)
    with closing(page.get_textpage()) as text:
        left, right, bottom, top = (ctypes.c_double() for _ in range(4))
        for index in range(text.count_chars()):
            if chr(raw.FPDFText_GetUnicode(text.raw, index)).isspace():
                continue
            item = raw.FPDFText_GetTextObject(text.raw, index)
            number = owner.get(raw.FPDFPageObj_GetMarkedContentID(item)) if item else None
            look = _look(raw, text, index)
            looks[number][look] += 1
            if not raw.FPDFText_GetCharBox(text.raw, index, left, right, bottom, top) or left.value >= right.value:
                continue
            x0, y0, x1, y1 = frame.box(left.value, bottom.value, right.value, top.value)
            if number is not None:
                boxes[number].append((x0, y0, x1, y1))
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            line = next((ln for ln in lines if ln.bbox[0] - 1 <= x <= ln.bbox[2] + 1 and ln.bbox[1] <= y <= ln.bbox[3]), None)
            if line is not None:
                on_line[id(line)].add(number)
                drawn[id(line)][look] += 1
            elif number is not None:
                lost.add(number)
    everything = sum(looks.values(), Counter())
    for number in range(len(tags)):
        # Where most of the page is tagged as headings, the other headings belong to the text to compare with.
        other = looks[None] if 2 * sum(looks[None].values()) >= sum(everything.values()) else everything - looks[number]
        if not _stands_out(looks[number], other):
            lost.add(number)
    mixed = {number for owners in on_line.values() if len(owners) > 1 for number in owners}
    return {line: (number, tags[number][0]) for line, owners in on_line.items() if len(owners) == 1
            for number in owners if number is not None and number not in mixed and number not in lost}, boxes, {line: seen.most_common(1)[0][0] for line, seen in drawn.items()}


def _seen(image, boxes: list) -> bool:
    """Whether at least half of these characters differ from what is around them in the page's image."""
    seen = 0
    for x0, y0, x1, y1 in boxes:
        box = (max(0, math.floor(x0 * _SCALE)), max(0, math.floor(y0 * _SCALE)),
               min(image.width, math.ceil(x1 * _SCALE)), min(image.height, math.ceil(y1 * _SCALE)))
        if box[0] < box[2] and box[1] < box[3]:
            seen += max(high - low for low, high in image.crop(box).getextrema()) >= _SEEN
    return 2 * seen >= len(boxes)


def _blank_beside(image, line: Line) -> bool:
    """Whether a thin line is drawn beside this one, in its lower half: a form's blank. A table's border is below it."""
    x0, y0, x1, y1 = line.bbox
    rows = range(max(3, round((y0 + y1) / 2 * _SCALE)), min(image.height - 3, round(y1 * _SCALE)))
    reach = round(4 * _BLANK * _SCALE)
    left, right = max(0, round(x0 * _SCALE) - reach), min(image.width, round(x1 * _SCALE) + reach)
    if not rows or left >= right:
        return False
    gray = image.crop((left, rows[0] - 3, right, rows[-1] + 4)).convert("L")
    width, data = gray.width, gray.tobytes()
    inside = range(round(x0 * _SCALE) - left, round(x1 * _SCALE) - left)
    for y in range(3, gray.height - 3):
        run = 0
        for x in range(width):
            here = data[y * width + x] + _SEEN
            # Darker than what is just above and just below it: a line, not a coloured band.
            run = run + 1 if x not in inside and here <= data[(y - 3) * width + x] and here <= data[(y + 3) * width + x] else 0
            if run >= _BLANK * _SCALE:
                return True
    return False


def _repeated(doc: Document, found: dict[int, tuple], sizes: dict) -> set[tuple[int, int]]:
    """(page, tag) of the tagged text that stands, nearly the same, at one height near the edge of several pages."""
    near = []  # (page, tag or None, top, bottom, text) of each line near an edge
    for block in doc.blocks:
        if block.source != "text_layer" or block.page not in sizes:
            continue
        marks, whole = found[block.page][1:3] if block.page in found else ({}, set())
        for line in block.lines or []:
            text = re.sub(r"[\W\d_]+", "", line.text)
            if text and (line.bbox[3] <= _EDGE * sizes[block.page].height or line.bbox[1] >= (1 - _EDGE) * sizes[block.page].height):
                number = marks.get(id(line), (None,))[0]
                near.append((block.page, number if number in whole else None, line.bbox[1], line.bbox[3], text))
    least = min(_RUNNING, max(2, len(sizes)))
    out = set()
    for index, number, top, bottom, text in near:
        if number is None:
            continue
        # Both edges: the same word in smaller letters, such as a column's name, is another thing.
        pages = {other for other, _, y0, y1, words in near if other != index and abs(y0 - top) <= _LEVEL and abs(y1 - bottom) <= _LEVEL
                 and SequenceMatcher(None, text, words, autojunk=False).ratio() >= _ALIKE}
        if len(pages) + 1 >= least:
            out.add((index, number))
    return out


def _margin(line: Line, page) -> str | None:
    if page.width > page.height:
        return None  # a slide's title stands at its top edge
    if line.bbox[3] <= _MARGIN * page.height:
        return "top"
    return "bottom" if line.bbox[1] >= (1 - _MARGIN) * page.height else None


def _running(doc: Document, found: dict[int, tuple]) -> set[tuple[int, int]]:
    """(page, tag) of the tagged running headers and footers: text that repeats near an edge, and all tagged text in an outer
    margin that holds tagged text on several pages, and other body text on fewer."""
    sizes = {page.index: page for page in doc.pages}
    tagged: dict[str, set[tuple[int, int]]] = defaultdict(set)
    other: dict[str, set[int]] = defaultdict(set)
    marked = {line: (index, number) for index, (_, marks, whole, _) in found.items()
              for line, (number, _) in marks.items() if number in whole}
    for block in doc.blocks:
        if block.source != "text_layer" or block.role != "body" or block.page not in sizes:
            continue
        for line in block.lines or []:
            edge = _margin(line, sizes[block.page])
            if edge and id(line) in marked:
                tagged[edge].add(marked[id(line)])
            elif edge and sum(c.isalpha() for c in line.text) >= 3:  # not a page number
                other[edge].add(block.page)
    return _repeated(doc, found, sizes) | {tag for edge, tags in tagged.items() if len(pages := {index for index, _ in tags}) >= _RUNNING and len(pages) > len(other[edge])
            for tag in tags}


def _unlike(doc: Document, found: dict[int, tuple]) -> dict[tuple[int, int], str]:
    """(page, tag) -> why, for the tagged text that does not read as a heading, or does not stand where one stands."""
    sizes = {page.index: page for page in doc.pages}
    out: dict[tuple[int, int], str] = {}
    under: dict[tuple, list[tuple[tuple[int, int], bool]]] = defaultdict(list)  # a look -> its tags, and whether each is right under a larger line
    high: dict[tuple, list[tuple[tuple[int, int], float, bool]]] = defaultdict(list)  # a look -> its tags, their heights, and whether each can be a banner's
    for index, (_, marks, whole, looks) in found.items():
        items: list[tuple[Line | None, int | None]] = []  # the page's lines in order, with their tags; None for a table or a figure
        for block in doc.blocks:
            if block.page != index or block.role not in ("body", "textbox"):
                continue
            if block.kind in ("table", "figure") or not block.lines:
                items.append((None, None))
                continue
            items.extend((line, number if (number := marks.get(id(line), (None,))[0]) in whole else None) for line in block.lines)
        sized = [(looks[id(line)][1], line, owner) for line, owner in items if line is not None and id(line) in looks]
        largest = max((points for points, _, _ in sized), default=0)
        letters: Counter = Counter()
        for points, line, owner in sized:
            letters[round(points, 1)] += len(line.text) if owner is None else 0
        usual = letters.most_common(1)[0][0] if letters else 0
        front = index < _FRONT
        cover = (index == 0 and len(doc.pages) > 2 * _FRONT and all(line is not None for line, _ in items)
                 and sum(c.isalnum() for line, _ in items for c in line.text) <= _COVER)
        named, last_size = None, 0.0  # the name of a body that a line right under it may go on
        stack: list[tuple[int, int]] = []  # tags of one look or one level, each right under the one before
        last = None
        for number in dict.fromkeys(owner for _, owner in items if owner is not None):
            at = [i for i, (_, owner) in enumerate(items) if owner == number]
            lines = [items[i][0] for i in at]
            text = " ".join(line.text for line in lines).strip()
            look, level, key = looks[id(lines[0])], marks[id(lines[0])][1], (index, number)
            box = lines[0].bbox
            height = box[3] - box[1]
            before = items[at[0] - 1] if at[0] else (None, None)
            gap = box[1] - before[0].bbox[3] if before[0] is not None else math.inf
            if (_STATEMENT.search(text) or _ASIDE.fullmatch(text) or _ADDRESS.search(text) or _CAPTION.match(text)
                    or _LEADERS.search(text) or _FORMULA.fullmatch(text) or _FOLLOWS.search(text) or _DEFINES.search(text) or _UNTIL.search(text)
                    or _SIGNED.match(text)
                    or _CALL.search(text) and look[1] < _TITLE * usual):
                out[key] = "not a heading's words"
            # The lines right under "to:" are an address.
            start = at[0]
            while start and items[start - 1][0] is not None and -height < items[start][0].bbox[1] - items[start - 1][0].bbox[3] <= _NEXT * height:
                start -= 1
                if _TO.fullmatch(items[start][0].text.strip()):
                    out.setdefault(key, "address")
                    break
            if _DATE.fullmatch(text):
                out.setdefault(key, "date")
            size = sum(c.isalnum() for c in text)
            if front and size <= _NAME and (_NAMED.match(text) and ":" not in text
                                            or named and named == before[1] and len(text.split()) <= 3 and gap <= height and look[1] >= last_size / _LARGER):
                out.setdefault(key, "name of a body")
                named, last_size = number, look[1]
            else:
                named = None
            after = 0
            for line, owner in items[at[-1] + 1:]:
                after += _AFTER if line is None else 0 if owner is not None else sum(c.isalnum() for c in line.text)
            if after < _AFTER and look[1] < largest - .05:
                out.setdefault(key, "nothing after")
            close = (before[0] is not None and -height < gap <= _NEXT * height and before[0].bbox[1] < box[1]  # not side by side
                     and min(before[0].bbox[2], box[2]) > max(before[0].bbox[0], box[0]))
            same = close and gap >= -.5 * height and looks.get(id(before[0])) == look
            if same and before[1] is None and before[0].bbox[2] - before[0].bbox[0] >= _FULL * sizes[index].width:
                out.setdefault(key, "end of a paragraph")
            if any(owner != number and min(line.bbox[2], b[2]) - max(line.bbox[0], b[0]) > .5 * (b[2] - b[0])
                   and min(line.bbox[3], b[3]) - max(line.bbox[1], b[1]) > .5 * (b[3] - b[1])
                   for _, line, owner in sized for b in (ln.bbox for ln in lines)):
                out.setdefault(key, "over other text")
            stack = [*stack, key] if stack and before[1] == last and (same or close and marks[id(before[0])][1] == level) else [key]
            if len(stack) >= _STACK:
                out.update((k, "stack") for k in stack if k not in out)
            last = number
            title = before[0] is not None and looks.get(id(before[0]), (0, 0))[1] >= _LARGER * look[1] and 0 <= gap <= _BELOW * height
            under[level, look].append((key, title and not any(c.isdigit() for c in text)))
            below = max((points for points, line, _ in sized if line.bbox[1] >= box[3]), default=0)
            high[level, look[0], round(look[1], 1)].append((key, box[1], box[3] <= _BANNER * sizes[index].height and below >= _TITLE * look[1]))
        if cover:  # the title is what is largest once the name of the body is left out
            most = max((points for points, _, owner in sized if out.get((index, owner)) != "name of a body"), default=0)
            out.update(((index, owner), "small on a cover") for points, _, owner in sized
                       if owner is not None and (index, owner) not in out and points < most / _LARGER)
    for tags in under.values():
        if len(tags) > 1 and sum(title for _, title in tags) >= _SHARE * len(tags):
            out.update((key, "under a title") for key, title in tags if title and key not in out)
    for tags in high.values():
        banners = [(key, top) for key, top, larger in tags if larger]
        if len(banners) >= _SHARE * len(tags):
            for key, top in banners:
                if key not in out and len({page for (page, _), y in banners if abs(y - top) <= _LEVEL}) >= _RUNNING:
                    out[key] = "banner"
    return out


def _split(block: Block, marks: dict[int, tuple[int, int]], whole: set[int], *, flag: str = "pdf_tagged_heading") -> list[Block]:
    runs: list[tuple[tuple[int, int] | None, list[Line]]] = []
    for line in block.lines:
        mark = marks.get(id(line))
        if mark is not None and mark[0] not in whole:
            mark = None
        if runs and runs[-1][0] == mark:
            runs[-1][1].append(line)
        else:
            runs.append((mark, [line]))
    if all(mark is None for mark, _ in runs):
        return [block]
    out = [_build(block, lines, ["pdf_heading_split"]) if mark is None else
           _build(block, lines, [flag], kind="heading", level=mark[1]) for mark, lines in runs]
    # A block-level log has no line offsets: keep it once, on the first piece.
    out[0].checks = block.checks
    out[0].repairs = block.repairs
    return out


def _title(text: str) -> bool:
    letters = sum(c.isalnum() for c in text)
    return any(c.isalpha() for c in text) and letters <= (
        _MAX_LETTERS if not text.rstrip().endswith((".", ":", ";")) else _SENTENCE if text.lstrip()[:1].isdigit() else _LEAD)


def _whole(blocks: list[Block], marks: dict[int, tuple[int, int]]) -> set[int]:
    """The tags whose lines are one run of at most ``_MAX_LINES`` lines in one block, with a letter in it."""
    runs: dict[int, list[list[Line]]] = defaultdict(list)
    for block in blocks:
        previous = None
        for line in block.lines:
            number = marks.get(id(line), (None,))[0]
            if number is not None:
                if number != previous:
                    runs[number].append([])
                runs[number][-1].append(line)
            previous = number
    return {number for number, found in runs.items() if len(found) == 1 and len(found[0]) <= _MAX_LINES and _title(" ".join(line.text for line in found[0]))}


def mark(doc: Document, body: bytes) -> bool:
    """Make the lines under the PDF's own heading tags heading blocks. True if any block changed."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    if not callable(getattr(raw, "FPDFText_GetTextObject", None)) or not callable(getattr(raw, "FPDF_StructElement_GetChildMarkedContentID", None)):
        return False
    pages: dict[int, list[Block]] = defaultdict(list)
    for block in doc.blocks:
        if block.page is not None and block.source == "text_layer" and _split_safe(block):
            pages[block.page].append(block)
    if not pages or time_up(doc):
        return False
    found: dict[int, tuple] = {}
    try:
        with PDFIUM, closing(pdfium.PdfDocument(body)) as pdf:
            if not raw.FPDFCatalog_IsTagged(pdf.raw):
                return False
            for index, blocks in pages.items():
                if time_up(doc):
                    break
                try:
                    with closing(pdf[index]) as page:
                        tags = _tags(raw, page)
                        if not tags:
                            continue
                        marks, boxes, looks = _heading_lines(raw, page, tags, [line for b in blocks for line in b.lines])
                        if whole := _whole(blocks, marks):
                            image = page.render(scale=_SCALE, rotation=-page.get_rotation() % 360 if frame_of(page).sideways else 0).to_pil().convert("RGB")
                            fields = {marks[id(line)][0] for b in blocks for line in b.lines
                                      if id(line) in marks and line.text.rstrip().endswith(":") and _blank_beside(image, line)}
                            if whole := {number for number in whole if number not in fields and _seen(image, boxes[number])}:
                                found[index] = blocks, marks, whole, looks
                except pdfium.PdfiumError:
                    continue
    except pdfium.PdfiumError:
        pass
    running = _running(doc, found) | set(_unlike(doc, found))
    pieces: dict[int, list[Block]] = {}
    for index, (blocks, marks, whole, _) in found.items():
        whole = {number for number in whole if (index, number) not in running}
        pieces.update((id(b), _split(b, marks, whole)) for b in blocks)
    result = [piece for block in doc.blocks for piece in pieces.get(id(block), [block])]
    if [id(b) for b in result] == [id(b) for b in doc.blocks]:
        return False
    if doc._plain_blocks is None:
        doc._plain_blocks = tuple(doc.blocks)
    doc.blocks[:] = result
    return True
