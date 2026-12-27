"""Leave out a line of a scan whose words the line beside it has too.

Tesseract sometimes gives one printed line two boxes, in paragraphs of their own: one of the whole line, in which it lost some words,
and one of those words alone. That is right until a line reader reads both boxes: then the whole line has the words, and they stand in
the text twice."""

import re
import unicodedata
from difflib import SequenceMatcher

_HEBREW = re.compile(r"[\u05d0-\u05ea]")
_OTHER = re.compile(r"\d+|[A-Za-z]+")
LEAST_LETTERS = 8  # fewer can stand in another line by chance
SAME_LETTERS = 0.8  # of the shorter line's, in the same order; on public scans, neighbours whose boxes overlap have up to 0.69
SAME_ROW = 0.8  # of the lower box's height; lines printed close together overlap by less
SAME_COLUMN = 0.8  # of the narrower box's width
SAME_WORDS = 0.5  # of the width that the words' place in the longer line and the shorter line's box cover together: on public scans
# 998 of 1,000 parts of ordinary lines have more; a word printed again in the next column, under one box for both, has up to 0.43
TALLER = 1.8  # times the other's height: a taller box holds two rows, and a refrain can be the same in both


def _letters(line):
    return "".join(_HEBREW.findall(line.text))


def _same_place(a, b):
    height, width = (min(a[k + 2] - a[k], b[k + 2] - b[k]) for k in (1, 0))
    return (height > 0 and width > 0 and max(a[3] - a[1], b[3] - b[1]) <= TALLER * height
            and min(a[3], b[3]) - max(a[1], b[1]) >= SAME_ROW * height
            and min(a[2], b[2]) - max(a[0], b[0]) >= SAME_COLUMN * width)


def _spots(text):
    """Where each Hebrew letter of a line stands, counted in characters from its start, and the line's length. Vowel marks take no room."""
    spots, length = [], 0
    for char in text.strip():
        if unicodedata.combining(char):
            continue
        if _HEBREW.match(char):
            spots.append(length)
        length += 1
    return spots, length


def _holds(whole, part):
    """Whether ``whole`` has the letters of ``part`` together, a few of them read otherwise, about where ``part`` stands, and all its
    figures and Latin words. A line has no boxes for its words, so their place is taken from their share of its characters."""
    if any(_OTHER.findall(part.text).count(word) > _OTHER.findall(whole.text).count(word) for word in _OTHER.findall(part.text)):
        return False
    a, b = _letters(whole), _letters(part)
    (spots, length), (own, own_length) = _spots(whole.text), _spots(part.text)
    left, right = whole.bbox[0], whole.bbox[2]
    size = len(b) + 2
    for k in range(max(1, len(a) - size + 1)):
        same = [m for m in SequenceMatcher(None, a[k:k + size], b, autojunk=False).get_matching_blocks() if m.size]
        if sum(m.size for m in same) < SAME_LETTERS * len(b):
            continue
        # from the first letter of ``part`` to its last, and what it has before and after them
        first = max(0, spots[k + same[0].a] - own[same[0].b])
        last = min(length, spots[k + same[-1].a + same[-1].size - 1] + own_length - own[same[-1].b + same[-1].size - 1])
        x0, x1 = (right - (right - left) * at / length for at in (last, first))
        if min(x1, part.bbox[2]) - max(x0, part.bbox[0]) >= SAME_WORDS * (max(x1, part.bbox[2]) - min(x0, part.bbox[0])):
            return True
    return False


def drop(blocks):
    """Take such lines out of the text blocks; a block left without lines goes. Returns the blocks and the characters taken out."""
    lines = [(block, line) for block in blocks if block.kind == "text" and block.source == "ocr" for line in block.lines or ()
             if line.bbox and len(_letters(line)) >= LEAST_LETTERS]
    lines.sort(key=lambda entry: -len(_letters(entry[1])))  # of two alike, the one that stands first in the text stays
    stay, gone = [], {}
    for block, line in lines:
        if any(_same_place(line.bbox, other.bbox) and _holds(other, line) for other in stay):
            gone[id(line)] = sum(not c.isspace() for c in line.text)
        else:
            stay.append(line)
    if not gone:
        return blocks, 0
    kept = []
    for block in blocks:
        if any(id(line) in gone for line in block.lines or ()):
            block.lines = [line for line in block.lines if id(line) not in gone]
            block.text = "\n".join(line.text for line in block.lines)
            if not block.lines:
                continue
            block.bbox = [f(line.bbox[k] for line in block.lines) for k, f in enumerate((min, min, max, max))]
        kept.append(block)
    return kept, sum(gone.values())
