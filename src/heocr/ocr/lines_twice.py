"""Leave out a line of a scan whose words the line beside it has too.

Tesseract sometimes gives one printed line two boxes, in paragraphs of their own: one of the whole line, in which it lost some words,
and one of those words alone. That is right until a line reader reads both boxes: then the whole line has the words, and they stand in
the text twice."""

import re
from difflib import SequenceMatcher

_HEBREW = re.compile(r"[\u05d0-\u05ea]")
_OTHER = re.compile(r"\d+|[A-Za-z]+")
LEAST_LETTERS = 8  # fewer can stand in another line by chance
SAME_LETTERS = 0.8  # of the shorter line's, in the same order; on public scans, neighbours whose boxes overlap have up to 0.69
SAME_ROW = 0.8  # of the lower box's height; lines printed close together overlap by less
SAME_COLUMN = 0.8  # of the narrower box's width
TALLER = 1.8  # times the other's height: a taller box holds two rows, and a refrain can be the same in both


def _letters(line):
    return "".join(_HEBREW.findall(line.text))


def _same_place(a, b):
    height, width = (min(a[k + 2] - a[k], b[k + 2] - b[k]) for k in (1, 0))
    return (height > 0 and width > 0 and max(a[3] - a[1], b[3] - b[1]) <= TALLER * height
            and min(a[3], b[3]) - max(a[1], b[1]) >= SAME_ROW * height
            and min(a[2], b[2]) - max(a[0], b[0]) >= SAME_COLUMN * width)


def _holds(whole, part):
    """Whether ``whole`` has the letters of ``part`` together, a few of them read otherwise, and all its figures and Latin words."""
    if any(_OTHER.findall(part.text).count(word) > _OTHER.findall(whole.text).count(word) for word in _OTHER.findall(part.text)):
        return False
    a, b = _letters(whole), _letters(part)
    size = len(b) + 2
    return any(sum(m.size for m in SequenceMatcher(None, a[k:k + size], b, autojunk=False).get_matching_blocks())
               >= SAME_LETTERS * len(b) for k in range(max(1, len(a) - size + 1)))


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
