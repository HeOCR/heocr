"""Invented administrative letter geometry for offline OCR segmentation fixtures."""

from io import BytesIO

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord


def row(text, y, *, right=330, paragraph=("1", "1")):
    words = []
    for token in text.split():
        width = 7 * len(token)
        words.append(OcrWord(token, [right - width, y, right, y + 16], 98))
        right -= width + 6
    return line(words, paragraph)


def line(words, paragraph=("1", "1")):
    return OcrLine(" ".join(w.text for w in words),
                   [min(w.bbox[0] for w in words), min(w.bbox[1] for w in words),
                    max(w.bbox[2] for w in words), max(w.bbox[3] for w in words)],
                   [w.confidence for w in words], paragraph, words)


def draw_page(lines):
    image = Image.new("L", (380, 410), 255)
    ink = ImageDraw.Draw(image)
    for row in lines:
        for word in row.words:
            x0, y0, x1, y1 = word.bbox
            for x in range(x0, x1, 7):
                ink.rectangle((x, y0, min(x + 5, x1 - 1), y1 - 1), fill=0)
    return image


def letter():
    title = row("מחלקת ציוד", 30)
    subject = row("הזמנת חלפים", 54)
    stacked = line(title.words + subject.words)
    above = row("אישור מסירה למחסן", 112, right=225, paragraph=("1", "2"))
    # The supporting word ends beyond the seam between the broken signature fragments.
    left = row("אחראי ציוד", 138, right=153, paragraph=above.paragraph)
    right = row("בברכת צוות", 138, right=228, paragraph=above.paragraph)
    combined = line(right.words + left.words, above.paragraph)
    amount = row("ברגי גלם לבדיקה", 224, paragraph=("1", "3"))
    supplies = row("ניירת לאחסון", 261, paragraph=("1", "3"))
    raw = [stacked, above, left, right, amount, supplies]
    corrected = [title, subject, above, combined, amount, supplies]
    drafts = {amount.text: "ברגיגלם לבדיקה", supplies.text: "ניי רת לאחסון"}
    image = draw_page(raw)
    return image, raw, corrected, drafts


def thin_rule_rows():
    top = row("כמות מסגרת", 44)
    bottom = row("מידת אריזה", 70)
    merged = line(top.words + bottom.words)
    image = draw_page([merged])
    draw = ImageDraw.Draw(image)
    # One scan line of ink spans the two rows of an open-sided table.
    draw.line((245, 65, 347, 65), fill=0)
    return image, merged, [top, bottom]


def png(image):
    buf = BytesIO()
    image.save(buf, "PNG", dpi=(192, 192))
    return buf.getvalue()


def label_row(*, dots=((11, 4), (11, 10)), offset=0):
    """Two dots between a label and its value, outside both word boxes."""
    source = row("מדור אחסון: חלפים בלבד", 72)
    for word in source.words[2:]:
        x, y, r, b = word.bbox
        word.bbox = [x - 12, y + offset, r - 12, b + offset]
    source = line(source.words)
    image = draw_page([source])
    draw = ImageDraw.Draw(image)
    edge = source.words[2].bbox[2]
    for dx, dy in dots:
        draw.rectangle((edge + dx, 72 + dy, edge + dx + 2, 74 + dy), fill=0)
    return image, source


def letter_with_label():
    """Add labels with attached and freestanding colons to the segmentation fixture."""
    image, raw, corrected, drafts = letter()
    label_image, label = label_row()
    image.paste(label_image.crop((0, 72, image.width, 88)), (0, 72))
    raw.insert(1, label)
    corrected.insert(2, label)
    drafts[label.text] = label.text.replace(":", " :")
    stock_image, stock = numbered_label()
    image.paste(stock_image.crop((0, 302, image.width, 322)), (0, 302))
    raw.append(stock)
    corrected.append(stock)
    drafts[stock.text] = stock.text.replace(" :", ":")
    return image, raw, corrected, drafts


def numbered_label(*, before=8, after=8, dots=((0, 4), (0, 11)), value="73-802"):
    """An invented stock code with a separately printed RTL separator."""
    right, y = 300, 302
    x = right - before - 3
    end = x - after
    label = OcrWord("מלאי", [right, y, 342, y + 20], 96)
    mark = OcrWord(":", [x, y + 4, x + 3, y + 14], 93)
    code = OcrWord(value, [end - 66, y, end, y + 20], 94)
    source = line([label, mark, code])
    image = draw_page([line([label, code])])
    draw = ImageDraw.Draw(image)
    for dx, dy in dots:
        draw.rectangle((x + dx, y + dy, x + dx + 2, y + dy + 2), fill=0)
    return image, source


def run_in_heading(*, gap=9, bold=True, dots=(6, 19), smudge=False):
    """The last label word repeats at the start of the sentence in lighter type."""
    image = Image.new("L", (450, 80), 255)
    draw = ImageDraw.Draw(image)
    words = [OcrWord("סדר", [340, 15, 408, 45], 95),
             OcrWord("היום:", [216 - gap, 15, 324, 45], 94),
             OcrWord("היום", [100 - gap, 15, 200 - gap, 45], 98),
             OcrWord("נצא", [10, 15, 72, 45], 95)]
    for word in (words[0], words[-1]):
        draw.rectangle(word.bbox, outline=0, width=4)
    for x, weight in ((224, 6 if bold else 3), (100 - gap, 3)):
        for offset in range(0, 100, 25):
            draw.rectangle((x + offset, 15, x + offset + 21, 44), outline=0, width=weight)
    for y in dots:
        draw.rectangle((216 - gap, 15 + y, 223 - gap, 22 + y), fill=0)
    if smudge:
        draw.point((207 - gap, 30), fill=0)
    return image, line(words)


def duration_row(*, mark=(100, 31, 112, 34), unit="שעות"):
    """An isolated prefix and a short stroke within the following count box."""
    image = Image.new("L", (490, 72), 255)
    draw = ImageDraw.Draw(image)
    words = [OcrWord(text, [x, 10, right, 50], 95) for text, x, right in (
        ("נתאמן", 400, 475), ("8", 365, 386), ("שעות", 288, 348),
        ("ונאריך", 194, 268), ("ל", 130, 153), ("12", 58, 113), (unit, 2, 49))]
    for i, word in enumerate(words):
        if i != 5:
            draw.rectangle(word.bbox, outline=0, width=3)
    draw.rectangle((58, 10, 65, 49), fill=0)
    draw.rectangle((71, 10, 88, 49), outline=0, width=4)
    if mark:
        draw.rectangle(mark, fill=0)
    return image, line(words)
