"""A printed RTL list with a separate dot and digit beside a Hebrew line."""

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord


def list_page(*, dot=True, high=False, anchor="5.", offset=0, body="לצבוע", detached=False, width=720):
    image = Image.new("L", (width, 800), 255)
    draw = ImageDraw.Draw(image)
    rows = []
    for i, text in enumerate(("צבעים", "ארגז", body, "לטאטא", "מברשות", "צלחות")):
        y = 100 + 75 * i
        words = [OcrWord(text, [380, y, 580, y + 30], 94)]
        if i == 3 and anchor and not detached:
            words.insert(0, OcrWord(anchor, [615 + offset, y, 642 + offset, y + 30], 96))
        for word in words:
            draw.rectangle(word.bbox, outline=0, width=3)
        rows.append(OcrLine(" ".join(w.text for w in words), [380, y, words[0].bbox[2], y + 30],
                            [w.confidence for w in words], ("1", str(i)), words))
    # The detached 4 and its low stop. Only the surrounding words reached the page OCR.
    draw.line([(636, 250), (626, 269), (641, 269)], fill=0, width=3)
    draw.line([(636, 250), (636, 279)], fill=0, width=3)
    if dot:
        top = 251 if high else 275
        draw.rectangle((615, top, 619, top + 4), fill=0)
    if detached:
        draw.line([(640, 325), (626, 325), (626, 337), (640, 337), (640, 353), (626, 353)],
                  fill=0, width=3)
        draw.rectangle((615, 350, 619, 354), fill=0)
    return image, OcrResult(rows)
