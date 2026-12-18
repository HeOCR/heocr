"""Two OCR readings of a made-up Hebrew stanza. Coordinates in page points."""
from heocr.contract import Block, Line, Page

VERSE = (
    "בַּבֹּקֶר הַשֶּׁמֶשׁ עוֹלָה",
    "מֵעֵבֶר לָהָר הַגָּבוֹהַּ",
    "עַל גַּג מִתְעוֹרֵר חָתוּל",
    "הָרוּחַ נוֹשֶׁבֶת בַּחוּץ",
    "וְצִפּוֹר עָפָה בַּשָּׁמַיִם",
)


def block(lines, confidence):
    return Block("text", text="\n".join(row.text for row in lines), lines=lines, page=0, source="ocr", tool="synthetic",
                 bbox=[min(row.bbox[0] for row in lines), lines[0].bbox[1], max(row.bbox[2] for row in lines), lines[-1].bbox[3]],
                 flags=["ocr_unverified"], ocr={"mean_confidence": confidence, "status": "unverified", "words": 10})


def page(groups=((0,), (2, 4)), *, scale=1, centred=False):
    # Staggered indents and two gaps like the inset on Mapu p. 205. The
    # second gap is inside a paragraph, the first crosses paragraphs.
    def row(i, alternate):
        y = 145 + i * 16 + int(alternate)
        left = (74, 40, 70, 85, 50)[i]
        right = 250 - left if centred else (205, 182, 205, 205, 182)[i]
        return Line(VERSE[i], [v * scale for v in (left, y, right, y + 14)])

    ordinary = [block([row(i, False) for i in group], 95) for group in groups]
    pieces = [block([row(i, True) for i in range(len(VERSE))], 61)]
    n = sum(not c.isspace() for b in ordinary for c in b.text)
    record = Page(0, 280 * scale, 455 * scale, "scan", "ocr", coverage={"chars_ocr": n, "status": "partial"},
                  flags=["ocr_short_for_ink"])
    return ordinary, pieces, record
