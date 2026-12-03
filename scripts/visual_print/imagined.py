"""Invented Hebrew print for training and adversarial routing checks."""
from functools import lru_cache
import random

from PIL import Image, ImageDraw, ImageFont

WORDS = (
    "הודעה", "בקשה", "הפרטים", "העבודה", "הדוח", "תאריך", "מועד", "רשימה", "סדר",
    "הנוסח", "הקריאה", "הכותרת", "ארגז", "דלת", "רחוב", "דף", "ספר", "מים", "הגשר",
    "שקט", "שדה", "פרחים", "אביב", "השמים", "הגשם", "הדרך", "בית", "שלום", "שמחה",
    "ילד", "לילה", "בוקר", "ערב", "שיעור", "תפילה", "מסמך", "מחברת", "שאלות", "מראה",
    "תשובה", "לכתוב", "החדר", "הלוח", "הדפים", "כרך", "החלק", "לבחור", "המסגרת",
    "קבוע", "יום", "שלוש", "חשוב", "שינוי", "הערות", "פרק", "בצד", "קדימה", "סיום",
)
VOWELS = "ְִֵֶַָֹֻ"
MODERN = ("Arimo-wght.ttf","DavidLibre-Regular.ttf","FrankRuhlLibre-wght.ttf",
          "Heebo-wght.ttf","NotoSerifHebrew-wdth-wght.ttf","Assistant-wght.ttf",
          "NotoSansHebrew-wdth-wght.ttf","Cousine-Regular.ttf","BonaNova-Regular.ttf")
OLD = ("NotoRashiHebrew-wght.ttf","FrankRuhlLibre-wght.ttf","NotoSerifHebrew-wdth-wght.ttf",
       "DavidLibre-Regular.ttf","BonaNova-Regular.ttf")


@lru_cache(maxsize=160)
def font(root, name, size):
    return ImageFont.truetype(str(root / name), size, layout_engine=ImageFont.Layout.RAQM)


def sentence(rng, pointed=False, digits=False):
    words = rng.choices(WORDS,k=rng.randint(8,15))
    if pointed:
        words = ["".join(ch + (rng.choice(VOWELS) if rng.random() < .52 else "") for ch in w) for w in words]
    if digits:
        words[rng.randrange(len(words))] = rng.choice(("2028", "125.60", "12/04", "6021"))
    return " ".join(words)


def strip(root, kind, rng):
    """Three to five lines. Fonts and backgrounds overlap between classes."""
    size = rng.randint(42,58)
    face = rng.choice(OLD if kind == 2 else MODERN)
    ink = rng.randint(0,50)
    step = size + rng.randrange(10, 25)
    lines = rng.randint(3,5)
    paper = rng.choice(((246, 246, 246), (238, 215, 161), (223, 220, 210), (255, 255, 255)))
    image = Image.new("RGB", (1640, step * lines + 16), paper)
    draw = ImageDraw.Draw(image)
    stray = rng.randrange(lines) if kind == 0 and rng.random() < .26 else -1
    for i in range(lines):
        f = font(root,face,size)
        text = sentence(rng,pointed=kind == 1 or i == stray,digits=kind == 0 and rng.random() < .35)
        draw.text((1620-rng.randrange(45), 8 + step*i), text, font=f,
                  anchor="rt", direction="rtl", fill=(ink, ink, ink))
    # Trim the surrounding blank space only. Preserve the interline spacing.
    image = image.convert("L")
    content = image.point(lambda v: 255 if v < 160 else 0)
    box = content.getbbox()
    if box:
        l,t,r,b = box
        image = image.crop((max(0,l-5),max(0,t-4),min(image.width,r+5),min(image.height,b+4)))
    return image


def adversarial(root):
    """Ten pages in each case. All are invented and expected to stay ordinary."""
    for mode in ("one_pointed_line", "newspaper_poem", "prayer_card_beside_letter"):
        for index in range(10):
            rng = random.Random(f"print-kind-mixed:{mode}:{index}")
            image = Image.new("L",(1000,1320),rng.randint(236,254))
            draw = ImageDraw.Draw(image)
            face = MODERN[index % len(MODERN)]
            if mode=="one_pointed_line":
                for row in range(18):
                    draw.text((915,110+49*row),sentence(rng,pointed=row==index,digits=row%5==0),
                              font=font(root,face,23),anchor="rt",direction="rtl",fill=25)
            elif mode=="newspaper_poem":
                draw.text((930,65), "גיליון הבוקר", font=font(root,face,50),anchor="rt",direction="rtl",fill=10)
                for row in range(20):
                    for x in (475,940):
                        words=sentence(rng,pointed=x==475 and 5<=row<11).split()
                        draw.text((x,160+45*row)," ".join(words[:6]),font=font(root,face,21),
                                  anchor="rt",direction="rtl",fill=18)
            else:
                for row in range(17):
                    draw.text((955,125+52*row)," ".join(sentence(rng,digits=row%4==0).split()[:7]),
                              font=font(root,face,23),anchor="rt",direction="rtl",fill=18)
                draw.rectangle((35,420,422,841),outline=70,width=2)
                for row in range(8):
                    draw.text((385,457+43*row)," ".join(sentence(rng,pointed=True).split()[:5]),
                              font=font(root,"NotoSerifHebrew-wdth-wght.ttf",24),
                              anchor="rt",direction="rtl",fill=20)
            yield f"{mode}-{index:02d}",image
