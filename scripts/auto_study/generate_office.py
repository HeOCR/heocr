"""Reproduce the 60 fictional-office calibration pages with the pinned hocrsyngen."""
import argparse
import hashlib, json
from pathlib import Path
from hocrsyngen.office_pages import (TextPool, build_page, governed_faces, render_page)

SEED = 864203
TEXT = (
    "יש לעדכן את הפרטים לפני הגשת הבקשה ולהחזיר את הטופס למדור הרישום",
    "הוועדה קבעה את סדר הבדיקות לפי רשימת הציוד והשעות הרשומות בתכנית",
    "הטבלה מציגה את הסכומים שאושרו ואת יתרת התשלום לתקופת הדיווח",
    "המכתב נשלח בעקבות הפנייה שקיבלה המחלקה בתחילת החודש",
    "יש לוודא שהמסמכים המצורפים מלאים ושהנתונים תואמים את סעיפי התקציב",
    "הדוח סוקר את השינויים בתהליך ומפרט את השלבים להשלמת העבודה",
    "בטופס שלהלן מפורטים המועדים לטיפול בהזמנה ולהעברת התשלום",
    "העדכון פורסם לאחר ישיבת הצוות ונוגע לכל יחידות השירות והמינהל",
)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path)
root = parser.parse_args().output
root.mkdir(parents=True, exist_ok=True)
out = root / 'synthetic'
out.mkdir(exist_ok=True)
faces = governed_faces()
pool = TextPool(dict(id=f'text{i}', unit_id='fictional-office', text=line) for i,line in enumerate(TEXT))
with (root/'synthetic-candidates.jsonl').open('w') as pages, (root/'synthetic-units.jsonl').open('w') as units:
    for i in range(60):
        doc_id = f'synthetic-{SEED}-{i:03d}'
        family = ('running_text', 'numbered', 'tables', 'front_matter')[i % 4]
        capture = ('clean', 'office_scan', 'photocopy')[i % 3]
        page, _ = build_page(pool, faces, doc_id, SEED, 'train', family)
        image, _, _ = render_page(page, faces, SEED, capture)
        image.thumbnail((1500, 1800))
        path = out/f'{doc_id}.png'
        image.save(path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        lines = [dict(id=str(j), text=line.text) for j,line in enumerate(page.lines)]
        units.write(json.dumps(dict(id=doc_id, source=dict(source_id=doc_id, synthetic='rendered'),
                                    pins=dict(source_image_sha256=sha), lines=lines), ensure_ascii=False)+'\n')
        pages.write(json.dumps(dict(id=doc_id, doc=doc_id, kind='modern-documents', source='synthetic',
                                    path=str(path), sha=sha, licence='CC0-1.0', family=family,
                                    half='A' if (i//4)%2==0 else 'B'))+'\n')
print('60 generated office pages')
