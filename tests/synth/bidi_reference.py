"""Regenerate the invented reference lines with python-bidi 0.6.12 (development only)."""
import json
from pathlib import Path
from bidi.algorithm import get_display

subjects = ["שלום", "ספר חדש", "בדיקה", "בית קטן", "מכתב", "צבע כחול", "שדה", "ערך", "דוגמה", "כותרת", "עוד פריט", "נתון", "מועד", "מספר", "סכום", "תיאור", "אזור", "סימן", "תוצאה", "שָׁלוֹם"]
parts = ["alpha", "A12", "19", "03/12/2031", "1,250.75", "$42", "50%", "(19)", "[abc]", "{12}", '"hello"', "'test'", "pH (19)", "(pH 19)", "12-34", "אבג", "x + y", "(abc)", "(שלום)", "שֵׁם"]
rows = []
for subject in subjects:
    for part in parts:
        line = f"{subject} {part} סוף"
        rows.append([line, get_display(line, base_dir="R")])
Path(__file__).resolve().parents[1].joinpath('fixtures/bidi_reference.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
