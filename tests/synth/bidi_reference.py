"""Regenerate the invented bidi fixtures with python-bidi 0.6.12 and FriBidi 1.0.18.

Run `python -m tests.synth.bidi_reference` from the repository root. Neither
tool is needed to run the tests.
"""

import json
import subprocess
from pathlib import Path


SUBJECTS = (
    "שלום", "ספר חדש", "בדיקה", "בית קטן", "מכתב", "צבע כחול", "שדה", "ערך",
    "דוגמה", "כותרת", "עוד פריט", "נתון", "מועד", "מספר", "סכום", "תיאור",
    "אזור", "סימן", "תוצאה", "לוח",
)

BRACKET_FREE = (
    "{} סוף", "{} alpha סוף", 'בדקנו "hello" ליד {}', "today at {}",
    "{} A12 מזהה", "{} 03/12/2031 מועד", "{} 1,250.75 ₪ סך הכל", "שלמנו $42 על {}",
    "ב{} יש 50% הנחה", "{} 12-34 טווח", "{} משקל < 50 קילו", "Lab report for {}",
)

WITH_BRACKETS = (
    "{} pH (19) מעלות", "{} (12) גדול", "{} (p<0.05) מובהק", "{} (OECD) חדש",
    "{} 271 (CI: 36.8%, 32.6-41.2) נמדד", "{} Lab [A (12)] פריט",
    "{} A {X (19)} פריט", "{} pH ｢19｣ שָׁלוֹם",
)


# Code-point labels from the training transform. Keep both orders of the
# shva and dagesh on ב (the runtime must not normalize their order).
CTC_LABELS = (
    "דוגמה בְּלִי־רֹעַ חדש",
    "דוגמה בְּלִי־רֹעַ חדש",
    "א֖ב צִיוּן בְּ [12] שדה",
    "א֖ב צִיוּן בְּ [12] שדה",
    "הערה pH (19) לַחֲזֹר",
    "בספר (12) עֵץ ירוק",
    "בְּקִיר Lab [A (12)] תָּא",
    "נתון UTC 14/03/2032 כחול",
)


def visual_order(lines):
    """Use FriBidi for N0, mirroring and combining marks after their bases."""
    return subprocess.run(
        ["fribidi", "--rtl", "--nopad", "--nobreak", "--reordernsm"],
        input="\n".join(lines) + "\n", capture_output=True, encoding="utf-8", check=True,
    ).stdout.splitlines()


def invented_lines(templates):
    return [template.replace("{}", subject) for subject in SUBJECTS for template in templates]


def main():
    from bidi.algorithm import get_display

    plain = visual_order(invented_lines(BRACKET_FREE))
    logical = invented_lines(WITH_BRACKETS)
    targets = [(text, get_display(text, base_dir="R")) for text in CTC_LABELS]
    assert all(get_display(target, base_dir="R") == text for text, target in targets)
    rows = {
        "python_bidi": [(line, get_display(line, base_dir="R")) for line in plain],
        "bracket_round_trips": list(zip(logical, visual_order(logical), strict=True)),
        "ctc_round_trips": targets,
    }
    output = Path(__file__).resolve().parents[1] / "fixtures" / "bidi_reference.json"
    output.write_text(
        "{\n" + ",\n".join(
            f'  "{key}": [\n' + ",\n".join(
                "    " + json.dumps(pair, ensure_ascii=False) for pair in pairs
            ) + "\n  ]" for key, pairs in rows.items()
        ) + "\n}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
