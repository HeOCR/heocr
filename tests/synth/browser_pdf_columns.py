"""Generate invented RTL layout studies with actual desktop PDF producers.

The two cohorts are deterministic. Generate the closed cohort only after
freezing the reader. PDF images and office inputs belong in a scratch directory.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

FAMILIES = (
    "two", "three", "heading", "rule", "two", "list", "form", "invoice",
    "letter", "footnotes", "adjacent_table", "form", "two", "three", "table",
)
FONTS = ("David CLM", "Frank Ruehl CLM", "Arial", "Alef", "Heebo")
GAPS = (6, 8, 11, 15, 20, 28)
NAMES = (
    "מגדלור", "מרפסת", "מפרץ", "שמורה", "סמטה", "ספרייה", "חצר", "גלריה", "טיילת",
    "מדשאה", "תצפית", "מנחת", "חורשה", "אכסניה", "נחל", "שלוחה", "מערה", "סכר",
    "תחנה", "חניון", "נמל", "עמק", "מוזיאון", "ארכיון", "מטע", "כיכר",
)
SENTENCES = (
    "בשעות הבוקר אספו המדריכים מפות ויצאו בשביל שמתחיל מאחורי המבנה הישן ליד המדרגות.",
    "באותו שבוע ניסו השכנים לכתוב יחד הודעה בהירה על המסלול ועל תחנת האוטובוס הקרובה.",
    "בקצה הרחוב פגשו התלמידים את המורה והיא הציגה להם את הציורים שנשמרו בארגז העץ.",
    "אחרי הגשם נשארו חלונות פתוחים ומעליהם אפשר היה לראות את הגבעות ואת הים הרחוק.",
    "חברי הוועדה קראו את ההודעה בעיון והעבירו אותה לחברים שישבו מסביב לשולחן.",
    "בזמן ההפסקה חזרה הקבוצה לגינה והמתינה למדריך שאמור להגיע מהשער הדרומי.",
    "המשפחה סידרה את הניירות לפי הצבעים והניחה חבילה אחת על המדף הגבוה.",
    "המתנדבים החליטו לפתוח את המחסן לפני הערב כדי שיהיה קל לקבוע פגישה נוספת.",
    "כמה נוסעים חיכו בשקט ליד הספסל וקראו בעיתון המקומי בזמן שהאורות בכיכר נדלקו.",
    "בחלקו השני של המפגש נתנו לכל משתתף זמן לשאול שאלה ולהסביר מה רצה לשנות.",
    "הספרנית בדקה את הקטלוג ושמרה מקום פנוי לחוברות החדשות שהגיעו מן העיר.",
    "ליד השער סימנו אנשי הצוות את השבילים הנוחים יותר וכתבו הוראות קצרות לשכנים.",
)
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


@dataclass
class Block:
    text: str
    kind: str = "prose"
    cells: tuple[tuple[str, str], ...] = ()

    def truth(self):
        return [" ".join(row) for row in self.cells] if self.cells else [self.text]


@dataclass
class Case:
    id: str
    producer: str
    kind: str
    gap: int
    font: str
    points: int
    title: Block
    columns: list[list[Block]]
    tail: list[Block]

    def truth(self):
        blocks = [self.title, *(b for col in self.columns for b in col), *self.tail]
        return [text for b in blocks for text in b.truth()]


def specimen(split, index):
    seed = (817_000 if split == "open" else 982_000) + index
    rng = random.Random(seed)
    names = iter(rng.sample(NAMES, len(NAMES)))
    producer = "chrome" if index < 36 else "libreoffice"
    kind = FAMILIES[(index + (2 if split == "closed" else 0)) % len(FAMILIES)]
    gap = GAPS[rng.randrange(len(GAPS))]
    font = FONTS[index % len(FONTS)]
    points = rng.choice((10, 11, 12))
    title = Block("סקירה " + next(names), "heading")

    def paragraph(count):
        label = next(names)
        sentences = rng.sample(SENTENCES, count)
        if rng.random() < .62:
            sentences.insert(1, f"בפרק הבא מצוין המונח {rng.choice(('Delta', 'West Park', 'Atlas', 'Field Notes'))} בעברית לצד שנת {rng.randrange(1991, 2035)} ובהמשך מופיעות הערות.")
        return Block(" ".join([label, *sentences]))

    def rows(count, numeric, kind):
        return Block("", kind, tuple(
            ("פרטי בדיקה " + next(names), f"{rng.randrange(180, 9701)}" if numeric else
             "ממתינים למסמך נוסף " + next(names))
            for _ in range(count)
        ))

    tail = []
    if kind in {"form", "invoice", "table"}:
        columns = [[rows(8, kind == "invoice", "form" if kind == "form" else "table")]]
        tail = [paragraph(1)] if kind == "form" else []
    elif kind == "letter":
        columns = [[paragraph(n) for n in (2, 3, 2, 3)]]
        tail = [Block("בברכה צוות " + next(names))]
    else:
        n = 3 if kind == "three" else 2
        columns = [[paragraph(rng.choice((1, 2, 2, 3))) for _ in range(4)] for _ in range(n)]
        if kind == "heading":
            columns = [[Block("מדור " + next(names), "heading"), *col] for col in columns]
        if kind == "list":
            columns[-1].extend(Block(next(names) + " לרשימת הציוד", "list") for _ in range(4))
        if kind == "footnotes":
            columns[0].extend([Block("הערת שוליים " + next(names) + " נקראה בישיבה", "footnote"),
                               Block("הערת שוליים " + next(names) + " נשלחה לקוראים", "footnote")])
        if kind == "adjacent_table":
            columns[-1].append(rows(3, True, "table"))
        if kind in ("heading", "footnotes", "rule"):
            tail = [Block("סיכום " + next(names) + " לאחר תום הישיבה", "footnote")]
    return Case(f"{split}-{index:02d}", producer, kind, gap, font, points, title, columns, tail)


def html_doc(case):
    style = f"""
@page {{size: 188mm 272mm; margin: 14mm}}
html {{direction: rtl}}
body {{margin:0; font:{case.points}pt/1.25 '{case.font}', Arial}}
h1,h2 {{font-size: 13pt; margin:0 0 6pt}}
p {{margin:0; text-indent:4mm; text-align:justify}}
main {{display:flex; direction:rtl; gap:{case.gap}pt; position:relative}}
main>section {{flex:1 1 0; min-width:0}}
main.rule:after {{content:''; position:absolute; inset:0 auto 0 50%; border-left:.8pt solid}}
table {{width:100%; border-collapse:collapse; font-size:9pt; margin:6pt 0}}
td {{border:.5pt solid; padding:2pt 4pt}}
table.form td {{border:none; padding:3pt 7pt}}
p.footnote {{margin-top:6pt; text-indent:0; font-size:8pt}}
p.list {{text-indent:0}}
"""

    def render(b):
        if b.cells:
            rows = "".join("<tr>" + "".join(f"<td>{escape(t)}</td>" for t in row) + "</tr>" for row in b.cells)
            return f'<table class="{b.kind}">{rows}</table>'
        if b.kind == "heading":
            return f"<h2>{escape(b.text)}</h2>"
        return f'<p class="{b.kind}">{escape(b.text)}</p>'

    cols = "".join("<section>" + "".join(render(b) for b in col) + "</section>" for col in case.columns)
    css = ' class="rule"' if case.kind == "rule" else ""
    return (f'<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><style>{style}</style>'
            f'<h1>{escape(case.title.text)}</h1><main{css}>{cols}</main>'
            + "".join(render(b) for b in case.tail) + "</html>")


def docx_doc(case, path):
    font = escape(case.font)
    n = len(case.columns)
    page_width, margins = 10658, 794
    column_width = (page_width - 2 * margins - (n - 1) * case.gap * 20) // n

    def sections(count, separator=False):
        return ('<w:sectPr><w:type w:val="continuous"/>'
                f'<w:pgSz w:w="{page_width}" w:h="15420"/>'
                f'<w:pgMar w:top="{margins}" w:bottom="{margins}" w:left="{margins}" w:right="{margins}"/>'
                f'<w:cols w:num="{count}" w:space="{case.gap * 20}" w:sep="{int(separator)}"/>'
                '<w:bidi/></w:sectPr>')

    def paragraph(b, *, break_column=False, section="", cell=False):
        size = 13 if b.kind == "heading" else 8 if b.kind == "footnote" else case.points
        align = "both" if b.kind == "prose" and not cell else "right"
        indent = '<w:ind w:firstLine="175"/>' if align == "both" else ""
        cut = '<w:br w:type="column"/>' if break_column else ""
        return (f'<w:p><w:pPr><w:bidi/><w:jc w:val="{align}"/>'
                f'<w:spacing w:after="0" w:line="300" w:lineRule="auto"/>{indent}{section}</w:pPr>'
                f'<w:r><w:rPr><w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>'
                f'<w:sz w:val="{2*size}"/><w:szCs w:val="{2*size}"/><w:rtl/></w:rPr>'
                f'<w:t>{escape(b.text)}</w:t>{cut}</w:r></w:p>')

    def render(b, break_column=False):
        if not b.cells:
            return paragraph(b, break_column=break_column)
        half = column_width // 2
        borders = ('<w:tblBorders>' + "".join(f'<w:{name} w:val="single" w:sz="4"/>'
                   for name in ("top", "left", "bottom", "right", "insideH", "insideV")) + '</w:tblBorders>'
                   if b.kind != "form" else "")
        rows = "".join('<w:tr>' + "".join(
            f'<w:tc><w:tcPr><w:tcW w:w="{half}" w:type="dxa"/></w:tcPr>'
            + paragraph(Block(t), cell=True) + '</w:tc>' for t in row) + '</w:tr>' for row in b.cells)
        return (f'<w:tbl><w:tblPr><w:bidiVisual/><w:tblW w:w="{column_width}" w:type="dxa"/>{borders}'
                f'</w:tblPr><w:tblGrid><w:gridCol w:w="{half}"/><w:gridCol w:w="{half}"/></w:tblGrid>'
                f'{rows}</w:tbl>' + (paragraph(Block(""), break_column=True) if break_column else ""))

    body = paragraph(case.title)
    if n > 1:
        body += paragraph(Block(""), section=sections(1))
    for j, col in enumerate(case.columns):
        body += "".join(render(b, j + 1 < n and i + 1 == len(col)) for i, b in enumerate(col))
    if case.tail:
        if n > 1:
            body += paragraph(Block(""), section=sections(n, case.kind == "rule"))
        body += "".join(render(b) for b in case.tail)
    body += sections(1 if case.tail else n, case.kind == "rule" and not case.tail)
    xml = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="{W}"><w:body>{body}</w:body></w:document>'
    with ZipFile(path, "w") as out:
        out.writestr("word/document.xml", xml)
        out.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
        out.writestr("_rels/.rels", '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="id1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')


def run(command, timeout=45):
    subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=timeout)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("open", "closed"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=60)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--chrome", type=Path, required=True)
    p.add_argument("--soffice", type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "inputs"
    inputs.mkdir(exist_ok=True)
    cases = [specimen(a.split, i) for i in range(a.start, a.stop)]

    def chrome(case):
        file = inputs / (case.id + ".html")
        file.write_text(html_doc(case), encoding="utf-8")
        for attempt in range(2):
            with TemporaryDirectory(prefix="chrome-", dir=inputs) as profile:
                try:
                    run([str(a.chrome), "--headless", "--no-first-run", "--disable-background-networking",
                         f"--user-data-dir={profile}", "--no-pdf-header-footer",
                         f"--print-to-pdf={out / (case.id + '.pdf')}", file.as_uri()])
                    return
                except subprocess.TimeoutExpired:
                    if attempt:
                        raise

    for case in cases:
        if case.producer != "chrome":
            docx_doc(case, inputs / (case.id + ".docx"))
    chrome_cases = [case for case in cases if case.producer == "chrome"]
    if a.jobs == 1:
        for case in chrome_cases:
            chrome(case)
    else:
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(chrome, chrome_cases))
    lo = [str(inputs / (case.id + ".docx")) for case in cases if case.producer == "libreoffice"]
    if lo:
        run([str(a.soffice), f"-env:UserInstallation={(inputs / 'lo-profile').as_uri()}", "--headless",
             "--convert-to", "pdf:writer_pdf_Export", "--outdir", str(out), *lo], timeout=120)
    truth = []
    for case in cases:
        file = out / (case.id + ".pdf")
        if not file.is_file():
            raise ValueError(f"Producer did not print {case.id}")
        truth.append({**{k: getattr(case, k) for k in ("id", "producer", "kind", "gap", "font")}, "blocks": case.truth()})
    (out / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
