"""Read the open corpus through heocr's CLI and audit its record and stderr."""
import argparse
import collections
import json
import os
import subprocess
import unicodedata
import zipfile
from xml.etree import ElementTree
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("heocr", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--corpus", type=Path, default=Path(__file__).resolve().parent,
                    help="folder containing fixtures/ and expectations.json")
parser.add_argument("--skip-images", action="store_true")
args = parser.parse_args()
root = args.corpus.resolve()
cases = json.loads((root / "expectations.json").read_text())
args.out.mkdir(parents=True, exist_ok=True)


def norm(s):
    s = unicodedata.normalize("NFKC", s)
    s = s.translate({ord(c): None for c in "\u200e\u200f\u202a\u202b\u202c\u2066\u2067\u2068\u2069"})
    return " ".join(s.replace("−", "-").split())


def btext(block):
    if block.get("cells"):
        return " ".join(cell["text"] for row in block["cells"] for cell in row)
    return " ".join(x for x in (block.get("label"), block.get("text")) if x)


def audit(case, record, stderr, code, actual_breaks=None):
    text = norm(" ".join(map(btext, record.get("blocks", []))))
    unread = [x["reason"] for x in record.get("unread", [])]
    status = record.get("document", {}).get("format")
    if "format_not_supported" in unread and case["file"].endswith(".eml"):
        return {"result": "unsupported", "problems": ["no MIME mail route"], "format": status, "warning": stderr.strip()}
    problems = []
    if code:
        problems.append(f"exit code {code}")
    for text_required in case["required"]:
        if norm(text_required) not in text:
            problems.append("missing text " + text_required)
    for text_forbidden in case["missing"]:
        if norm(text_forbidden) in text:
            problems.append("unexpected text " + text_forbidden)
    positions = [text.find(norm(t)) for t in case["order"]]
    if positions and (positions != sorted(positions) or min(positions) < 0):
        problems.append("wrong reading order or absent anchor")
    if case["pages"] is not None:
        pages = record.get("document", {}).get("page_count", len(record.get("pages", [])))
        if pages != case["pages"]:
            problems.append(f"{pages} pages or frames, expected {case['pages']}")
    if "page_breaks" in case and case["page_breaks"] != actual_breaks:
        problems.append(f"expected {case['page_breaks']} explicit page break in DOCX export, found {actual_breaks}")
    unread_incorrect = set(unread) & set(case.get("forbid_unread", []))
    for reason in sorted(unread_incorrect):
        problems.append("spurious unread notice " + reason)
    for flag in case["flags"]:
        if flag not in record.get("flags", []):
            problems.append("missing flag " + flag)
    for reason in case["unread"]:
        if reason not in unread or reason not in stderr:
            problems.append("missing unread notice " + reason)
    result = "check" if problems else ("pass with notice" if stderr else "pass")
    return dict(result=result, problems=problems, format=status, warning=stderr.strip(), text=text)


report = {}
for case in cases:
    file = case["file"]
    if args.skip_images and (file.startswith("image-") or file in {"word-07.docx", "slides-07.pptx"}):
        continue
    raw = args.out / (file + ".json")
    errors = args.out / (file + ".err")
    code_file = args.out / (file + ".status")
    if not code_file.exists():
        try:
            p = subprocess.run([args.heocr, root / "fixtures" / file, "-f", "json"],
                               capture_output=True, timeout=240,
                               env=dict(os.environ, OMP_NUM_THREADS="1", OMP_THREAD_LIMIT="1"))
            stdout, stderr, code = p.stdout, p.stderr, p.returncode
        except subprocess.TimeoutExpired as error:
            stdout, stderr, code = error.stdout or b"", b"Checker stopped the CLI after 240 seconds.\n", 124
        raw.write_bytes(stdout)
        errors.write_bytes(stderr)
        code_file.write_text(str(code))
    code = int(code_file.read_text())
    warning = errors.read_text()
    try:
        record = json.loads(raw.read_text()) if not code else {}
    except (UnicodeError, json.JSONDecodeError):
        record = {}
        code = 65
        warning += "CLI did not write a valid JSON record.\n"
    actual_breaks = None
    if "page_breaks" in case:
        exported = args.out / (file + ".roundtrip.docx")
        if not exported.exists():
            subprocess.run([args.heocr, root / "fixtures" / file, "-o", exported], check=True,
                           capture_output=True, timeout=60)
        w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        with zipfile.ZipFile(exported) as pkg:
            document = ElementTree.fromstring(pkg.read("word/document.xml"))
            actual_breaks = sum(b.get(w + "type") == "page" for b in document.iter(w + "br"))
    report[file] = audit(case, record, warning, code, actual_breaks)

(args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
counts = collections.Counter(r["result"] for r in report.values())
print(dict(counts))
for file, r in report.items():
    if r["result"] == "check":
        print(file, "; ".join(r["problems"]), "with warning" if r["warning"] else "without warning")
