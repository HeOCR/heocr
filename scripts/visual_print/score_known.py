"""Compare three recognizer choices only on the locally aligned known DEV lines."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter
import unicodedata

from PIL import Image
from rapidfuzz.distance import Levenshtein

from heocr.ocr.routes import DEFAULT_DOMAIN, DOMAINS, model_for
from heocr.ocr.tesseract import OcrUnavailable, Tesseract


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def compare(rows, routed):
    pages = defaultdict(list)
    line_ids = set()
    for line in rows:
        if line["id"] in line_ids or not clean(line["reference"]):
            raise ValueError("known lines need a unique ID and nonempty reference")
        line_ids.add(line["id"])
        pages[line["page_id"]].append(line)

    engines = {}
    totals = defaultdict(Counter)
    unavailable = Counter()
    per_page = []

    for page, lines in sorted(pages.items()):
        choice, kind = routed[page]
        if choice not in DOMAINS:
            unavailable[kind] += 1
            continue
        crops = []
        try:
            for line in lines:
                path=Path(line["path"])
                with path.open("rb") as stream:
                    if file_digest(stream,"sha256").hexdigest()!=line["sha256"]:
                        raise ValueError("known line crop changed")
                with Image.open(path) as image:
                    crops.append(image.convert("L"))
            starts=perf_counter()
            readings={}
            for domain in (choice,DEFAULT_DOMAIN,kind):
                if domain not in readings:
                    if domain not in engines:
                        engines[domain]=Tesseract.find(model=model_for(domain))
                    readings[domain]=engines[domain].recognize_line_batch(crops,dpi=180)
                    if len(readings[domain]) != len(crops):
                        raise OcrUnavailable("incomplete line batch")
            seconds=perf_counter()-starts
        except (OcrUnavailable,OSError,ValueError):
            unavailable[kind] += 1
            continue
        expected=[clean(line["reference"]) for line in lines]
        row={"page_id":page,"kind":kind,"lines":len(lines),"reference_chars":sum(map(len,expected))}
        for label,domain in (("auto",choice),("default",DEFAULT_DOMAIN),("named",kind)):
            realized=[clean(" ".join(item.text for item in result.lines)) for result in readings[domain]]
            row[label]=sum(Levenshtein.distance(ref,text) for ref,text in zip(expected,realized))
        totals[kind].update({key:value for key,value in row.items() if isinstance(value,int)})
        totals[kind]["pages"]+=1
        totals[kind]["seconds"]+=seconds
        per_page.append(row)
    return {"categories":totals,"unavailable_pages":unavailable,"pages":per_page}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("decisions",type=Path,help="one half from study.py")
    p.add_argument("lines",type=Path,help="gate-cleared lines with id, page_id, image path, SHA-256 and reference")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    decisions=json.loads(args.decisions.read_bytes())
    routes={page:(doc["choice"],doc["expected"]) for doc in decisions["decisions"] for page in doc["pages"]}
    lines=[json.loads(line) for line in args.lines.open() if line.strip()]
    result=compare(lines,routes)
    result.update(classifier_sha256=decisions["classifier_sha256"],half=decisions["half"])
    args.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
