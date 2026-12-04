"""Refresh word gaps and audit the official-layout reference PDFs by digest."""

from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from difflib import SequenceMatcher
from hashlib import file_digest
import json
from pathlib import Path
import re
import unicodedata

import pypdfium2 as pdfium


LIKELY_JOIN = re.compile(r"(?<=\d)[א-ת]|יושבראש")
REPEAT_WIDTH = 20
LEFT_NOTE_ORDER = "unreliable_left_note_order"


def repeated_fraction(text):
    letters = "".join(char for char in text if char.isalnum())
    windows = len(letters) - REPEAT_WIDTH + 1
    if windows <= 0:
        return 0.0
    distinct = len({letters[i:i + REPEAT_WIDTH] for i in range(windows)})
    return 1 - distinct / windows


def dense(text):
    letters, offsets = [], []
    for index, char in enumerate(text):
        for normal in unicodedata.normalize("NFKC", char):
            if not normal.isspace() and unicodedata.category(normal) != "Cf":
                letters.append(normal)
                offsets.append(index)
    return "".join(letters), offsets


def restore_gaps(reference, layer):
    """Use PDFium's glyph-derived whitespace only inside an exact matching run."""
    expected, source_offsets = dense(reference)
    observed, layer_offsets = dense(layer)
    matches = SequenceMatcher(None, expected, observed, autojunk=False).get_matching_blocks()
    insert = set()
    unsure = False
    for ref_at, layer_at, size in matches:
        for step in range(1, size):
            if not (expected[ref_at + step - 1].isalnum() and expected[ref_at + step].isalnum()):
                continue
            prev, following = source_offsets[ref_at + step - 1:ref_at + step + 1]
            if following <= prev or any(char.isspace() for char in reference[prev + 1:following]):
                continue
            a, b = layer_offsets[layer_at + step - 1:layer_at + step + 1]
            if not any(char.isspace() for char in layer[a + 1:b]):
                continue
            if size >= 8 and step >= 2 and size - step >= 2:
                insert.add(following)
            else:
                unsure = True
    result = "".join((" " if index in insert else "") + char for index, char in enumerate(reference))
    return result, len(insert), unsure or bool(LIKELY_JOIN.search(result))


def ocr_layer(page, text, metadata):
    """Identify a scan image backed by a generated text font or archive producer."""
    width, height = page.get_size()
    for image in page.get_objects(filter=(pdfium.raw.FPDF_PAGEOBJ_IMAGE,)):
        left, bottom, right, top = image.get_bounds()
        if (right - left) * (top - bottom) >= .75 * width * height:
            break
    else:
        return False

    buf = ctypes.create_string_buffer(256)
    count = text.count_chars()
    fonts = set()
    for index in range(0, count, max(1, count // 40)):
        size = pdfium.raw.FPDFText_GetFontInfo(text, index, buf, len(buf), None)
        if 0 < size <= len(buf):
            fonts.add(buf.value.decode(errors="replace").casefold())
    if any("glyphless" in font for font in fonts):
        return True
    creator = metadata.get("Creator", "").casefold()
    producer = metadata.get("Producer", "").casefold()
    return ("dpms system" in creator and "pdflib personalization server" in producer
            and any("timesnewromanpsmt" in font for font in fonts))


def audit_page(page, reference, metadata):
    text = page.get_textpage()
    try:
        stream = text.get_text_range()
        gold = " ".join(block["text"] for block in reference["blocks"])
        repeated = repeated_fraction(stream)
        # Repeated boilerplate occurs in both samples. The affected pages have
        # a long second stream whose fragments interleave in the annotated text.
        if repeated >= .35 and repeated - repeated_fraction(gold) >= .20:
            return None, 0

        flags = []
        if ocr_layer(page, text, metadata):
            flags.append("ocr_text_layer")
        inserted = 0
        unresolved = False
        height = reference["size"][1]
        blocks = []
        for block in reference["blocks"]:
            left, top, right, bottom = block["bbox"]
            layer = text.get_text_bounded(left, height - bottom, right, height - top)
            replacement, changes, unsure = restore_gaps(block["text"], layer)
            blocks.append({**block, "text": replacement})
            inserted += changes
            unresolved |= unsure
        if unresolved:
            flags.append("unresolved_word_gaps")
        result = {**reference, "blocks": blocks}
        if flags:
            result["text_quality"] = flags
        return result, inserted
    finally:
        text.close()


def verified_pdf(pdfs, source, split):
    path = pdfs / (source["id"] + ".pdf")
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != source["sha256"]:
            raise ValueError(f"A {split} source did not match its approved digest")
    return pdfium.PdfDocument(path)


def refresh(fixtures, pdfs, split):
    sources = json.loads((fixtures / f"{split}-sources.json").read_text())["documents"]
    truth = json.loads((fixtures / f"{split}-truth.json").read_text())
    refs = {page["id"]: page for page in truth["pages"]}
    results = {}
    excluded = []
    counts = Counter(input_pages=len(refs))
    for source in sources:
        with verified_pdf(pdfs, source, split) as document:
            metadata = document.get_metadata_dict(skip_empty=True)
            for ref in refs.values():
                if ref["document"] != source["id"]:
                    continue
                page = document[ref["page"] - 1]
                try:
                    result, gaps = audit_page(page, ref, metadata)
                finally:
                    page.close()
                if result is None:
                    excluded.append({"id": ref["id"], "reason": "interleaved_duplicate_text"})
                    counts["dropped_pages"] += 1
                    continue
                results[ref["id"]] = result
                counts["retained_pages"] += 1
                counts["inserted_spaces"] += gaps
                counts["pages_with_restored_spaces"] += bool(gaps)
                counts.update(result.get("text_quality", ()))
    if len(results) + len(excluded) != len(refs):
        raise ValueError(f"The {split} audit did not account for all reference pages")
    return {"pages": [results[key] for key in refs if key in results], "excluded": excluded}, counts


def left_note_evidence(page, reference):
    """Check where left-note letters sit relative to the annotated boxes."""
    width, height = page.get_size()
    text = page.get_textpage()
    try:
        glyphs = []
        for i in range(text.count_chars()):
            if not chr(pdfium.raw.FPDFText_GetUnicode(text, i)).isalnum():
                continue
            left, bottom, right, top = text.get_charbox(i)
            y = height - (bottom + top) / 2
            if .05 * height < y < .90 * height:
                glyphs.append((left, right, y))
    finally:
        text.close()

    # Find a left gutter in the occupied width. Page numbers and the running
    # imprint are below the body and can cross it.
    spans = []
    for left, right, _ in sorted(glyphs):
        if spans and left <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], right)
        else:
            spans.append([left, right])
    gaps = [(a, b) for (_, a), (b, _) in zip(spans, spans[1:]) if .12 * width < a < .33 * width and b - a >= 4]
    if len(gaps) != 1:
        return "uncertain_left_gutter"

    cut = sum(gaps[0]) / 2
    blocks = reference["blocks"]
    for block in blocks:
        left, top, right, bottom = block["bbox"]
        if left < cut < right:
            sides = {x1 < cut for x0, x1, y in glyphs if left <= (x0 + x1) / 2 <= right and top <= y <= bottom}
            if len(sides) == 2:
                return "fused_note_and_body"
    for i, block in enumerate(blocks):
        left, top, right, bottom = block["bbox"]
        if right < cut and bottom < .90 * height and any(
            other["bbox"][0] > cut and abs(other["bbox"][1] - top) <= 4 for other in blocks[i + 1:]
        ):
            return "left_note_before_body"
    return "uncertain_paragraph_attachment"


def audit_left_note_order(fixtures, pdfs, split):
    sources = json.loads((fixtures / f"{split}-sources.json").read_text())["documents"]
    truth = json.loads((fixtures / f"{split}-truth.json").read_text())
    pages = truth["pages"]
    targets = [page for page in pages if page["kind"] == "left-notes"]
    counts = Counter()
    for source in sources:
        source_pages = [page for page in targets if page["document"] == source["id"]]
        if not source_pages:
            continue
        with verified_pdf(pdfs, source, split) as document:
            for reference in source_pages:
                page = document[reference["page"] - 1]
                try:
                    counts[left_note_evidence(page, reference)] += 1
                finally:
                    page.close()
                flags = reference.setdefault("text_quality", [])
                if LEFT_NOTE_ORDER not in flags:
                    flags.append(LEFT_NOTE_ORDER)
    if sum(counts.values()) != len(targets):
        raise ValueError(f"The {split} audit did not account for all left-note pages")
    counts["order_ineligible"] = len(targets)
    counts["order_eligible"] = len(pages) - len(targets)
    return truth, counts


def write_truth(path, data):
    def json_text(value):
        return json.dumps(value, ensure_ascii=False)

    pages = []
    for page in data["pages"]:
        header = {key: value for key, value in page.items() if key not in ("reading_order", "blocks", "text_quality")}
        lines = ["  " + json_text(header)[:-1] + ","]
        lines.append('    "reading_order": ' + json_text(page["reading_order"]) + ",")
        if "text_quality" in page:
            lines.append('    "text_quality": ' + json_text(page["text_quality"]) + ",")
        lines += ['    "blocks":[', ",\n".join("      " + json_text(block) for block in page["blocks"]), "    ]", "  }"]
        pages.append("\n".join(lines))
    excluded = ",\n".join("  " + json_text(page) for page in data["excluded"])
    path.write_text('{"pages":[\n' + ",\n".join(pages) + '\n], "excluded":[\n' + excluded + "\n]}\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--pdfs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--left-note-order", action="store_true", help="Audit left notes on the retained pages")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    audit = audit_left_note_order if args.left_note_order else refresh
    for split in ("open", "closed"):
        data, counts = audit(args.fixtures, args.pdfs, split)
        write_truth(args.out / f"{split}-truth.json", data)
        print(json.dumps({"split": split, **counts}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
