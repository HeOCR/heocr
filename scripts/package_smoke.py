"""D5a: the installed package, not the source tree, reads every kind of input from its CLI.

Run from the repository root with the installed ``heocr`` (a wheel in a fresh venv):

    python scripts/package_smoke.py [--require-models]

The fixtures are the synthetic ones of the test suite (invented text only). The script checks:

- **the installed package is the one under test,** not ``src/``;
- **its declared dependencies** are exactly the core six;
- **its licence files** (LICENSE and NOTICE) ship with it;
- **the ``heocr`` entry point** reads a synthetic DOCX, PDF, HTML, XLSX and PPTX, and JSON output is a valid ``heocr_document.v1`` record;
- **every runtime dependency's licence** is on the allow-list;
- **the bundled model files** (the default recognizer, the photo detector, the flattener of photographed sheets and the line reader, heocr.models) match their pins, nothing
  else of that kind rides along, and each file's licence and notice ship with the package. Without ``--require-models``
  the files may be absent (a build from the source tree has none); with it, which the release build uses,
  both must be there, and a clean model cache must not stop them from being found.

No OCR and no LibreOffice are needed. Exit code 0 means every check passed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # for tests.synth only; heocr itself must come from the installed package

CORE = {"defusedxml", "numpy", "onnxruntime", "pypdfium2", "pillow", "zxing-cpp"}
# Licences a runtime dependency may have (SPDX ids, or the name a package's metadata uses).
# Copyleft is never in the default install (decision 0020).
ALLOWED = re.compile(r"\b(MIT|MIT-CMU|BSD|BSD-2-Clause|BSD-3-Clause|Apache-2\.0|Apache Software License|PSF|PSFL|Python Software Foundation|HPND|ISC|Zlib)\b", re.I)


def fail(message: str) -> None:
    print(f"package smoke: FAIL: {message}")
    raise SystemExit(1)


def licence_of(dist) -> str:
    meta = dist.metadata
    return " ".join(
        [meta.get("License-Expression") or "", meta.get("License") or ""] + [c for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
    )


def check_models(require: bool) -> str:
    """The bundled files: pinned, alone, and found with an empty model cache. Returns a line for the summary."""
    import heocr
    from heocr import models

    folder = Path(heocr.__file__).resolve().parent / "models_data"
    bundled = [m for m in (*models.MODELS.values(), models.PHOTO_DETECTOR, models.SHEET_FLATTENER, models.LINE_READER, models.PRINT_LINE_READER, models.HANDWRITING_READER) if m.bundled]
    from heocr.ocr.handwriting_lines import ALPHABET_SHA256, PRIORS_SHA256
    from heocr.ocr.ordernet import SHA256 as order_sha256
    from heocr.ocr.wayup import SHA256 as orient_sha256
    from heocr.ocr.line_router import ROUTER_SHA256 as router_sha256
    from heocr.ocr.print_kind import SHA256 as print_kind_sha256
    from heocr.pdf.scantables import SHA256 as scan_tables_sha256

    own = {"orient-v1.onnx": (orient_sha256, "NOTICE.orient-v1"), "order.onnx": (order_sha256, "NOTICE.order"),  # HeOCR's own files: in every install, not fetched
           "scan_tables.onnx": (scan_tables_sha256, "NOTICE.scan_tables"),
           "heocr_print_kind.npz": (print_kind_sha256, "NOTICE.heocr_print_kind"),
           "heocr_line_router.onnx": (router_sha256, "NOTICE.heocr_line_router"),
           "heocr_lines_handwriting.alphabet.json": (ALPHABET_SHA256, "NOTICE.heocr_lines_handwriting"),
           "heocr_lines_handwriting.priors.json.gz": (PRIORS_SHA256, "NOTICE.heocr_lines_handwriting")}
    for name, (sha256, notice) in own.items():
        path = folder / name
        if not path.is_file() or models.sha256_of(path) != sha256:
            fail(f"{name} is missing from the installed package or is not the pinned file")
        if not (folder / notice).is_file():
            fail(f"{notice} does not ship with the package")
    names = {f"{m.name}{m.suffix}" for m in bundled} | set(own)
    for stray in sorted(p.name for p in folder.iterdir() if p.suffix in (".traineddata", ".onnx", ".part") and p.name not in names):
        fail(f"{stray} is in models_data but is not a bundled file")
    lattice = folder / "numeric_lattice.json"
    if require or lattice.exists():
        if not lattice.is_file() or models.sha256_of(lattice) != models.NUMERIC_LATTICE_SHA256:
            fail("numeric_lattice.json is missing or does not match the pin")
        if not (folder / "NOTICE.numeric_lattice").is_file():
            fail("NOTICE.numeric_lattice does not ship with the package")
        from heocr.pdf.numeric_lattice import bundled as load_lattice

        if load_lattice(allow_download=False) is None:
            fail("the numeric lattice classifier could not be loaded")
    present = []
    for model in bundled:
        for kind in ("LICENSE", "NOTICE"):
            if not (folder / f"{kind}.{model.name}").is_file():
                fail(f"{kind}.{model.name} does not ship with the package")
        path = folder / f"{model.name}{model.suffix}"
        if not path.is_file():
            if require:
                fail(f"{path.name} is not in the installed package")
            continue
        if path.stat().st_size != model.size or models.sha256_of(path) != model.sha256:
            fail(f"{path.name} is not the pinned file")
        present.append(model)
    with tempfile.TemporaryDirectory() as empty:
        os.environ["HEOCR_MODELS"] = empty  # nothing downloaded: the packaged copy must be found
        for model in present:
            if models.locate(model).parent != folder:
                fail(f"{model.name} was not found in the package with an empty model cache")
        if require:  # the handwriting reader, from the installed files only, must load
            from heocr.contract import Document
            from heocr.ocr.handwriting_lines import _reader

            doc = Document("0" * 64, 0, "png", "package_smoke")  # a real one: the reader reads its options
            if _reader(doc) is None:
                fail("the handwriting reader does not load from the installed package")
    return (f"{len(present) + lattice.is_file()} of {len(bundled) + 1} fetched model files, orient-v1.onnx, order.onnx, scan_tables.onnx, heocr_line_router.onnx, and the handwriting"
            " reader's alphabet and priors")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-models", action="store_true", help="fail unless all bundled model files are installed")
    args = parser.parse_args()
    import heocr

    location = Path(heocr.__file__).resolve()
    if ROOT / "src" in location.parents:
        fail(f"heocr was imported from the source tree ({location}), not from the installed package")
    dist = metadata.distribution("heocr")
    requires = {re.split(r"[ ;<>=!~\[]", r, maxsplit=1)[0].lower() for r in dist.requires or [] if "extra ==" not in r}
    if requires != CORE:
        fail(f"declared dependencies {sorted(requires)} are not the core {sorted(CORE)}")
    files = {Path(str(f)).name for f in dist.files or []}
    for name in ("LICENSE", "NOTICE"):
        if name not in files:
            fail(f"{name} does not ship with the package")
    for name in sorted(CORE):
        text = licence_of(metadata.distribution(name))
        if not ALLOWED.search(text) or re.search(r"\bGPL\b|General Public", text):
            fail(f"{name}'s licence is not on the allow-list: {text!r}")

    models_line = check_models(args.require_models)
    from tests.synth import html as H
    from tests.synth.docx import Docx, para, table
    from tests.synth.pdf import PdfPage, lines_block, make_pdf
    from tests.synth.pptx import Deck, Slide, shape
    from tests.synth.pptx import para as slide_para
    from tests.synth.xlsx import Sheet, Workbook, c, row

    fixtures = {
        "a.docx": (Docx(body=[para("שלום עולם"), table([["שם", "סכום"], ["עט", "5"]])]).build(), ["שלום עולם", "עט | 5"]),
        "b.pdf": (make_pdf([PdfPage(lines=lines_block(["המציע יגיש את הצעתו", "עד המועד הקבוע"]))]), ["המציע יגיש את הצעתו"]),
        "c.html": (H.nevo_like_flow(), ["חובת פרסום"]),
        "d.xlsx": (Workbook(sheets=[Sheet("גיליון", rows=[row(1, [c("A1", inline="שם"), c("B1", 5)])])]).build(), ["שם | 5"]),
        "e.pptx": (Deck(slides=[Slide([shape([slide_para("שקף ראשון")], (50, 50, 300, 40))])]).build(), ["שקף ראשון"]),
    }
    exe = shutil.which("heocr")
    if exe is None:
        fail("the heocr entry point is not on the PATH")
    with tempfile.TemporaryDirectory() as tmp:
        for name, (body, expected) in fixtures.items():
            path = Path(tmp) / name
            path.write_bytes(body)
            text = subprocess.run([exe, str(path), "--no-ocr", "-q"], capture_output=True, check=True).stdout.decode("utf-8")
            for piece in expected:
                if piece not in text:
                    fail(f"{name}: {piece!r} not in the CLI's text output")
            record = json.loads(subprocess.run([exe, str(path), "--no-ocr", "-q", "-f", "json"], capture_output=True, check=True).stdout.decode("utf-8"))
            errors = heocr.validate(record)
            if errors:
                fail(f"{name}: the JSON record is not valid: {errors[:3]}")
        schema = heocr.contract.json_schema()  # shipped as package data (D5b)
        if schema.get("title") != heocr.contract.SCHEMA_ID:
            fail(f"the shipped JSON Schema is {schema.get('title')!r}, not {heocr.contract.SCHEMA_ID!r}")
        version = subprocess.run([exe, "--version"], capture_output=True, check=True, text=True).stdout.strip()
        if version != f"heocr {dist.version}":
            fail(f"--version says {version!r}, the package is {dist.version}")
    print(f"package smoke: OK (heocr {dist.version} from {location.parent}; {len(fixtures)} formats; dependencies {sorted(requires)}; {models_line})")


if __name__ == "__main__":
    main()
