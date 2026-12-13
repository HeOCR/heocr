"""D5a: the installed package, not the source tree, reads every kind of input from its CLI.

Run from the repository root with the installed ``heocr`` (a wheel in a fresh venv):

    python scripts/package_smoke.py [--require-models]

The fixtures are the synthetic ones of the test suite (invented text only). The script checks:

- **the installed package is the one under test,** not ``src/``;
- **its declared dependencies** are exactly the core five and the five model companions, each at its pinned version;
- **its licence files** (LICENSE and NOTICE) ship with it;
- **the ``heocr`` entry point** reads a synthetic DOCX, PDF, HTML, XLSX and PPTX, and JSON output is a valid ``heocr_document.v1`` record;
- **every runtime dependency's licence** is on the allow-list;
- **the bundled model files** (the route recognizers, the photo detector, the flattener of photographed sheets and the line
  readers, heocr.models) are in their companion packages (heocr.models.COMPANIONS) and match their pins, nothing else
  of that kind rides along in heocr, and each file's licence and notice ship next to it. Without ``--require-models``
  the files may be absent (companions built without them, as in CI); with it, which the release build uses, all must
  be there, and a clean model cache must not stop them from being found.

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

CORE = {"defusedxml", "numpy", "onnxruntime", "pypdfium2", "pillow"}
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
    """The bundled files: pinned, in their companions, and found with an empty model cache. Returns a line for the summary."""
    import heocr
    from heocr import models

    folder = Path(heocr.__file__).resolve().parent / "models_data"
    bundled = [m for m in (*models.MODELS.values(), *models.other_files().values()) if m.bundled]
    from heocr.ocr.handwriting_lines import ALPHABET_SHA256, PRIORS_SHA256
    from heocr.ocr.ordernet import SHA256 as order_sha256
    from heocr.ocr.wayup import SHA256 as orient_sha256

    own = {"orient-v1.onnx": (orient_sha256, "NOTICE.orient-v1"), "order.onnx": (order_sha256, "NOTICE.order"),  # HeOCR's own files: in every install, not fetched
           "heocr_lines_handwriting.alphabet.json": (ALPHABET_SHA256, "NOTICE.heocr_lines_handwriting"),
           "heocr_lines_handwriting.priors.json.gz": (PRIORS_SHA256, "NOTICE.heocr_lines_handwriting")}
    for name, (sha256, notice) in own.items():
        path = folder / name
        if not path.is_file() or models.sha256_of(path) != sha256:
            fail(f"{name} is missing from the installed package or is not the pinned file")
        if not (folder / notice).is_file():
            fail(f"{notice} does not ship with the package")
    heocr_own = {f"{m.name}{m.suffix}" for m in bundled if m.package is None} | set(own)
    for stray in sorted(p.name for p in folder.iterdir() if p.suffix in (".traineddata", ".onnx", ".part") and p.name not in heocr_own):
        fail(f"{stray} is in models_data but is not a file of heocr's own")
    present = []
    homes = {}
    for package, companion in sorted(models.COMPANIONS.items()):
        try:
            installed = metadata.version(companion.name)
        except metadata.PackageNotFoundError:
            fail(f"{companion.name} is not installed")
        if installed != companion.version:
            fail(f"{companion.name} {installed} is installed; heocr requires {companion.version}")
        home = models.companion_dir(package)
        if home is None or not (home / "manifest.json").is_file():
            fail(f"{companion.name} has no manifest.json")
        for path in home.iterdir():
            if path.suffix in (".traineddata", ".onnx", ".part") and path.name not in {f"{m.name}{m.suffix}" for m in models.companion_models(package)}:
                fail(f"{path.name} is in {companion.name} but is not one of its files")
        homes[package] = home
    for model in bundled:
        home = homes.get(model.package, folder)
        for kind in ("LICENSE", "NOTICE"):
            if not (home / f"{kind}.{model.name}").is_file():
                fail(f"{kind}.{model.name} does not ship next to {model.name}")
        path = home / f"{model.name}{model.suffix}"
        if not path.is_file():
            if require:
                fail(f"{path.name} is not installed in {path.parent.name}")
            continue
        if path.stat().st_size != model.size or models.sha256_of(path) != model.sha256:
            fail(f"{path.name} is not the pinned file")
        present.append((model, home))
    with tempfile.TemporaryDirectory() as empty:
        os.environ["HEOCR_MODELS"] = empty  # nothing downloaded: the installed copy must be found
        for model, home in present:
            if models.locate(model).parent != home:
                fail(f"{model.name} was not found in {home.name} with an empty model cache")
        if require:  # the handwriting reader, from the installed files only, must load
            from types import SimpleNamespace

            from heocr.ocr.handwriting_lines import _reader

            doc = SimpleNamespace(flags=[], components={})
            if _reader(doc) is None:
                fail("the handwriting reader does not load from the installed packages")
    return (f"{len(present)} of {len(bundled)} model files in {len(homes)} companions, orient-v1.onnx, order.onnx, and the"
            " handwriting reader's alphabet and priors")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-models", action="store_true", help="fail unless all bundled model files are installed")
    args = parser.parse_args()
    import heocr

    location = Path(heocr.__file__).resolve()
    if ROOT / "src" in location.parents:
        fail(f"heocr was imported from the source tree ({location}), not from the installed package")
    dist = metadata.distribution("heocr")
    from heocr.models import COMPANIONS

    requirements = [r for r in dist.requires or [] if "extra ==" not in r]
    requires = {re.split(r"[ ;<>=!~\[]", r, maxsplit=1)[0].lower() for r in requirements}
    companions = {c.name for c in COMPANIONS.values()}
    if requires != CORE | companions:
        fail(f"declared dependencies {sorted(requires)} are not the core {sorted(CORE)} and the companions {sorted(companions)}")
    for companion in COMPANIONS.values():
        if f"{companion.name}=={companion.version}" not in requirements:
            fail(f"heocr does not pin {companion.name}=={companion.version}")
    files = {Path(str(f)).name for f in dist.files or []}
    for name in ("LICENSE", "NOTICE"):
        if name not in files:
            fail(f"{name} does not ship with the package")
    for name in sorted(CORE | companions):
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
