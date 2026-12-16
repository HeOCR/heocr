"""Fill heocr/models_data/ with the ten bundled files (D6), before a wheel is built.

The bundled files are the models flagged ``bundled`` in heocr.models: the four Tesseract recognizers of the routes
(heocr_modern_measured, the default; heocr_phist_measured, old print; heocr_literature; heocr_pointed), the photo
detector (ppocrv5_mobile_det.onnx), the flattener of photographed sheets (uvdoc_flat_int8.onnx), the line reader of scans (heocr_lines_modern.onnx),
the line reader of old, pointed and literary print (heocr_lines_print.onnx) and the handwriting line reader
(heocr_lines_handwriting.onnx) and the numeric lattice classifier (numeric_lattice.json).
Provide the latter via --from DIR or set HEOCR_NUMERIC_LATTICE_URL to its public HTTPS location.

    python scripts/fetch_models.py                      # from each file's pinned release URL
    python scripts/fetch_models.py --from DIR           # from versioned or legacy files in DIR
    python scripts/fetch_models.py --check-wheel WHEEL  # verify the built wheel without downloading
    python scripts/fetch_models.py --check-sdist TARBALL  # the same for the source distribution
    # Add --model heocr-tess-modern-v1.0 to stage or verify just one file.

Every file is checked against its pin in heocr.models (sha256 and size) before it is kept, and the
script fails when one differs; nothing unpinned is ever copied. The files are not committed to the
repository (they are git-ignored): the build fetches them.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request
from zipfile import BadZipFile, ZipFile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heocr.models import NUMERIC_LATTICE_SHA256, ReleasedModel  # noqa: E402
from heocr.models import HANDWRITING_READER, LINE_READER, MODELS, PHOTO_DETECTOR, PRINT_LINE_READER, SHEET_FLATTENER, internal_model_name  # noqa: E402
from heocr.ocr.handwriting_lines import ALPHABET_SHA256, PRIORS_SHA256  # noqa: E402
from heocr.ocr.ordernet import SHA256 as ORDER_SHA256  # noqa: E402
from heocr.ocr.wayup import SHA256 as ORIENT_SHA256  # noqa: E402
from heocr.pdf.scantables import SHA256 as SCAN_TABLES_SHA256  # noqa: E402

# HeOCR's own small files live in the repository and are in every install: they are not fetched, but they are checked.
# The handwriting reader's decoder files are among them: without them an installed reader cannot run (0.4.9 candidate,
# 2026-12-10: pyproject had lost their package-data lines, and only an install showed it).
ORIENT = "orient-v1.onnx"
OWN = {ORIENT: (ORIENT_SHA256, "NOTICE.orient-v1"), "order.onnx": (ORDER_SHA256, "NOTICE.order"),
       "scan_tables.onnx": (SCAN_TABLES_SHA256, "NOTICE.scan_tables"),
       "heocr_lines_handwriting.alphabet.json": (ALPHABET_SHA256, "NOTICE.heocr_lines_handwriting"),
       "heocr_lines_handwriting.priors.json.gz": (PRIORS_SHA256, "NOTICE.heocr_lines_handwriting")}

TARGET = ROOT / "src" / "heocr" / "models_data"


def bundled_models() -> dict:
    """The files the wheel holds, by name: the models flagged bundled, the photo detector, the flattener and the line readers."""
    lattice = ReleasedModel("numeric_lattice", NUMERIC_LATTICE_SHA256, 6252,
                            os.environ.get("HEOCR_NUMERIC_LATTICE_URL", ""), None,
                            "Apache-2.0", bundled=True, suffix=".json")
    return {m.name: m for m in (lattice, *MODELS.values(), PHOTO_DETECTOR, SHEET_FLATTENER, LINE_READER, PRINT_LINE_READER, HANDWRITING_READER) if m.bundled}


def _check(body: bytes, model) -> None:
    if len(body) != model.size or hashlib.sha256(body).hexdigest() != model.sha256:
        raise SystemExit(f"fetch_models: {model.name}{model.suffix} does not match the pinned hash and size")


def _only_the_bundled(names: list[str]) -> None:
    """Nothing but the bundled files may ride in models_data (a stale file left in the tree would)."""
    allowed = {f"{m.name}{m.suffix}" for m in bundled_models().values()} | set(OWN)
    for name in names:
        parts = name.split("/")
        if len(parts) >= 2 and parts[-2] == "models_data" and parts[-1].endswith((".traineddata", ".onnx", ".part")) \
                and parts[-1] not in allowed:
            raise SystemExit(f"fetch_models: {name} is not a bundled file")


def _check_orient(names: list[str], read) -> None:
    """The repository's own files are in the artifact once each, with their pinned hashes and their notices."""
    for model, (sha256, notice) in OWN.items():
        for member, check in ((model, lambda body, sha256=sha256: hashlib.sha256(body).hexdigest() == sha256),
                              (notice, lambda body: len(body) > 0)):
            found = [n for n in names if n.split("/")[-2:-1] == ["models_data"] and n.endswith("/" + member)]
            if len(found) != 1:
                raise SystemExit(f"fetch_models: expected exactly one models_data/{member}")
            if not check(read(found[0])):
                raise SystemExit(f"fetch_models: models_data/{member} is not the pinned file" if member == model
                                 else f"fetch_models: models_data/{member} is empty")


def _own_model_line() -> str:
    return "fetch_models: contains " + ", ".join(f"{name} (sha256 {sha256})" for name, (sha256, _) in OWN.items()) + " and their notices"


def _check_wheel(path: Path, models) -> None:
    with ZipFile(path) as wheel:
        _only_the_bundled(wheel.namelist())
        _check_orient(wheel.namelist(), wheel.read)
        for model in models:
            member = f"heocr/models_data/{model.name}{model.suffix}"
            if wheel.namelist().count(member) != 1:
                raise SystemExit(f"fetch_models: expected exactly one {member} in the wheel")
            _check(wheel.read(member), model)
            print(f"fetch_models: wheel contains pinned {model.name} (sha256 {model.sha256})")
        print(_own_model_line())


def _check_sdist(path: Path, models) -> None:
    with tarfile.open(path) as sdist:
        names = sdist.getnames()
        _only_the_bundled(names)
        _check_orient(names, lambda name: sdist.extractfile(name).read())
        for model in models:
            suffix = f"/src/heocr/models_data/{model.name}{model.suffix}"
            members = [name for name in names if name.endswith(suffix)]
            if len(members) != 1:
                raise SystemExit(f"fetch_models: expected exactly one models_data/{model.name}{model.suffix} in the sdist")
            stream = sdist.extractfile(members[0])
            if stream is None:
                raise SystemExit(f"fetch_models: {members[0]} is not a file")
            _check(stream.read(), model)
            print(f"fetch_models: sdist contains pinned {model.name} (sha256 {model.sha256})")
        print(_own_model_line())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--from", dest="source", type=Path, help="a folder holding the pinned .traineddata, .onnx and .json files")
    mode.add_argument("--check-wheel", type=Path, help="verify the pins of the bundled files in a built wheel")
    mode.add_argument("--check-sdist", type=Path, help="verify the pins of the bundled files in a source distribution")
    bundled = bundled_models()
    parser.add_argument("--model", type=internal_model_name, choices=tuple(bundled), action="append",
                        help="select files by model ID, default all bundled files")
    args = parser.parse_args(argv)
    models = [bundled[name] for name in (args.model or bundled)]
    if args.check_wheel is not None:
        try:
            _check_wheel(args.check_wheel, models)
        except (OSError, BadZipFile) as exc:
            parser.error(f"cannot read wheel: {exc}")
        return 0
    if args.check_sdist is not None:
        try:
            _check_sdist(args.check_sdist, models)
        except (OSError, tarfile.TarError) as exc:
            parser.error(f"cannot read sdist: {exc}")
        return 0
    if not args.source and any(m.name == "numeric_lattice" and not m.url.startswith("https://") for m in models):
        parser.error("set HEOCR_NUMERIC_LATTICE_URL to the approved HTTPS asset or supply --from DIR")
    TARGET.mkdir(exist_ok=True)
    for model in models:
        target = TARGET / f"{model.name}{model.suffix}"
        part = target.with_name(target.name + ".part")
        if args.source:
            versioned = args.source / f"{model.public_id}{model.suffix}"
            shutil.copyfile(versioned if versioned.is_file() else args.source / target.name, part)
        else:
            with urllib.request.urlopen(model.url, timeout=120) as response, part.open("wb") as out:  # noqa: S310 (pinned https URL)
                shutil.copyfileobj(response, out)
        try:
            _check(part.read_bytes(), model)
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)
        print(f"fetch_models: {model.name}{model.suffix} ({model.size} bytes, sha256 {model.sha256[:12]}) ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
