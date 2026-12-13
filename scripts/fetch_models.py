"""Stage the bundled model files, before the wheels are built: into the companion packages (since 0.4.15), or heocr/models_data/.

The bundled files are the models flagged ``bundled`` in heocr.models: the four Tesseract recognizers of the routes
(heocr_modern_measured, the default; heocr_phist_measured, old print; heocr_literature; heocr_pointed), the photo
detector (ppocrv5_mobile_det.onnx), the flattener of photographed sheets (uvdoc_flat_int8.onnx) and the line readers of
scans, of old print, of pointed print and of handwriting. Each lives in the companion package named by its ``package``
(heocr.models.COMPANIONS: heocr-models-modern, -print, -pointed, -photo and -handwriting); the script stages it in
``companions/<package>/src/<package>/`` with its licence, notice and credits (from heocr/models_data/) and the
package's ``manifest.json``. heocr requires each companion at its exact version, so ``pip install heocr`` installs them.

    python scripts/fetch_models.py                      # from each file's pinned release URL
    python scripts/fetch_models.py --from DIR           # from versioned or legacy files in DIR
    python scripts/fetch_models.py --notices-only       # licences and manifests only (a CI build without the models)
    python scripts/fetch_models.py --check-wheel WHEEL  # verify a built wheel (heocr or a companion) without downloading
    python scripts/fetch_models.py --check-sdist TARBALL  # the same for a source distribution
    # Add --model heocr-tess-modern-v1.0 to stage just one file.

Every file is checked against its pin in heocr.models (sha256 and size) before it is kept, and the
script fails when one differs; nothing unpinned is ever copied. The files are not committed to the
repository (they are git-ignored): the build fetches them. A companion's check needs every one of its files, its
licences and its manifest; heocr's own wheel must hold none of the companions' files.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import urllib.request
from zipfile import BadZipFile, ZipFile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import json  # noqa: E402

from heocr.models import (COMPANIONS, HANDWRITING_READER, LINE_READER, MODELS, PHOTO_DETECTOR, POINTED_LINE_READER,  # noqa: E402
                          PRINT_LINE_READER, SHEET_FLATTENER, internal_model_name)
from heocr.ocr.handwriting_lines import ALPHABET_SHA256, PRIORS_SHA256  # noqa: E402
from heocr.ocr.ordernet import SHA256 as ORDER_SHA256  # noqa: E402
from heocr.ocr.wayup import SHA256 as ORIENT_SHA256  # noqa: E402

# HeOCR's own small files live in the repository and are in every install: they are not fetched, but they are checked.
# The handwriting reader's decoder files are among them: without them an installed reader cannot run (0.4.9 candidate,
# 2026-12-10: pyproject had lost their package-data lines, and only an install showed it).
ORIENT = "orient-v1.onnx"
OWN = {ORIENT: (ORIENT_SHA256, "NOTICE.orient-v1"), "order.onnx": (ORDER_SHA256, "NOTICE.order"),
       "heocr_lines_handwriting.alphabet.json": (ALPHABET_SHA256, "NOTICE.heocr_lines_handwriting"),
       "heocr_lines_handwriting.priors.json.gz": (PRIORS_SHA256, "NOTICE.heocr_lines_handwriting")}

TARGET = ROOT / "src" / "heocr" / "models_data"


COMPANIONS_ROOT = ROOT / "companions"
# Files a companion carries besides each model's own LICENSE, NOTICE and CREDITS: the notices of the models its files
# were made from. The measured Tesseract models are fine-tunes of Rivok Labs' heb_rivok; the pointed reader continues
# the print reader.
_RIVOK = ("LICENSE.heb_rivok", "NOTICE.heb_rivok", "MODEL_CARD.heb_rivok.md")
EXTRA_ATTRIBUTION = {
    "heocr_models_modern": _RIVOK,
    "heocr_models_print": _RIVOK,
    "heocr_models_pointed": (*_RIVOK, "LICENSE.heocr_lines_print", "NOTICE.heocr_lines_print", "CREDITS.heocr_lines_print.txt"),
}


def bundled_models() -> dict:
    """Every bundled file, by name: the models flagged bundled, the photo detector, the flattener and the line readers."""
    return {m.name: m for m in (*MODELS.values(), PHOTO_DETECTOR, SHEET_FLATTENER, LINE_READER, PRINT_LINE_READER,
                                POINTED_LINE_READER, HANDWRITING_READER) if m.bundled}


def heocr_models() -> dict:
    """The bundled files heocr's own wheel holds (none since 0.4.15: they are in the companions)."""
    return {name: m for name, m in bundled_models().items() if m.package is None}


def companion_models(package: str) -> list:
    return sorted((m for m in bundled_models().values() if m.package == package), key=lambda m: m.name)


def home(model) -> Path:
    """Where a bundled file is staged for its wheel."""
    return TARGET if model.package is None else COMPANIONS_ROOT / model.package / "src" / model.package


def attribution(package: str) -> list[str]:
    """The licence files a companion ships, all from heocr/models_data/."""
    names = []
    for model in companion_models(package):
        names += [f"LICENSE.{model.name}", f"NOTICE.{model.name}"]
        if (TARGET / f"CREDITS.{model.name}.txt").is_file():
            names.append(f"CREDITS.{model.name}.txt")
    return list(dict.fromkeys(names + list(EXTRA_ATTRIBUTION.get(package, ()))))


def manifest(package: str) -> dict:
    companion = COMPANIONS[package]
    return {"name": companion.name, "version": companion.version,
            "files": [{"file": f"{m.name}{m.suffix}", "model": m.public_id, "sha256": m.sha256, "size": m.size,
                       "licence": m.licence, "url": m.url} for m in companion_models(package)]}


def manifest_bytes(package: str) -> bytes:
    return (json.dumps(manifest(package), ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def stage_notices(package: str) -> None:
    """A companion's licence files and manifest, next to where its model files go."""
    folder = COMPANIONS_ROOT / package / "src" / package
    folder.mkdir(parents=True, exist_ok=True)
    for name in attribution(package):
        shutil.copyfile(TARGET / name, folder / name)
    (folder / "manifest.json").write_bytes(manifest_bytes(package))


def _check(body: bytes, model) -> None:
    if len(body) != model.size or hashlib.sha256(body).hexdigest() != model.sha256:
        raise SystemExit(f"fetch_models: {model.name}{model.suffix} does not match the pinned hash and size")


def _only_the_bundled(names: list[str]) -> None:
    """Nothing but heocr's own bundled files may ride in models_data (a stale file left in the tree would, or a
    companion's file)."""
    allowed = {f"{m.name}{m.suffix}" for m in heocr_models().values()} | set(OWN)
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


def companion_of(path: Path) -> str | None:
    """The companion a wheel or sdist is, by its file name (``heocr_models_modern-1.0.0-py3-none-any.whl``); None for heocr."""
    package = path.name.split("-", 1)[0].replace(".", "_").lower()
    return package if package in COMPANIONS else None


def _check_companion(path: Path, package: str, names: list[str], read, prefix: str) -> None:
    """A companion holds exactly its pinned files, each once, with their licence files and its manifest, and nothing else
    of a model's kind. ``prefix`` is the folder its package is in (``""`` in a wheel)."""
    companion = COMPANIONS[package]
    version = path.name.split("-")[1].removesuffix(".tar.gz")
    if version != companion.version:
        raise SystemExit(f"fetch_models: {path.name} is version {version}; heocr requires {companion.name}=={companion.version}")
    expected = {f"{m.name}{m.suffix}": m for m in companion_models(package)}
    inside = [n[len(prefix) + len(package) + 1:] for n in names if n.startswith(f"{prefix}{package}/")]
    for stray in inside:
        if stray.endswith((".traineddata", ".onnx", ".part")) and stray not in expected:
            raise SystemExit(f"fetch_models: {package}/{stray} is not a file of {companion.name}")
    for filename, model in expected.items():
        if inside.count(filename) != 1:
            raise SystemExit(f"fetch_models: expected exactly one {package}/{filename} in {path.name}")
        _check(read(f"{prefix}{package}/{filename}"), model)
        print(f"fetch_models: {path.name} contains pinned {model.name} (sha256 {model.sha256})")
    for filename in attribution(package):
        if inside.count(filename) != 1 or not read(f"{prefix}{package}/{filename}"):
            raise SystemExit(f"fetch_models: {path.name} lacks {package}/{filename}")
    if inside.count("manifest.json") != 1 or json.loads(read(f"{prefix}{package}/manifest.json")) != manifest(package):
        raise SystemExit(f"fetch_models: {path.name}'s manifest.json is not the one heocr.models gives")


def check_companion_wheel(path: Path) -> None:
    with ZipFile(path) as wheel:
        _check_companion(path, companion_of(path), wheel.namelist(), wheel.read, "")


def check_companion_sdist(path: Path) -> None:
    package = companion_of(path)
    with tarfile.open(path) as sdist:
        names = sdist.getnames()
        top = path.name.removesuffix(".tar.gz")

        def read(name):
            stream = sdist.extractfile(name)
            if stream is None:
                raise SystemExit(f"fetch_models: {name} is not a file")
            return stream.read()

        _check_companion(path, package, names, read, f"{top}/src/")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--from", dest="source", type=Path, help="a folder holding <name>.traineddata and <name>.onnx files")
    mode.add_argument("--check-wheel", type=Path, help="verify the pins of the bundled files in a built wheel")
    mode.add_argument("--check-sdist", type=Path, help="verify the pins of the bundled files in a source distribution")
    mode.add_argument("--notices-only", action="store_true", help="stage the companions' licences and manifests, no model files")
    bundled = bundled_models()
    parser.add_argument("--model", type=internal_model_name, choices=tuple(bundled), action="append",
                        help="select files by model ID, default all bundled files")
    args = parser.parse_args(argv)
    models = [bundled[name] for name in (args.model or bundled)]
    for check, companion_check, own_check, error in ((args.check_wheel, check_companion_wheel, _check_wheel, (OSError, BadZipFile)),
                                                     (args.check_sdist, check_companion_sdist, _check_sdist, (OSError, tarfile.TarError))):
        if check is None:
            continue
        try:
            if companion_of(check):
                companion_check(check)
            else:  # heocr's own wheel or sdist: the selected files that live in it (none since 0.4.15) and its own files
                own_check(check, [m for m in models if m.package is None])
        except error as exc:
            parser.error(f"cannot read {check.name}: {exc}")
        return 0
    packages = sorted(COMPANIONS) if args.notices_only else sorted({m.package for m in models if m.package})
    for package in packages:
        stage_notices(package)
        print(f"fetch_models: staged the licences and manifest of {COMPANIONS[package].name}")
    if args.notices_only:
        return 0
    for model in models:
        target = home(model) / f"{model.name}{model.suffix}"
        target.parent.mkdir(parents=True, exist_ok=True)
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
