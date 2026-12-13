"""The companion packages' lock (companions/companions.lock.json): which version heocr requires, and, once it is on
PyPI, the sha256 and size of its wheel and sdist there.

    python scripts/companions_lock.py check
        # the lock, heocr.models.COMPANIONS and heocr's pinned dependencies name the same versions
    python scripts/companions_lock.py resolve --built dist-companions --upload upload-companions --published published-companions
        # before an upload: a companion already on PyPI must be the locked file (it is downloaded and checked, never
        # uploaded again); one that is not on PyPI must have no file in the lock, and its new build goes to --upload
    python scripts/companions_lock.py readback --dist dist --lock-out companions.lock.json --requirements requirements.txt
        # after the upload: PyPI's heocr is the built one, and its companions are the locked or uploaded ones; writes the
        # lock with every file recorded and a requirements file with --hash lines for ``pip install --require-hashes``.
        # With --version "" (a vmodels-<n> tag, the companions alone) heocr is not looked for.

A companion's version is immutable on PyPI, so a release that stopped after its companions were uploaded finds them
there next time and checks them instead of building them again. Every file inside is also checked against heocr.models
(scripts/fetch_models.py), which heocr repeats at run time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from heocr.models import COMPANIONS  # noqa: E402

LOCK = ROOT / "companions" / "companions.lock.json"
PYPI = "https://pypi.org/pypi"
KINDS = {"wheel": "bdist_wheel", "sdist": "sdist"}
_HEADERS = {"User-Agent": "research-crawler/1.0"}


def fail(message: str) -> None:
    raise SystemExit(f"companions_lock: {message}")


def load(path: Path = LOCK) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dump(lock: dict) -> str:
    rows = [f' "{name}": {json.dumps(lock[name], sort_keys=True)}' for name in sorted(lock)]
    return "{\n" + ",\n".join(rows) + "\n}\n"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pypi_files(name: str, version: str) -> dict | None:
    """PyPI's files of one version, by kind (``wheel``, ``sdist``); None when PyPI has no such version."""
    request = urllib.request.Request(f"{PYPI}/{name}/{version}/json", headers=_HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 (a fixed https URL)
            urls = json.load(response)["urls"]
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    out = {}
    for kind, packagetype in KINDS.items():
        found = [u for u in urls if u["packagetype"] == packagetype]
        if len(found) == 1:
            out[kind] = {"filename": found[0]["filename"], "sha256": found[0]["digests"]["sha256"], "size": found[0]["size"],
                         "url": found[0]["url"]}
    return out


def _record(file: dict) -> dict:
    return {key: file[key] for key in ("filename", "sha256", "size")}


def _local(folder: Path, name: str, version: str, kind: str) -> Path:
    stem = f"{name.replace('-', '_')}-{version}"
    found = sorted(folder.glob(f"{stem}-*.whl" if kind == "wheel" else f"{stem}.tar.gz"))
    if len(found) != 1:
        fail(f"expected one {kind} of {name} {version} in {folder}, found {len(found)}")
    return found[0]


def check(lock: dict | None = None, workflow: str | None = None, main: bool = False) -> None:
    """The lock, heocr.models, the pyproject pins and publish.yml agree. ``main``: the code is main's, which must never
    pin a companion PyPI does not have, so no companion may be held (a held one is pinned but not uploaded)."""
    lock = load() if lock is None else lock
    for name, entry in lock.items():
        if not set(entry) <= {"version", "wheel", "sdist", "hold"} or entry.get("hold", True) is not True:
            fail(f"the lock's {name} entry has fields {sorted(entry)}; only version, wheel, sdist and hold: true")
    wanted = {c.name: c.version for c in COMPANIONS.values()}
    if {name: entry["version"] for name, entry in lock.items()} != wanted:
        fail(f"the lock names {sorted((n, e['version']) for n, e in lock.items())}, heocr.models {sorted(wanted.items())}")
    dependencies = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    pinned = {d.split("==")[0]: d.split("==")[1] for d in dependencies if d.startswith("heocr-models-")}
    if pinned != wanted:
        fail(f"pyproject.toml pins {sorted(pinned.items())}, heocr.models {sorted(wanted.items())}")
    for name, version in wanted.items():
        project = tomllib.loads((ROOT / "companions" / name.replace("-", "_") / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        if (project["name"], project["version"]) != (name, version):
            fail(f"companions/{name.replace('-', '_')}/pyproject.toml is {project['name']} {project['version']}, not {name} {version}")
    held = sorted(name for name, entry in lock.items() if entry.get("hold"))
    if main and held:
        fail(f"main pins {', '.join(held)}, held in the lock and so not on PyPI: publish it (vmodels-<n>) before merging")
    if workflow is None:
        workflow = (ROOT / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
    listed = re.findall(r"^\s*- \{package: (\w+), pypi: ([\w-]+), testpypi: ([\w-]+)\}$", workflow, re.M)
    expected = sorted(2 * [(package, *environments(package)) for package in COMPANIONS])  # the TestPyPI and PyPI jobs
    if sorted(listed) != expected:
        fail(f"publish.yml uploads {sorted(listed)}, expected {expected}")


def environments(package: str) -> tuple[str, str]:
    """The GitHub environments (PyPI, TestPyPI) a companion uploads under. PyPI's pending trusted publishers must differ in
    their configuration, so each companion has its own; heocr-models-modern, the first registered, shares heocr's."""
    if package == "heocr_models_modern":
        return "pypi", "testpypi"
    kind = package.removeprefix("heocr_models_")
    return f"pypi-models-{kind}", f"testpypi-models-{kind}"


def _download(file: dict, folder: Path) -> Path:
    target = folder / file["filename"]
    request = urllib.request.Request(file["url"], headers=_HEADERS)
    with urllib.request.urlopen(request, timeout=300) as response, target.open("wb") as out:  # noqa: S310 (PyPI's https URL)
        shutil.copyfileobj(response, out)
    if sha256_of(target) != file["sha256"]:
        fail(f"{file['filename']} from PyPI does not match PyPI's own sha256")
    return target


def resolve(built: Path, upload: Path, published: Path, lock: dict | None = None, held: Path | None = None,
            release: bool = False) -> list[str]:
    """Sort each companion into published (checked, not uploaded again), upload (its new build) or held (new, but
    ``"hold": true`` in the lock: built and smoke-tested, not uploaded; PyPI lets a pending trusted publisher wait only
    for a few projects at once). A heocr release (``release``) refuses a held companion: heocr would pin a version PyPI
    lacks. Returns the notes."""
    from scripts.fetch_models import check_companion_sdist, check_companion_wheel

    lock = load() if lock is None else lock
    check(lock)
    upload.mkdir(parents=True, exist_ok=True)
    published.mkdir(parents=True, exist_ok=True)
    notes = []
    for name, entry in sorted(lock.items()):
        version = entry["version"]
        files = pypi_files(name, version)
        if files is None:
            if entry["wheel"] or entry["sdist"]:
                fail(f"the lock records {name} {version} as published, but PyPI has no such version")
            if entry.get("hold"):
                if release or held is None:
                    fail(f"{name} {version} is held (not on PyPI): publish it with a vmodels-<n> tag before releasing heocr")
                held.mkdir(parents=True, exist_ok=True)
                for kind in KINDS:
                    shutil.copy2(_local(built, name, version, kind), held)
                notes.append(f"{name} {version}: new but held, built and checked, not uploaded")
                continue
            for kind in KINDS:
                shutil.copy2(_local(built, name, version, kind), upload)
            notes.append(f"{name} {version}: new, uploaded from this build")
            continue
        for kind in KINDS:
            if kind not in files:
                fail(f"PyPI has no single {kind} of {name} {version}")
            if entry[kind] is not None and entry[kind] != _record(files[kind]):
                fail(f"PyPI's {kind} of {name} {version} is {_record(files[kind])}, the lock says {entry[kind]}")
            path = _download(files[kind], published)
            (check_companion_wheel if kind == "wheel" else check_companion_sdist)(path)
        new = [kind for kind in KINDS if entry[kind] is None]
        notes.append(f"{name} {version}: on PyPI, checked" + (f"; record its {' and '.join(new)} in the lock" if new else ""))
    return notes


def readback(dist: Path, lock_out: Path, requirements: Path, version: str, lock: dict | None = None) -> None:
    """PyPI's heocr is the one built here; its companions are the locked or new ones. Writes the full lock and the
    requirements file with hashes."""
    lock = load() if lock is None else lock
    lines = []
    if version:
        heocr = pypi_files("heocr", version)
        if heocr is None:
            fail(f"PyPI has no heocr {version}")
        for kind in KINDS:
            local = _local(dist, "heocr", version, kind)
            if (local.name, sha256_of(local)) != (heocr[kind]["filename"], heocr[kind]["sha256"]):
                fail(f"PyPI's {heocr[kind]['filename']} is not the {local.name} built here")
        lines.append(f"heocr=={version} " + " ".join(f"--hash=sha256:{heocr[k]['sha256']}" for k in KINDS))
    skipped = []
    for name, entry in sorted(lock.items()):
        files = pypi_files(name, entry["version"])
        if files is None and entry.get("hold") and not version:
            skipped.append(name)  # a vmodels-<n> tag that held it back
            continue
        if files is None:
            fail(f"PyPI has no {name} {entry['version']}")
        for kind in KINDS:
            if entry[kind] is not None and entry[kind] != _record(files[kind]):
                fail(f"PyPI's {kind} of {name} {entry['version']} differs from the lock")
            entry[kind] = _record(files[kind])
        lines.append(f"{name}=={entry['version']} " + " ".join(f"--hash=sha256:{files[k]['sha256']}" for k in KINDS))
    lock_out.write_text(dump(lock), encoding="utf-8")
    requirements.write_text("# pip install --require-hashes -r this file\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"companions_lock: PyPI holds {'heocr ' + version + ' and ' if version else ''}{len(lock) - len(skipped)} companions as "
          f"built and locked" + (f"; held, not on PyPI: {', '.join(skipped)}" if skipped else ""))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    checking = commands.add_parser("check")
    checking.add_argument("--main", action="store_true", help="main's code: no companion may be held")
    one = commands.add_parser("resolve")
    one.add_argument("--built", type=Path, required=True)
    one.add_argument("--upload", type=Path, required=True)
    one.add_argument("--published", type=Path, required=True)
    one.add_argument("--held", type=Path, help="where new companions held back in the lock go (for the smoke test)")
    one.add_argument("--release", action="store_true", help="a heocr release: no companion may be held")
    two = commands.add_parser("readback")
    two.add_argument("--dist", type=Path, required=True)
    two.add_argument("--lock-out", type=Path, required=True)
    two.add_argument("--requirements", type=Path, required=True)
    two.add_argument("--version", required=True)
    args = parser.parse_args(argv)
    if args.command == "check":
        check(main=args.main)
        print("companions_lock: the lock, heocr.models and pyproject.toml agree")
    elif args.command == "resolve":
        for note in resolve(args.built, args.upload, args.published, held=args.held, release=args.release):
            print(f"companions_lock: {note}")
    else:
        readback(args.dist, args.lock_out, args.requirements, args.version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
