"""0.4.15: the bundled model files live in five companion packages that heocr requires at exact versions.

The lookup (companion package, then heocr/models_data, then the cache, each file checked by sha256), the companions'
plan (every bundled file in exactly one, each well under PyPI's limit), the lock that ties heocr.models, pyproject.toml
and the files on PyPI together, and the release checks of a companion's wheel and sdist."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import tarfile
import tempfile
import tomllib
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

from heocr import models

ROOT = Path(__file__).resolve().parents[1]


class CompanionLookupTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.companion, self.packaged, self.cache = root / "companion", root / "packaged", root / "cache"
        for folder in (self.companion, self.packaged, self.cache):
            folder.mkdir()
        self.body = b"an invented model file"
        self.model = models.ReleasedModel("heocr_test", hashlib.sha256(self.body).hexdigest(), len(self.body),
                                          "https://example.invalid/m", None, "Apache-2.0", bundled=True,
                                          package="heocr_models_modern")
        for patch in (mock.patch.dict(os.environ, {"HEOCR_MODELS": str(self.cache)}),
                      mock.patch.dict(models.MODELS, {"heocr_test": self.model}),
                      mock.patch.object(models, "bundled_dir", return_value=self.packaged),
                      mock.patch.object(models, "companion_dir", side_effect=lambda package: self.companion)):
            patch.start()
            self.addCleanup(patch.stop)

    def put(self, folder: Path, body: bytes | None = None) -> None:
        (folder / "heocr_test.traineddata").write_bytes(self.body if body is None else body)

    def test_the_companion_package_comes_first(self) -> None:
        for folder in (self.companion, self.packaged, self.cache):
            self.put(folder)
        self.assertEqual(models.resolve("heocr_test")[0].parent, self.companion)

    def test_then_heocrs_own_package_then_the_cache(self) -> None:
        self.put(self.packaged)
        self.put(self.cache)
        self.assertEqual(models.locate(self.model).parent, self.packaged)
        (self.packaged / "heocr_test.traineddata").unlink()
        self.assertEqual(models.locate(self.model).parent, self.cache)

    def test_a_wrong_companion_file_does_not_hide_a_good_copy(self) -> None:
        self.put(self.companion, b"another companion version")
        self.put(self.cache)
        self.assertEqual(models.locate(self.model).parent, self.cache)

    def test_a_wrong_file_everywhere_is_refused(self) -> None:
        self.put(self.companion, b"another companion version")
        with self.assertRaisesRegex(models.ModelError, "not the released file"):
            models.locate(self.model)

    def test_a_missing_file_names_the_companion_heocr_needs(self) -> None:
        companion = models.COMPANIONS["heocr_models_modern"]
        with self.assertRaisesRegex(models.ModelError, f"{companion.name}=={companion.version}"):
            models.locate(self.model)

    def test_without_the_companion_installed_the_other_places_still_count(self) -> None:
        self.put(self.cache)
        with mock.patch.object(models, "companion_dir", return_value=None):
            self.assertEqual(models.locate(self.model).parent, self.cache)

    def test_the_real_lookup_finds_an_installed_package_or_none(self) -> None:
        from tests import COMPANION_DIR

        self.assertIsNone(COMPANION_DIR("heocr_models_no_such_package"))
        self.assertEqual(COMPANION_DIR("heocr").resolve(), Path(models.__file__).resolve().parent)


class CompanionPlanTest(unittest.TestCase):
    def every_file(self) -> list:
        return [m for m in (*models.MODELS.values(), *models.other_files().values())]

    def test_every_bundled_file_is_in_exactly_one_companion(self) -> None:
        bundled = [m for m in self.every_file() if m.bundled]
        self.assertTrue(bundled)
        for model in bundled:
            self.assertIn(model.package, models.COMPANIONS, model.name)
        for model in self.every_file():
            if not model.bundled:
                self.assertIsNone(model.package, model.name)
        held = [m.name for package in models.COMPANIONS for m in models.companion_models(package)]
        self.assertEqual(sorted(held), sorted(m.name for m in bundled))

    def test_the_plan_of_0415(self) -> None:
        self.assertEqual({p: [m.name for m in models.companion_models(p)] for p in models.COMPANIONS}, {
            "heocr_models_modern": ["heocr_lines_modern", "heocr_modern_measured"],
            "heocr_models_print": ["heocr_lines_print", "heocr_literature", "heocr_phist_measured"],
            "heocr_models_pointed": ["heocr_lines_pointed", "heocr_pointed"],
            "heocr_models_photo": ["ppocrv5_mobile_det", "uvdoc_flat_int8"],
            "heocr_models_handwriting": ["heocr_lines_handwriting"],
        })
        self.assertTrue(models.POINTED_LINE_READER.bundled)  # pointed print's own reader is installed with heocr

    def test_each_companion_stays_under_60_mb_of_model_files(self) -> None:
        """The planned size: room for any one model to about double before a package must split (PyPI refuses 100 MiB)."""
        for package in models.COMPANIONS:
            self.assertLess(sum(m.size for m in models.companion_models(package)), 60_000_000, package)

    def test_each_companion_source_names_its_version(self) -> None:
        for package, companion in models.COMPANIONS.items():
            folder = ROOT / "companions" / package
            project = tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8"))
            self.assertEqual((project["project"]["name"], project["project"]["version"]), (companion.name, companion.version))
            self.assertEqual(project["project"]["dependencies"] if "dependencies" in project["project"] else [], [])
            self.assertIn(f'__version__ = "{companion.version}"', (folder / "src" / package / "__init__.py").read_text(encoding="utf-8"))
            licences = {m.licence for m in models.companion_models(package)}
            self.assertEqual(set(project["project"]["license"].split(" AND ")), licences, package)

    def test_every_licence_file_a_companion_ships_is_in_the_repository(self) -> None:
        from scripts.fetch_models import TARGET, attribution

        for package in models.COMPANIONS:
            for name in attribution(package):
                self.assertTrue((TARGET / name).is_file(), name)

    def test_each_companion_uploads_under_its_own_environment(self) -> None:
        # PyPI refuses a pending trusted publisher whose configuration another project already has.
        from scripts import companions_lock

        pairs = [companions_lock.environments(package) for package in models.COMPANIONS]
        self.assertEqual(len({pypi for pypi, _ in pairs}), len(pairs))
        self.assertEqual(len({test for _, test in pairs}), len(pairs))
        self.assertIn(("pypi", "testpypi"), pairs)  # heocr-models-modern shares heocr's, registered first
        text = (ROOT / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
        companions_lock.check(workflow=text)
        with self.assertRaisesRegex(SystemExit, "publish.yml uploads"):
            companions_lock.check(workflow=text.replace("pypi: pypi-models-print,", "pypi: pypi,", 1))

    def test_main_may_not_pin_a_held_companion(self) -> None:
        from scripts import companions_lock

        lock = {name: {"version": entry["version"], "wheel": None, "sdist": None} for name, entry in companions_lock.load().items()}
        companions_lock.check(lock, main=True)
        lock["heocr-models-photo"]["hold"] = True
        companions_lock.check(lock)  # a pull request may carry a held companion
        with self.assertRaisesRegex(SystemExit, "main pins heocr-models-photo"):
            companions_lock.check(lock, main=True)
        ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("companions_lock.py check ${{ github.event_name == 'push' && '--main' || '' }}", ci)

    def test_heocr_pins_each_companion_and_the_lock_agrees(self) -> None:
        from scripts import companions_lock

        companions_lock.check()
        lock = companions_lock.load()
        lock["heocr-models-pointed"] = dict(lock["heocr-models-pointed"], version="9.9.9")
        with self.assertRaisesRegex(SystemExit, "the lock names"):
            companions_lock.check(lock)
        dependencies = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
        for companion in models.COMPANIONS.values():
            self.assertIn(f"{companion.name}=={companion.version}", dependencies)


class CompanionArtifactTest(unittest.TestCase):
    """scripts/fetch_models.py --check-wheel/--check-sdist on a companion: exactly its pinned files, its licences, its
    manifest, its version."""

    def setUp(self) -> None:
        from scripts import fetch_models

        self.fetch_models = fetch_models
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.body = b"an invented detector"
        detector = replace(models.PHOTO_DETECTOR, sha256=hashlib.sha256(self.body).hexdigest(), size=len(self.body))
        flattener_body = b"an invented flattener"
        flattener = replace(models.SHEET_FLATTENER, sha256=hashlib.sha256(flattener_body).hexdigest(), size=len(flattener_body))
        self.bodies = {"ppocrv5_mobile_det.onnx": self.body, "uvdoc_flat_int8.onnx": flattener_body}
        for patch in (mock.patch.object(fetch_models, "PHOTO_DETECTOR", detector),
                      mock.patch.object(fetch_models, "SHEET_FLATTENER", flattener)):
            patch.start()
            self.addCleanup(patch.stop)
        self.members = {f"heocr_models_photo/{name}": body for name, body in self.bodies.items()}
        for name in fetch_models.attribution("heocr_models_photo"):
            self.members[f"heocr_models_photo/{name}"] = b"a licence"
        self.members["heocr_models_photo/manifest.json"] = fetch_models.manifest_bytes("heocr_models_photo")
        self.members["heocr_models_photo/__init__.py"] = b""

    def wheel(self, members: dict, version: str = "1.0.0") -> Path:
        path = self.root / f"heocr_models_photo-{version}-py3-none-any.whl"
        with ZipFile(path, "w") as wheel:
            for name, body in members.items():
                wheel.writestr(name, body)
        return path

    def check(self, path: Path) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.fetch_models.main(["--check-wheel" if path.suffix == ".whl" else "--check-sdist", str(path)]), 0)

    def test_a_complete_companion_wheel_passes(self) -> None:
        self.check(self.wheel(self.members))

    def test_a_missing_or_wrong_or_stray_file_is_refused(self) -> None:
        cases = (
            ({k: v for k, v in self.members.items() if not k.endswith("uvdoc_flat_int8.onnx")}, "expected exactly one"),
            (dict(self.members, **{"heocr_models_photo/ppocrv5_mobile_det.onnx": self.body + b"x"}), "does not match the pinned"),
            (dict(self.members, **{"heocr_models_photo/heocr_stale.onnx": b"left over"}), "is not a file of heocr-models-photo"),
            ({k: v for k, v in self.members.items() if not k.endswith("manifest.json")}, "manifest.json"),
            ({k: v for k, v in self.members.items() if "NOTICE.uvdoc_flat_int8" not in k}, "lacks"),
        )
        for members, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(SystemExit, message):
                self.fetch_models.main(["--check-wheel", str(self.wheel(members))])

    def test_another_version_than_heocr_requires_is_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "heocr requires heocr-models-photo==1.0.0"):
            self.fetch_models.main(["--check-wheel", str(self.wheel(self.members, version="1.1.0"))])

    def test_the_sdist_is_checked_the_same_way(self) -> None:
        path = self.root / "heocr_models_photo-1.0.0.tar.gz"
        with tarfile.open(path, "w:gz") as sdist:
            for name, body in self.members.items():
                info = tarfile.TarInfo(f"heocr_models_photo-1.0.0/src/{name}")
                info.size = len(body)
                sdist.addfile(info, io.BytesIO(body))
        self.check(path)

    def test_heocrs_own_wheel_may_hold_no_companion_file(self) -> None:
        from tests import PACKAGED_DIR

        path = self.root / "heocr-0.0-py3-none-any.whl"
        with ZipFile(path, "w") as wheel:
            for name in ("orient-v1.onnx", "order.onnx", "heocr_lines_handwriting.alphabet.json", "heocr_lines_handwriting.priors.json.gz"):
                wheel.writestr(f"heocr/models_data/{name}", (PACKAGED_DIR / name).read_bytes())
            for name in ("NOTICE.orient-v1", "NOTICE.order", "NOTICE.heocr_lines_handwriting"):
                wheel.writestr(f"heocr/models_data/{name}", b"a notice")
        self.check(path)
        with ZipFile(path, "a") as wheel:
            wheel.writestr("heocr/models_data/ppocrv5_mobile_det.onnx", self.body)
        with self.assertRaisesRegex(SystemExit, "is not a bundled file"):
            self.fetch_models.main(["--check-wheel", str(path)])

    def test_the_manifest_lists_the_pins(self) -> None:
        manifest = json.loads(self.fetch_models.manifest_bytes("heocr_models_pointed"))
        self.assertEqual(manifest["name"], "heocr-models-pointed")
        self.assertEqual({f["file"]: f["sha256"] for f in manifest["files"]},
                         {"heocr_lines_pointed.onnx": models.POINTED_LINE_READER.sha256,
                          "heocr_pointed.traineddata": models.MODELS["heocr_pointed"].sha256})


class LockResolveTest(unittest.TestCase):
    """scripts/companions_lock.py resolve: a new companion is uploaded from this build; one on PyPI is checked, never
    uploaded again; a disagreement between the lock and PyPI stops the release."""

    def setUp(self) -> None:
        from scripts import companions_lock

        self.lock_module = companions_lock
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.built, self.upload, self.published = root / "built", root / "upload", root / "published"
        self.built.mkdir()
        # The lock as before any upload: each companion's version, no files, nothing held. The real lock moves as
        # companions are published, so the tests start from this.
        self.lock = {name: {"version": entry["version"], "wheel": None, "sdist": None}
                     for name, entry in companions_lock.load().items()}
        for entry in self.lock.values():
            entry.pop("hold", None)  # the committed lock may hold some back while their publishers wait; tested below
        for name, entry in self.lock.items():
            stem = f"{name.replace('-', '_')}-{entry['version']}"
            (self.built / f"{stem}-py3-none-any.whl").write_bytes(b"wheel")
            (self.built / f"{stem}.tar.gz").write_bytes(b"sdist")

    def resolve(self, pypi, **options):
        with mock.patch.object(self.lock_module, "pypi_files", side_effect=pypi):
            return self.lock_module.resolve(self.built, self.upload, self.published, lock=self.lock, **options)

    def test_a_held_companion_is_built_and_smoke_tested_but_not_uploaded(self) -> None:
        self.lock["heocr-models-photo"]["hold"] = True
        held = Path(self.tmp.name) / "held"
        notes = self.resolve(lambda name, version: None, held=held)
        self.assertEqual(sorted(p.name for p in held.iterdir()),
                         ["heocr_models_photo-1.0.0-py3-none-any.whl", "heocr_models_photo-1.0.0.tar.gz"])
        self.assertEqual(len(list(self.upload.iterdir())), 2 * (len(models.COMPANIONS) - 1))
        self.assertIn("heocr-models-photo 1.0.0: new but held, built and checked, not uploaded", notes)

    def test_a_heocr_release_refuses_a_held_companion(self) -> None:
        self.lock["heocr-models-photo"]["hold"] = True
        with self.assertRaisesRegex(SystemExit, "is held"):
            self.resolve(lambda name, version: None, held=Path(self.tmp.name) / "held", release=True)

    def test_hold_is_the_only_extra_field_and_only_true(self) -> None:
        self.lock["heocr-models-photo"]["hold"] = False
        with self.assertRaisesRegex(SystemExit, "only version, wheel, sdist and hold: true"):
            self.lock_module.check(self.lock)

    def test_a_companions_only_readback_skips_a_held_companion(self) -> None:
        self.lock["heocr-models-photo"]["hold"] = True

        def pypi(name, version):
            if name == "heocr-models-photo":
                return None
            stem = f"{name.replace('-', '_')}-{version}"
            return {"wheel": {"filename": f"{stem}-py3-none-any.whl", "sha256": "a" * 64, "size": 1, "url": "u"},
                    "sdist": {"filename": f"{stem}.tar.gz", "sha256": "b" * 64, "size": 2, "url": "u"}}

        out = Path(self.tmp.name)
        with mock.patch.object(self.lock_module, "pypi_files", side_effect=pypi), contextlib.redirect_stdout(io.StringIO()):
            self.lock_module.readback(self.built, out / "lock.json", out / "req.txt", "", lock=self.lock)
        lock = json.loads((out / "lock.json").read_text(encoding="utf-8"))
        self.assertEqual(lock["heocr-models-photo"], {"hold": True, "sdist": None, "version": "1.0.0", "wheel": None})
        self.assertEqual(lock["heocr-models-print"]["sdist"]["sha256"], "b" * 64)
        self.assertEqual(len((out / "req.txt").read_text(encoding="utf-8").splitlines()[1:]), len(models.COMPANIONS) - 1)

    def test_new_companions_are_uploaded_from_this_build(self) -> None:
        notes = self.resolve(lambda name, version: None)
        self.assertEqual(len(list(self.upload.iterdir())), 2 * len(models.COMPANIONS))
        self.assertTrue(all("new, uploaded from this build" in note for note in notes))

    def test_a_lock_that_says_published_needs_pypi_to_have_it(self) -> None:
        self.lock["heocr-models-photo"]["wheel"] = {"filename": "x.whl", "sha256": "0" * 64, "size": 1}
        with self.assertRaisesRegex(SystemExit, "PyPI has no such version"):
            self.resolve(lambda name, version: None)

    def test_a_published_file_must_be_the_locked_one(self) -> None:
        file = {"filename": "heocr_models_photo-1.0.0-py3-none-any.whl", "sha256": "1" * 64, "size": 5, "url": "https://example.invalid/w"}
        self.lock["heocr-models-photo"]["wheel"] = {"filename": file["filename"], "sha256": "2" * 64, "size": 5}
        pypi = {"heocr-models-photo": {"wheel": file, "sdist": dict(file, filename="heocr_models_photo-1.0.0.tar.gz")}}
        with self.assertRaisesRegex(SystemExit, "the lock says"):
            self.resolve(lambda name, version: pypi.get(name))

    def test_a_companions_only_readback_records_their_files_and_skips_heocr(self) -> None:
        def pypi(name, version):
            self.assertNotEqual(name, "heocr")
            stem = f"{name.replace('-', '_')}-{version}"
            return {"wheel": {"filename": f"{stem}-py3-none-any.whl", "sha256": "a" * 64, "size": 1, "url": "u"},
                    "sdist": {"filename": f"{stem}.tar.gz", "sha256": "b" * 64, "size": 2, "url": "u"}}

        out = Path(self.tmp.name)
        with mock.patch.object(self.lock_module, "pypi_files", side_effect=pypi), contextlib.redirect_stdout(io.StringIO()):
            self.lock_module.readback(self.built, out / "lock.json", out / "req.txt", "", lock=self.lock)
        lock = json.loads((out / "lock.json").read_text(encoding="utf-8"))
        self.assertEqual(lock["heocr-models-pointed"]["wheel"]["sha256"], "a" * 64)
        lines = (out / "req.txt").read_text(encoding="utf-8").splitlines()[1:]
        self.assertEqual(len(lines), len(models.COMPANIONS))
        self.assertFalse(any(line.startswith("heocr==") for line in lines))


if __name__ == "__main__":
    unittest.main()
