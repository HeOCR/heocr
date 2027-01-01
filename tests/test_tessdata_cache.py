"""A model given by name or path is staged once in a per-user cache and reused, across calls and processes.

Before 0.4.16 every call copied the model into a temporary folder of its own (``heocr-tessdata-*``), removed only when the
process ended, so a long run or a killed worker left thousands of copies behind.
"""
import hashlib
import multiprocessing
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest import mock

import heocr
from heocr.ocr import tesseract
from heocr.ocr.tesseract import Tesseract, _temporary_models
from tests.test_models import FAKE, SCAN

ROOT = Path(__file__).resolve().parent.parent
BODY = bytes(range(256)) * 4096  # a made-up model of 1 MiB, so that concurrent copies overlap


def _installation(base: Path, name: str = "made_up") -> tuple[Path, Path]:
    tessdata = base / "tessdata"
    (tessdata / "configs").mkdir(parents=True, exist_ok=True)
    (tessdata / "configs" / "tsv").write_text("tessedit_create_tsv 1\n", encoding="utf-8")
    (tessdata / "heb.traineddata").write_bytes(b"fake heb model")
    model = base / f"{name}.traineddata"
    model.write_bytes(BODY)
    return tessdata, model


def _find(tessdata: Path, model: Path) -> Tesseract:
    return Tesseract.find(FAKE, tessdata=tessdata, model=str(model))


def _worker(args: tuple[str, str, str, str]) -> str:
    cache, temp, tessdata, model = args
    os.environ["HEOCR_TESSDATA_CACHE"] = cache
    tempfile.tempdir = temp
    return str(_find(Path(tessdata), Path(model)).tessdata)


class CacheTest(unittest.TestCase):
    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.base = Path(held.name)
        self.cache = self.base / "cache"
        self.temp = self.base / "temp"
        self.temp.mkdir()
        self.tessdata, self.model = _installation(self.base)
        env = {"HEOCR_TESSDATA_CACHE": str(self.cache), "TESSDATA_PREFIX": str(self.tessdata),
               "FAKE_TESSDATA": str(self.tessdata)}
        for patcher in (mock.patch.dict(os.environ, env), mock.patch.object(tempfile, "tempdir", str(self.temp))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def entries(self) -> list[str]:
        return sorted(p.name for p in self.cache.iterdir()) if self.cache.exists() else []

    def temporary(self) -> list[str]:
        return sorted(p.name for p in self.temp.iterdir())

    def test_many_calls_stage_the_model_once(self) -> None:
        engines = [_find(self.tessdata, self.model) for _ in range(20)]
        for _ in range(3):
            doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model=str(self.model))
            self.assertEqual(doc.unread, [])
            self.assertEqual(doc.components["tesseract:made_up.traineddata"], f"sha256:{hashlib.sha256(BODY).hexdigest()}")
        self.assertEqual(self.temporary(), [])
        [entry] = self.entries()
        self.assertTrue(entry.startswith(hashlib.sha256(BODY).hexdigest()[:32]))
        self.assertNotIn("heocr-tessdata", entry)
        self.assertEqual({e.tessdata for e in engines}, {self.cache / entry})
        self.assertEqual((self.cache / entry / "made_up.traineddata").read_bytes(), BODY)
        self.assertTrue((self.cache / entry / "configs" / "tsv").is_file())
        if hasattr(os, "getuid"):
            self.assertEqual(self.cache.stat().st_mode & 0o777, 0o700)

    def test_the_same_model_under_another_name(self) -> None:
        other = self.base / "other_name.traineddata"
        other.write_bytes(BODY)
        first, second = _find(self.tessdata, self.model), _find(self.tessdata, other)
        self.assertNotEqual(first.tessdata, second.tessdata)
        self.assertEqual(second.lang, "other_name")
        self.assertEqual((second.tessdata / "other_name.traineddata").read_bytes(), BODY)
        self.assertEqual(len(self.entries()), 2)

    def test_other_configs_make_another_entry(self) -> None:
        first = _find(self.tessdata, self.model)
        (self.tessdata / "configs" / "hocr").write_text("tessedit_create_hocr 1\n", encoding="utf-8")
        second = _find(self.tessdata, self.model)
        self.assertNotEqual(first.tessdata, second.tessdata)
        self.assertTrue((second.tessdata / "configs" / "hocr").is_file())

    def check_rebuilt(self, damage) -> None:
        staged = _find(self.tessdata, self.model).tessdata
        damage(staged)
        again = _find(self.tessdata, self.model)
        self.assertEqual(again.tessdata, staged)
        self.assertEqual((staged / "made_up.traineddata").read_bytes(), BODY)
        self.assertTrue((staged / "configs" / "tsv").is_file())
        self.assertEqual(self.entries(), [staged.name])  # nothing set aside or half-staged is left
        self.assertEqual(self.temporary(), [])

    def test_a_truncated_model_is_rebuilt(self) -> None:
        self.check_rebuilt(lambda staged: (staged / "made_up.traineddata").write_bytes(BODY[:1000]))

    def test_a_changed_model_of_the_same_size_is_rebuilt(self) -> None:
        self.check_rebuilt(lambda staged: (staged / "made_up.traineddata").write_bytes(BODY[::-1]))

    def test_missing_configs_are_rebuilt(self) -> None:
        self.check_rebuilt(lambda staged: (staged / "configs" / "tsv").unlink())

    @unittest.skipIf(sys.platform == "win32", "symbolic links need privileges on Windows")
    def test_a_linked_model_is_rebuilt(self) -> None:
        def link(staged: Path) -> None:
            (staged / "made_up.traineddata").unlink()
            (staged / "made_up.traineddata").symlink_to(self.model)

        self.check_rebuilt(link)
        self.assertFalse((self.cache / self.entries()[0] / "made_up.traineddata").is_symlink())

    def check_falls_back(self) -> None:
        with _temporary_models():
            engine = _find(self.tessdata, self.model)
            self.assertTrue(engine.tessdata.name.startswith("heocr-tessdata-"))
            self.assertTrue(engine.tessdata.parent.samefile(self.temp))
            self.assertEqual((engine.tessdata / "made_up.traineddata").read_bytes(), BODY)
        self.assertEqual(self.temporary(), [])
        doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model=str(self.model))
        self.assertEqual(doc.unread, [])
        self.assertEqual(self.temporary(), [])

    def test_a_root_that_cannot_be_made_falls_back(self) -> None:
        (self.base / "a-file").write_text("", encoding="utf-8")
        os.environ["HEOCR_TESSDATA_CACHE"] = str(self.base / "a-file" / "tessdata")
        self.check_falls_back()

    @unittest.skipIf(not hasattr(os, "geteuid") or os.geteuid() == 0, "needs POSIX permissions and a user other than root")
    def test_a_read_only_root_falls_back(self) -> None:
        self.cache.mkdir(mode=0o500)
        self.addCleanup(os.chmod, self.cache, 0o700)
        self.check_falls_back()
        self.assertEqual(self.entries(), [])

    @unittest.skipIf(sys.platform == "win32", "symbolic links need privileges on Windows")
    def test_a_linked_root_is_refused(self) -> None:
        elsewhere = self.base / "elsewhere"
        elsewhere.mkdir()
        self.cache.symlink_to(elsewhere, target_is_directory=True)
        self.check_falls_back()
        self.assertEqual(list(elsewhere.iterdir()), [])

    def test_worker_processes_share_one_entry(self) -> None:
        jobs = [(str(self.cache), str(self.temp), str(self.tessdata), str(self.model))] * 16
        for method in ("fork", "spawn"):
            if method not in multiprocessing.get_all_start_methods():
                continue
            with self.subTest(method=method):
                with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context(method)) as pool:
                    made = set(pool.map(_worker, jobs))
                [entry] = self.entries()
                self.assertEqual(made, {str(self.cache / entry)})
                self.assertEqual((self.cache / entry / "made_up.traineddata").read_bytes(), BODY)
                self.assertEqual(self.temporary(), [])

    def test_another_worker_publishing_during_lookup_keeps_its_entry(self) -> None:
        configs = self.tessdata / "configs"
        entry = self.cache / f"{hashlib.sha256(BODY).hexdigest()[:32]}-{tesseract._configs_digest(configs)[:12]}-made_up"
        lexists = os.path.lexists

        def publish_on_lookup(path):
            if path == entry and not lexists(entry):
                # A concurrent worker finishes the atomic publication before this existence check.
                tesseract.shutil.copytree(configs, entry / "configs")
                (entry / "made_up.traineddata").write_bytes(BODY)
            return lexists(path)

        with mock.patch.object(tesseract.os.path, "lexists", side_effect=publish_on_lookup):
            with mock.patch.object(tesseract, "_remove", wraps=tesseract._remove) as remove:
                self.assertEqual(_find(self.tessdata, self.model).tessdata, entry)
                remove.assert_not_called()
        self.assertEqual(self.entries(), [entry.name])

    def test_workers_racing_on_an_empty_cache(self) -> None:
        # Each round starts from an empty cache, so the workers' first calls race to publish the entry.
        context = multiprocessing.get_context("fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn")
        jobs = [(str(self.cache), str(self.temp), str(self.tessdata), str(self.model))] * 8
        with ProcessPoolExecutor(8, mp_context=context) as pool:
            for round in range(5):
                if self.cache.exists():
                    tesseract.shutil.rmtree(self.cache)
                made = set(pool.map(_worker, jobs))
                self.assertEqual(len(made), 1, round)
                self.assertEqual(len(self.entries()), 1, round)
        self.assertEqual(self.temporary(), [])

    def test_a_killed_process_leaves_no_temporary_folder(self) -> None:
        script = textwrap.dedent(
            """
            import os, signal, sys, tempfile
            from pathlib import Path
            from heocr.ocr.tesseract import Tesseract
            tempfile.tempdir = sys.argv[1]
            engine = Tesseract.find(sys.argv[2:4], tessdata=Path(sys.argv[4]), model=sys.argv[5])
            print(engine.tessdata, flush=True)
            if sys.argv[6] == "kill":
                os.kill(os.getpid(), signal.SIGKILL)
            os._exit(0)
            """
        )
        ways = ["exit"] if sys.platform == "win32" else ["exit", "kill"]
        for way in ways:
            with self.subTest(way=way):
                done = subprocess.run(
                    [sys.executable, "-c", script, str(self.temp), *FAKE, str(self.tessdata), str(self.model), way],
                    cwd=ROOT, capture_output=True, text=True, timeout=120)
                self.assertTrue(done.stdout.strip(), done.stderr)
                self.assertEqual(self.temporary(), [])
                self.assertEqual([str(self.cache / name) for name in self.entries()], [done.stdout.strip()])

    def test_a_staging_folder_left_by_a_killed_copy_is_swept(self) -> None:
        self.cache.mkdir(mode=0o700)
        old = self.cache / ".staging-left"
        old.mkdir()
        (old / "made_up.traineddata").write_bytes(BODY[:10])
        recent = self.cache / ".staging-now"
        recent.mkdir()
        os.utime(old, (0, 0))
        _find(self.tessdata, self.model)
        self.assertFalse(old.exists())
        self.assertTrue(recent.exists())  # it may belong to a process that is copying now


if __name__ == "__main__":
    unittest.main()
