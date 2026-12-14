"""Temporary model folders are removed in worker processes and when the command line is ended by SIGTERM.

Models are staged once in a cache (tests/test_tessdata_cache.py); a temporary folder per call is the fallback for a cache
that cannot be used, so every test here runs with one that cannot be made."""
import contextlib
import hashlib
import io
import multiprocessing
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
from pathlib import Path
from unittest import mock

from heocr.cli import main
from heocr.ocr.tesseract import Tesseract
from tests.test_ocr import FAKE

ROOT = Path(__file__).resolve().parent.parent


def _stage(base: Path) -> Tesseract:
    """An engine on a made-up model, made the direct way (mkdtemp), which is the one that needs the exit handlers: the
    cache folder would be inside a file, so it cannot be made."""
    (base / "a-file").write_text("", encoding="utf-8")
    os.environ["HEOCR_TESSDATA_CACHE"] = str(base / "a-file" / "tessdata")
    tessdata = base / "tessdata"
    (tessdata / "configs").mkdir(parents=True, exist_ok=True)
    (tessdata / "configs" / "tsv").write_text("", encoding="utf-8")
    model = tessdata / "made_up.traineddata"
    model.write_bytes(b"made-up model")
    return Tesseract.find(FAKE, tessdata=tessdata, local_pin=(model, "made_up", hashlib.sha256(model.read_bytes()).hexdigest()))


def _worker(args: tuple[str, str]) -> str:
    temp, base = args
    tempfile.tempdir = temp
    return str(_stage(Path(tempfile.mkdtemp(dir=base))).tessdata)  # each worker writes a model of its own


def _leftovers(temp: str) -> list[str]:
    return sorted(p.name for p in Path(temp).glob("heocr-*"))


class WorkerFoldersTest(unittest.TestCase):
    def check(self, method: str, executor: bool) -> None:
        if method not in multiprocessing.get_all_start_methods():
            self.skipTest(f"no {method} start method")
        context = multiprocessing.get_context(method)
        with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryDirectory() as base:
            jobs = [(temp, base)] * 4
            if executor:
                from concurrent.futures import ProcessPoolExecutor

                with ProcessPoolExecutor(2, mp_context=context) as pool:
                    made = list(pool.map(_worker, jobs))
            else:
                pool = context.Pool(2)
                made = pool.map(_worker, jobs)
                pool.close()  # not terminate(), which ends workers with SIGTERM
                pool.join()
            self.assertEqual(len(made), 4)
            self.assertEqual(_leftovers(temp), [])

    def test_fork_pool(self) -> None:
        self.check("fork", False)

    def test_fork_executor(self) -> None:
        self.check("fork", True)

    def test_spawn_pool(self) -> None:
        self.check("spawn", False)

    def test_spawn_executor(self) -> None:
        self.check("spawn", True)

    @unittest.skipUnless(hasattr(os, "fork"), "needs fork")
    def test_forked_child_leaves_its_parents_folder(self) -> None:
        # In a process of its own: the child runs every exit handler it inherits, and only this module's may be there.
        script = textwrap.dedent(
            """
            import os, sys, tempfile
            from pathlib import Path
            from tests.test_temp_folders import _stage
            tempfile.tempdir = sys.argv[1]
            engine = _stage(Path(sys.argv[2]))
            pid = os.fork()
            if pid == 0:
                sys.exit(0)
            os.waitpid(pid, 0)
            print(engine.tessdata.is_dir())
            """
        )
        with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryDirectory() as base:
            done = subprocess.run([sys.executable, "-c", script, temp, base], cwd=ROOT, capture_output=True, text=True, timeout=60)
            self.assertEqual(done.stdout.strip(), "True", done.stderr)
            self.assertEqual(_leftovers(temp), [])


class CommandLineSignalTest(unittest.TestCase):
    def test_main_works_off_the_main_thread(self) -> None:
        # signal.signal raises ValueError there; main must carry on and leave the handler alone
        before = signal.getsignal(signal.SIGTERM)
        codes = []

        def run() -> None:
            try:
                main(["--version"])
            except SystemExit as exit:
                codes.append(exit.code)

        with contextlib.redirect_stdout(io.StringIO()):
            thread = threading.Thread(target=run)
            thread.start()
            thread.join()
        self.assertEqual(codes, [0])
        self.assertEqual(signal.getsignal(signal.SIGTERM), before)

    def test_main_leaves_a_handler_the_program_set(self) -> None:
        own = lambda signum, frame: None  # noqa: E731
        before = signal.signal(signal.SIGTERM, own)
        self.addCleanup(signal.signal, signal.SIGTERM, before)
        with mock.patch("heocr.cli._main", side_effect=lambda argv: signal.getsignal(signal.SIGTERM)):
            self.assertIs(main([]), own)

    def test_main_restores_the_handler(self) -> None:
        before = signal.getsignal(signal.SIGTERM)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            main(["--version"])
        self.assertEqual(signal.getsignal(signal.SIGTERM), before)

    @unittest.skipIf(sys.platform == "win32", "SIGTERM cannot be caught on Windows")
    def test_sigterm_exits_143_and_removes_folders(self) -> None:
        script = textwrap.dedent(
            """
            import sys, tempfile, time
            from pathlib import Path
            from unittest import mock
            from heocr.cli import main
            from tests.test_temp_folders import _stage
            tempfile.tempdir = sys.argv[1]

            def slow(*args, **kwargs):
                _stage(Path(sys.argv[2]))
                print("ready", flush=True)
                time.sleep(60)

            with mock.patch("heocr.cli.extract", slow):
                raise SystemExit(main(["page.png", "--format", "text", "-o", sys.argv[3]]))
            """
        )
        with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryDirectory() as base:
            proc = subprocess.Popen(
                [sys.executable, "-c", script, temp, base, str(Path(base) / "out.txt")], cwd=ROOT,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                self.assertEqual(proc.stdout.readline().strip(), "ready")
                self.assertEqual(len(_leftovers(temp)), 1)
                proc.send_signal(signal.SIGTERM)
                err = proc.communicate(timeout=60)[1]
            finally:
                proc.kill()
            self.assertEqual(proc.returncode, 143)
            self.assertNotIn("Traceback", err)
            self.assertEqual(_leftovers(temp), [])


if __name__ == "__main__":
    unittest.main()
