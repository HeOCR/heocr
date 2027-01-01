"""Stock Tesseract as an optional external program: the OCR route's baseline engine.

Tesseract (Apache-2.0) is never bundled. It is found as ``tesseract`` on the PATH, through
``HEOCR_TESSERACT``, or as passed by the caller. Without it the core still runs, and every
page that needed OCR is recorded as ``route_unavailable``.

Every run's provenance is recorded the way heocr-engine records it: the version string, the
executable's sha256, the sha256 of each ``.traineddata`` used, the language list and the
page segmentation mode. No local path enters the record.

Defaults (D2 plan, the lead's review):

- **Language:** ``heb`` only. ``heb+eng`` and other lists are an explicit user choice,
  because each one adds a model.
- **Page segmentation mode:** ``--psm 3``, fully automatic page segmentation without OSD.
  That is Tesseract's default for whole pages. Regions use the same mode, so a region
  with several lines is segmented too.
"""

from __future__ import annotations

import copy
import hashlib
from errno import errorcode
from math import isfinite
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from heocr.ocr import signs
from heocr.ocr.dates import join as join_dates
from heocr.ocr.wordorder import PAGE_LINES, is_hebrew, restore

DEFAULT_LANG = "heb"
DEFAULT_PSM = 3
RENDER_DPI = 300
TIMEOUT = 180.0
# OCR inputs are local temporary PNGs. Prefer a quick lossless encode.
_TEMP_PNG_COMPRESSION = 1
_LANG = re.compile(r"[A-Za-z0-9_]+(\+[A-Za-z0-9_]+)*")
_VERSION = re.compile(r"tesseract v?[A-Za-z0-9.+_~-]+")
_LIST_LANGS = re.compile(r'List of available languages in "(.+?)"')
_MAX_MODEL_BYTES = 500_000_000
AHEAD_BATCH = 64  # crops read ahead by one process


class OcrUnavailable(RuntimeError):
    """The OCR route cannot run here; the reason is recorded, never raised to the caller."""


class TesseractUnavailable(OcrUnavailable):
    """Tesseract itself is not here or does not start, whatever model was asked for."""


class ReadLater(Exception):
    """A step asked an ``Asking`` for a reading that is not there yet."""


@dataclass
class OcrWord:
    text: str
    bbox: list[float]  # pixels of the recognized image, top-left origin
    confidence: float
    unconfirmed: bool = False  # a number that no second reading bore out (``lone.confirm_lines``)
    inserted: bool = False  # put in by another step, which may have painted it out of the image: no second reader can see it
    marks_shown: bool = False  # its brackets and comparison signs are as the page shows them (heocr.ocr.signs)


@dataclass
class OcrLine:
    text: str
    bbox: list[float]  # pixels of the recognized image, top-left origin
    confidences: list[float] = field(default_factory=list)
    paragraph: tuple[str, str] = ("0", "0")  # Tesseract's (block, paragraph)
    words: list[OcrWord] = field(default_factory=list)  # in Tesseract's order; ``text`` is them joined
    numbers_replaced: int = 0  # words replaced by a second reading of numbers (pdf.reader)
    number_readings: list[dict] = field(default_factory=list)  # each replacement, both readings (pdf.reader)
    latin_runs_reread: int = 0  # English runs confirmed against a mixed Hebrew/English crop
    word_order_restored: bool = False  # Tesseract read the Hebrew line left to right (heocr.ocr.wordorder)
    marks_turned: Counter = field(default_factory=Counter)  # brackets and comparison signs set by their shape (heocr.ocr.signs)
    marks_unsure: int = 0  # comparison signs whose shape or place was not clear
    raised: tuple = ()  # raised numbers to check after layout (heocr.ocr.note_marks.look)
    # Both photo readings and the original word boxes, before the piece is placed on the page.
    comparison: tuple | None = field(default=None, compare=False, repr=False)


@dataclass
class OcrResult:
    lines: list[OcrLine]
    line_model_sha256: str | None = None

    @property
    def words(self) -> int:
        return sum(len(line.confidences) for line in self.lines)

    @property
    def mean_confidence(self) -> float | None:
        values = [c for line in self.lines for c in line.confidences]
        return round(sum(values) / len(values), 2) if values else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            read = 0
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                read += len(chunk)
                if read > _MAX_MODEL_BYTES:
                    raise OcrUnavailable(f"{path.name} is larger than expected")
                digest.update(chunk)
    except OSError as exc:
        raise _io_failure("could not read a tesseract component", exc) from exc
    return digest.hexdigest()


# Every Tesseract call runs on one thread, as a precaution. Tesseract can run its arithmetic on several,
# through OpenMP (Linux builds) or Apple's Accelerate framework (macOS builds), split according to the
# machine's load; one thread takes that out of the picture. heocr runs one Tesseract call at a time per
# document, so little speed is lost.
THREAD_ENV = {"OMP_THREAD_LIMIT": "1", "VECLIB_MAXIMUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def _env() -> dict[str, str]:
    return {**os.environ, **THREAD_ENV}


def _io_failure(action: str, exc: OSError) -> OcrUnavailable:
    return OcrUnavailable(f"{action} ({errorcode.get(exc.errno, type(exc).__name__)})")


Runner = Callable[[list[str], float], subprocess.CompletedProcess[bytes]]


def _default_runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, capture_output=True, timeout=timeout, check=False, env=_env())


_runner: Runner = _default_runner


def set_runner(run: Runner | None) -> Runner:
    """Install a process-local Tesseract runner and return the previous callable.

    Pass None to restore the stock subprocess runner. A wrapper can call the
    returned callable to delegate without recursion. Configure before concurrent
    OCR starts; spawned workers need their own configuration. The runner must
    return a CompletedProcess with bytes stdout/stderr and finish writing the
    requested output files before returning. It receives discovery commands too.
    """
    if run is not None and not callable(run):
        raise TypeError("Tesseract runner must be callable or None")
    global _runner
    previous = _runner
    _runner = _default_runner if run is None else run
    return previous


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    try:
        return _runner(cmd, timeout)
    except FileNotFoundError as exc:
        raise OcrUnavailable("tesseract not found") from exc
    except subprocess.TimeoutExpired as exc:
        raise OcrUnavailable("tesseract timed out") from exc
    except OSError as exc:
        raise _io_failure("could not start tesseract", exc) from exc


_model_files: ContextVar[ExitStack | None] = ContextVar("tesseract_model_files", default=None)


@contextmanager
def _temporary_models():
    """Remove the temporary model folders made in this scope when it ends.

    Models are normally staged once in the user's cache (``_cached_tessdata``) and nothing is left to remove. Only when
    that cache cannot be used does a call stage a temporary folder of its own; inside this scope that folder goes when
    the scope ends, outside it when the process ends.
    """
    with ExitStack() as files:
        token = _model_files.set(files)
        try:
            yield
        finally:
            _model_files.reset(token)


def _remove_folder(folder: Path, owner: int) -> None:
    # A forked child inherits its parent's handlers; only the process that made the folder may remove it.
    if os.getpid() == owner:
        shutil.rmtree(folder, True)


def _remove_at_exit(folder: Path) -> None:
    """Remove ``folder`` when this process ends. A multiprocessing worker leaves through ``os._exit``, which skips
    ``atexit`` but runs multiprocessing's finalizers, so the folder is registered with both."""
    import atexit

    owner = os.getpid()
    atexit.register(_remove_folder, folder, owner)
    util = sys.modules.get("multiprocessing.util")  # loaded already in any worker; do not import it for the rest
    if util is not None:
        util.Finalize(None, _remove_folder, args=(folder, owner), exitpriority=10)


# A model given by name or path runs from a tessdata folder of its own: the model, plus the installation's ``configs``,
# which Tesseract needs for TSV output once ``--tessdata-dir`` points elsewhere. That folder is made once per model and
# kept in the user's cache, ``$HEOCR_TESSDATA_CACHE`` or ``<user cache>/heocr/tessdata``, named by the model's sha256,
# a digest of the configs and the model's name. A new one is built in a ``.staging-`` folder beside it and renamed
# into place, so concurrent processes never see half a folder and one of them simply wins.
_STAGING = ".staging-"
_ASIDE = ".stale-"
_LEFTOVER_AGE = 24 * 3600  # a staging folder this old belongs to no process that is still copying
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]{0,63}")
_hashes: dict[tuple, str] = {}  # sha256 by (path, device, inode, size, mtime): each model is read once per process


def _sha256_of(path: Path) -> str:
    """``_sha256``, remembered while the file stays the same."""
    try:
        info = path.stat()
    except OSError as exc:
        raise _io_failure("could not read a tesseract component", exc) from exc
    key = (os.fspath(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    digest = _hashes.get(key)
    if digest is None:
        digest = _sha256(path)
        if len(_hashes) >= 1024:
            _hashes.clear()
        _hashes[key] = digest
    return digest


def _configs_digest(configs: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(configs.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(configs).as_posix().encode("utf-8") + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _cache_root() -> Path:
    configured = os.environ.get("HEOCR_TESSDATA_CACHE")
    if configured:
        return Path(configured).expanduser()
    from heocr.models import user_cache_dir

    return user_cache_dir() / "tessdata"


def _owned(info: os.stat_result) -> bool:
    return not hasattr(os, "getuid") or info.st_uid == os.getuid()


def _usable_root() -> Path | None:
    """The cache folder, made private to this user; None when it cannot be made, is a link or is someone else's."""
    root = _cache_root()
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = root.lstat()
        if not stat.S_ISDIR(info.st_mode) or not _owned(info):  # a link is not a folder to lstat
            return None
        if hasattr(os, "getuid") and info.st_mode & 0o077:
            os.chmod(root, 0o700)
    except OSError:
        return None
    return root


def _entry_ok(entry: Path, name: str, size: int, sha256: str) -> bool:
    """A staged folder is whole: ours, no links, the model of the right size and digest, and ``configs/tsv``."""
    try:
        info = entry.lstat()
        model = (entry / f"{name}.traineddata").lstat()
        if not (stat.S_ISDIR(info.st_mode) and _owned(info) and stat.S_ISREG(model.st_mode) and model.st_size == size):
            return False
        if not (stat.S_ISDIR((entry / "configs").lstat().st_mode) and stat.S_ISREG((entry / "configs" / "tsv").lstat().st_mode)):
            return False
        return _sha256_of(entry / f"{name}.traineddata") == sha256
    except (OSError, OcrUnavailable):
        return False


def _remove(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        path.unlink(missing_ok=True)
    else:
        shutil.rmtree(path, True)


def _sweep(root: Path) -> None:
    """Remove staging folders left by processes that were killed while copying."""
    cutoff = time.time() - _LEFTOVER_AGE
    try:
        for path in root.iterdir():
            if path.name.startswith((_STAGING, _ASIDE)) and path.lstat().st_mtime < cutoff:
                _remove(path)
    except OSError:
        pass


def _cached_tessdata(root: Path, model_path: Path, configs: Path, name: str) -> Path:
    sha256 = _sha256_of(model_path)
    size = model_path.stat().st_size
    label = name if _NAME.fullmatch(name) else hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]
    entry = root / f"{sha256[:32]}-{_configs_digest(configs)[:12]}-{label}"
    if os.path.lexists(entry):
        # Check the entry we actually found: another worker can publish between a miss and this lookup.
        if _entry_ok(entry, name, size, sha256):
            return entry
        aside = root / f"{_ASIDE}{os.getpid()}-{secrets.token_hex(6)}"
        try:
            os.rename(entry, aside)
        except FileNotFoundError:  # another process got there first
            pass
        else:
            _remove(aside)
    _sweep(root)
    staging = Path(tempfile.mkdtemp(prefix=_STAGING, dir=root))
    try:
        shutil.copyfile(model_path, staging / f"{name}.traineddata")
        shutil.copytree(configs, staging / "configs")
        try:
            os.rename(staging, entry)
        except OSError:  # FileExistsError, ENOTEMPTY or, on Windows, PermissionError: another process published it
            if not _entry_ok(entry, name, size, sha256):
                raise
    finally:
        if staging.exists():
            shutil.rmtree(staging, True)
    if not _entry_ok(entry, name, size, sha256):
        raise OSError(f"staged model folder {entry.name} is not whole")
    return entry


def _temporary_root() -> str:
    """The folder for temporary files that Tesseract opens, without symbolic links. On a Mac ``/tmp`` is a link, and
    some Tesseract builds cannot open a file by a path that starts with it. Windows keeps the path it was given: there
    a resolved path can turn into a network path."""
    root = tempfile.gettempdir()
    return root if os.name == "nt" else os.path.realpath(root)


def _temporary_tessdata(model_path: Path, configs: Path, name: str) -> Path:
    """A folder of this call's own, for when the cache cannot be used: removed with ``_temporary_models``'s scope, or
    when the process ends."""
    files = _model_files.get()
    if files is None:
        folder = Path(tempfile.mkdtemp(prefix="heocr-tessdata-", dir=_temporary_root()))
        _remove_at_exit(folder)
    else:
        folder = Path(files.enter_context(tempfile.TemporaryDirectory(prefix="heocr-tessdata-", dir=_temporary_root())))
    shutil.copyfile(model_path, folder / f"{name}.traineddata")
    shutil.copytree(configs, folder / "configs")
    return folder


def _private_tessdata(installation: Path, model_path: Path, name: str) -> Path:
    """A tessdata folder holding the model as ``<name>.traineddata``, plus the installation's ``configs`` for TSV output."""
    configs = installation / "configs"
    if not (configs / "tsv").is_file():
        raise OcrUnavailable("the Tesseract installation has no configs/tsv, needed for TSV output")
    root = _usable_root()
    if root is not None:
        try:
            return _cached_tessdata(root, model_path, configs, name)
        except OSError:
            pass  # a full or read-only cache: stage a temporary copy instead
    try:
        return _temporary_tessdata(model_path, configs, name)
    except OSError as exc:
        raise _io_failure("could not stage tesseract model files", exc) from exc


def check_settings(lang: str, psm: int) -> None:
    """Reject a malformed language list or an unsupported page segmentation mode early."""
    if not isinstance(lang, str) or not _LANG.fullmatch(lang) or len(set(lang.split("+"))) != len(lang.split("+")):
        raise ValueError(f"invalid Tesseract language list {lang!r}")
    if not isinstance(psm, int) or not 3 <= psm <= 13 or psm == 12:
        raise ValueError(f"unsupported page segmentation mode {psm}; use 3-11 or 13")


@dataclass
class Tesseract:
    cmd: list[str]
    photo_gray_otsu: bool = field(default=False, kw_only=True)
    tessdata: Path
    lang: str
    psm: int
    version: str
    executable_sha256: str
    models: dict[str, str]  # language -> sha256 of its traineddata
    timeout: float = TIMEOUT
    released: object = None  # the heocr.models.ReleasedModel in use, if any
    route: dict | None = None  # how a routed model was chosen (heocr.ocr.routes)
    failures: int = 0  # recognize() calls that failed or timed out (heocr.ocr.call_failures)
    hebrew_page: bool | None = None  # the page being read, by its own letters; None until it has been read
    read_marks: bool = False  # set brackets and comparison signs by their shape on the image (heocr.ocr.signs)
    _ahead: dict = field(default_factory=dict, repr=False, compare=False)  # readings made ahead (read_ahead); None: a failed batch

    @classmethod
    def find(
        cls,
        cmd: str | Sequence[str] | None = None,
        *,
        lang: str = DEFAULT_LANG,
        psm: int = DEFAULT_PSM,
        tessdata: str | os.PathLike[str] | None = None,
        timeout: float = TIMEOUT,
        model: str | None = None,
        local_pin: tuple[Path, str, str] | None = None,
    ) -> "Tesseract":
        """Find Tesseract, and the models for ``lang``.

        With ``model`` (a registered model name, or a ``.traineddata`` path), that model
        replaces ``lang``. It runs from a tessdata folder of its own holding the model and a copy of
        the installation's ``configs`` folder, which Tesseract needs for TSV output once
        ``--tessdata-dir`` points elsewhere (the R8b card's note). That folder is made once and kept
        in the user's cache (``_private_tessdata``).
        """
        check_settings(lang, psm)
        if cmd is None:
            cmd = os.environ.get("HEOCR_TESSERACT") or shutil.which("tesseract")
        if not cmd:
            raise TesseractUnavailable("tesseract not found")
        argv = [cmd] if isinstance(cmd, str) else list(cmd)
        try:
            version_out = _run([*argv, "--version"], timeout)
        except OcrUnavailable as exc:
            raise TesseractUnavailable(str(exc)) from exc
        lines = (version_out.stdout or version_out.stderr).decode("utf-8", "replace").splitlines()
        version = lines[0].strip() if lines else ""
        if version_out.returncode != 0 or not _VERSION.fullmatch(version):
            raise TesseractUnavailable("tesseract --version gave no version")
        if tessdata is None:
            tessdata = os.environ.get("TESSDATA_PREFIX")
        if tessdata is None:
            listing = _run([*argv, "--list-langs"], timeout)
            match = _LIST_LANGS.search((listing.stdout + listing.stderr).decode("utf-8", "replace"))
            if not match:
                raise OcrUnavailable("tesseract did not report its tessdata folder")
            tessdata = match.group(1)
        folder = Path(tessdata)
        released = None
        expected_sha256 = None
        if local_pin is not None:
            model_path, lang, expected_sha256 = local_pin
            check_settings(lang, psm)
            folder = _private_tessdata(folder, model_path, lang)
        elif model is not None:
            from heocr.models import ModelError, resolve

            try:
                model_path, lang, released = resolve(model)
            except ModelError as exc:
                raise OcrUnavailable(str(exc)) from exc
            folder = _private_tessdata(folder, model_path, lang)
            if released is not None:
                expected_sha256 = released.sha256
        models = {}
        for language in lang.split("+"):
            model = folder / f"{language}.traineddata"
            if not model.is_file():
                raise OcrUnavailable(f"no {language}.traineddata installed for tesseract")
            models[language] = _sha256_of(model)
        if expected_sha256 is not None and models.get(lang) != expected_sha256:
            raise OcrUnavailable(f"{lang}.traineddata changed or does not match the staged model pin")
        executable = shutil.which(argv[0]) or argv[0]
        executable_sha256 = _sha256_of(Path(executable)) if Path(executable).is_file() else "unknown"
        return cls(argv, folder, lang, psm, version, executable_sha256, models, timeout, released)

    def provenance(self) -> dict[str, str]:
        """Record components: versions and hashes only, no paths."""
        out = {
            "tesseract": self.version,
            "tesseract:executable_sha256": self.executable_sha256,
            "tesseract:lang": self.lang,
            "tesseract:psm": str(self.psm),
            "tesseract:threads": "1",
        }
        for language, sha in self.models.items():
            out[f"tesseract:{language}.traineddata"] = f"sha256:{sha}"
        if self.released is not None:
            if self.released.doi is not None:
                out[f"tesseract:{self.released.name}.doi"] = self.released.doi
            out[f"tesseract:{self.released.name}.licence"] = self.released.licence
            if self.released.hf_revision is not None:
                out[f"tesseract:{self.released.name}.hf_revision"] = self.released.hf_revision
        return out

    def recognize(self, image, dpi: int = RENDER_DPI, psm: int | None = None, thresholding: int | None = None) -> OcrResult:
        """Recognize a PIL image rendered at ``dpi``; lines in Tesseract's reading order, with word confidences.

        ``psm`` overrides the engine's page segmentation mode for this call (8 for a single word).
        ``thresholding`` sets Tesseract's ``thresholding_method`` for this call (2: Sauvola).
        A crop read ahead (``read_ahead``) is not read again.
        """
        if thresholding is None and (made := self.made_ahead(image, dpi, psm)) is not None:
            return made
        try:
            with tempfile.TemporaryDirectory(prefix="heocr-ocr-", dir=_temporary_root()) as temp:
                source = Path(temp) / "input.png"
                if self.photo_gray_otsu and image.mode != "L":
                    image = image.convert("L")
                image.save(source, dpi=(dpi, dpi), compress_level=_TEMP_PNG_COMPRESSION)
                base = Path(temp) / "result"
                done = self._recognize_call(source, base, dpi, psm,
                                            **({} if thresholding is None else {"thresholding": thresholding}))
                if done.returncode < 0:
                    raise OcrUnavailable(f"tesseract terminated by signal {-done.returncode}")
                if done.returncode:
                    if b"Image too large:" in done.stderr:
                        raise OcrUnavailable("tesseract rejected the image dimensions")
                    raise OcrUnavailable(f"tesseract failed with exit code {done.returncode}")
                tsv = base.with_suffix(".tsv")
                if not tsv.is_file():
                    raise OcrUnavailable("tesseract produced no TSV output" + self._tsv_config_cause())
                try:
                    result = parse_tsv(tsv.read_text(encoding="utf-8", errors="replace"))
                except ValueError as exc:
                    raise OcrUnavailable("tesseract produced invalid TSV output") from exc
                return self._in_reading_order(result, self.psm if psm is None else psm, image, self._markup(base, 1)[0])
        except OcrUnavailable:
            self.failures += 1
            raise
        except OSError as exc:
            self.failures += 1
            raise _io_failure("tesseract image or output I/O failed", exc) from exc

    def _markup(self, base: Path, count: int) -> list[list[str]]:
        """The words of each image in the hOCR output, which gives the boxes of their characters; empty when there is none."""
        path = base.with_suffix(".hocr")
        pages = signs.pages(path.read_text(encoding="utf-8", errors="replace")) if self.read_marks and path.is_file() else []
        return pages if len(pages) == count else [[]] * count

    def _in_reading_order(self, result: OcrResult, psm: int, image=None, markup=()) -> OcrResult:
        """The words of Hebrew lines Tesseract read left to right, put back in reading order (heocr.ocr.wordorder), dates it
        cut in two put together (heocr.ocr.dates), and brackets and comparison signs set by their shape (heocr.ocr.signs).

        A page read says whether the page is Hebrew, for itself and for the crops read after it; ``hebrew_page`` is
        cleared when a page starts. A crop read before it goes by its own letters."""
        own = is_hebrew(result.lines)
        if psm == DEFAULT_PSM and len(result.lines) >= PAGE_LINES:
            self.hebrew_page = own
        hebrew = own if self.hebrew_page is None else self.hebrew_page
        symbols = signs.symbols_of(result.lines, markup) if markup else {}
        if hebrew:
            restore(result.lines)
            join_dates(result.lines)
        if symbols:
            signs.restore(image, result.lines, symbols, hebrew)
        return result

    def _tsv_config_cause(self) -> str:
        """Why a call gave no TSV, when the tessdata folder shows it: without ``configs/tsv`` Tesseract exits with
        code 0 and writes plain text. A folder given through TESSDATA_PREFIX often holds only models."""
        if any((self.tessdata / name / "tsv").is_file() for name in ("configs", "tessconfigs")):
            return ""
        return ": the tessdata folder has no configs/tsv, which Tesseract needs for TSV output"

    def _recognize_call(self, source: Path, base: Path, dpi: int, psm: int | None,
                        thresholding: int | None = None) -> subprocess.CompletedProcess:
        if thresholding is None and self.photo_gray_otsu:
            thresholding = 0
        return _run(
            [
                *self.cmd,
                str(source),
                str(base),
                "--tessdata-dir",
                str(self.tessdata),
                "-l",
                self.lang,
                *([] if thresholding is None else ["-c", f"thresholding_method={thresholding}"]),
                "--psm",
                str(self.psm if psm is None else psm),
                "--dpi",
                str(dpi),
                *(["-c", "tessedit_create_hocr=1", "-c", "hocr_char_boxes=1"] if self.read_marks else []),
                "tsv",
            ],
            self.timeout,
        )

    def _ahead_key(self, image, dpi: int, psm: int | None) -> tuple:
        """All that a crop's reading depends on."""
        return (hashlib.sha256(image.tobytes()).digest(), image.mode, image.size, dpi, self.psm if psm is None else psm, self.hebrew_page)

    def made_ahead(self, image, dpi: int, psm: int | None) -> OcrResult | None:
        """The reading ``read_ahead`` made of a crop: a copy, as callers change a reading in place."""
        return copy.deepcopy(self._ahead.get(self._ahead_key(image, dpi, psm))) if self._ahead else None

    def read_ahead(self, crops) -> bool:
        """Read crops that ``recognize`` will be asked for, as (image, dpi, psm), many to one process: starting Tesseract
        takes longer than reading a small crop. ``recognize`` then answers from these readings, and a batch gives the same
        reading of a crop as a process of its own. A batch that fails leaves no reading and is no failed call:
        ``recognize`` reads its crops one by one, with its own errors. Returns whether anything was read."""
        groups: dict[tuple, dict] = {}
        for image, dpi, psm in crops:
            key = self._ahead_key(image, dpi, psm)
            if key not in self._ahead:
                groups.setdefault((dpi, key[4]), {})[key] = image
        found = False
        for (dpi, psm), images in groups.items():
            keys = list(images)
            for start in range(0, len(keys), AHEAD_BATCH):
                part = keys[start:start + AHEAD_BATCH]
                if len(part) < 2:
                    continue  # nothing to save
                try:
                    results = self.recognize_batch([images[key] for key in part], dpi, psm=psm)
                    if len(results) != len(part):
                        raise OcrUnavailable("tesseract read another number of crops")
                except (OcrUnavailable, OSError, ValueError):
                    self._ahead.update(dict.fromkeys(part))  # not tried again in a batch
                    continue
                self._ahead.update(zip(part, results, strict=True))
                found = True
        return found

    def recognize_line_batch(self, images, dpi: int) -> list[OcrResult]:
        """Read an ordered batch of single-line crops."""
        return self.recognize_batch(images, dpi, psm=7)

    def recognize_batch(self, images, dpi: int, *, psm: int) -> list[OcrResult]:
        """Read ordered crops in one process. The caller can retry a failed batch serially."""
        with tempfile.TemporaryDirectory(prefix="heocr-ocr-", dir=_temporary_root()) as temp:
            folder = Path(temp)
            if "\n" in temp or "\r" in temp:
                raise OcrUnavailable("tesseract cannot frame this path in an image list")
            images = list(images)
            paths = []
            sizes = []
            for index, image in enumerate(images):
                if self.photo_gray_otsu and image.mode != "L":
                    image = image.convert("L")
                path = folder / f"{index:03d}.png"
                image.save(path, dpi=(dpi, dpi), compress_level=_TEMP_PNG_COMPRESSION)
                paths.append(str(path))
                sizes.append(image.size)
            if not paths:
                return []
            source = folder / "images.txt"
            source.write_text("\n".join(paths) + "\n", encoding="utf-8", newline="\n")
            base = folder / "result"
            done = self._recognize_call(source, base, dpi, psm)
            tsv = base.with_suffix(".tsv")
            if done.returncode != 0 or not tsv.is_file():
                raise OcrUnavailable("tesseract line batch failed" + self._tsv_config_cause())
            results = _parse_line_batch(tsv.read_text(encoding="utf-8", errors="replace"), sizes)
            return [self._in_reading_order(result, psm, image, markup)
                    for result, image, markup in zip(results, images, self._markup(base, len(images)))]


class Asking:
    """Stands in for ``engine`` in a trial run of a step, to learn which crops the step will have read. It gives the readings
    made ahead, notes a crop that has none in ``wanted``, and raises ``ReadLater``: what follows depends on that reading."""

    def __init__(self, engine: Tesseract):
        self.engine, self.lang, self.wanted = engine, engine.lang, []

    def recognize(self, image, dpi: int = RENDER_DPI, psm: int | None = None) -> OcrResult:
        made = self.engine.made_ahead(image, dpi, psm)
        if made is None:
            self.wanted.append((image, dpi, psm))
            raise ReadLater
        return made

    def all_of(self, images, dpi: int, psm: int) -> None:
        """Ask for several crops that do not depend on each other."""
        missing = [image for image in images if self.engine.made_ahead(image, dpi, psm) is None]
        if missing:
            self.wanted.extend((image, dpi, psm) for image in missing)
            raise ReadLater


def read_wanted(engine, trial) -> None:
    """Read ahead what ``trial(asking)`` asks for, and what it asks for once it has that, until it asks for nothing more.
    ``trial`` must change nothing but copies, and go on with its next independent part after a ``ReadLater``."""
    if not isinstance(engine, Tesseract):
        return
    while True:
        asking = Asking(engine)
        trial(asking)
        if not asking.wanted or not engine.read_ahead(asking.wanted):
            return


def forget_ahead(*engines) -> None:
    """Drop the readings made ahead: the step they were made for is done."""
    for engine in engines:
        if isinstance(engine, Tesseract):
            engine._ahead.clear()


def _parse_line_batch(tsv: str, sizes: Sequence[tuple[int, int]]) -> list[OcrResult]:
    """Split a TSV only when its page headers bind every slot in order."""
    rows = tsv.splitlines()
    if not rows or rows[0].split("\t")[:2] != ["level", "page_num"]:
        raise OcrUnavailable("tesseract line batch has no TSV header")
    header = rows[0]
    pages: list[list[str]] = []
    for row in rows[1:]:
        columns = row.split("\t")
        if len(columns) < 12:
            raise OcrUnavailable("tesseract line batch has a malformed TSV row")
        if columns[0] == "1":
            if len(pages) == len(sizes) or columns[8:10] != list(map(str, sizes[len(pages)])):
                raise OcrUnavailable("tesseract line batch has an unexpected page size")
            pages.append([header])
        if not pages or columns[1] != str(len(pages)):
            raise OcrUnavailable("tesseract line batch pages are out of order")
        pages[-1].append(row)
    if len(pages) != len(sizes):
        raise OcrUnavailable("tesseract line batch has missing pages")
    try:
        return [parse_tsv("\n".join(page)) for page in pages]
    except ValueError as error:
        raise OcrUnavailable("tesseract line batch has invalid coordinates") from error


def parse_tsv(tsv: str) -> OcrResult:
    """Lines from Tesseract's TSV: words grouped by block, paragraph and line, in output order."""
    rows = tsv.splitlines()
    if not rows or rows[0].split("\t")[:2] != ["level", "page_num"]:
        raise ValueError("missing TSV header")
    lines: dict[tuple[str, str, str, str], OcrLine] = {}
    order: list[tuple[str, str, str, str]] = []
    for row in rows[1:]:
        cols = row.split("\t")
        if len(cols) < 12 or cols[0] != "5":
            continue
        text = cols[11].strip()
        if not text:
            continue
        key = (cols[1], cols[2], cols[3], cols[4])
        left, top, width, height = (float(v) for v in cols[6:10])
        try:
            conf = float(cols[10])
        except ValueError:
            conf = -1.0
        box = [left, top, left + width, top + height]
        if width < 0 or height < 0 or not all(map(isfinite, box)):
            raise ValueError("invalid TSV coordinates")
        if not isfinite(conf):
            conf = -1.0
        if key not in lines:
            lines[key] = OcrLine(text, box, [conf], (cols[2], cols[3]), [OcrWord(text, list(box), conf)])
            order.append(key)
        else:
            line = lines[key]
            line.text += " " + text
            line.bbox = [min(line.bbox[0], box[0]), min(line.bbox[1], box[1]), max(line.bbox[2], box[2]), max(line.bbox[3], box[3])]
            line.confidences.append(conf)
            line.words.append(OcrWord(text, list(box), conf))
    return OcrResult([lines[k] for k in order])
