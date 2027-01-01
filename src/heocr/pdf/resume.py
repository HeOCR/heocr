"""CLI-only checkpoints at the PDF reader's page boundary.

An append-only, checksummed stream under an exclusive lock. A killed writer
can leave an incomplete tail, never a commit for a partially read page.
The stream contains private text. It is not a document interchange format.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import struct
import sys
import time
import zlib
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from heocr import models
from heocr.contract import time_up
from heocr.pdf import _page_data

MIN_PAGES = 10
LIFETIME = 7 * 86400
_HEADER = struct.Struct(">QI32s")
_current = ContextVar("pdf_checkpoints", default=None)
_LISTS = ("pages", "blocks", "unread", "form_fields")
_STATE = ("options", "components", "flags", "font_maps", "_route", "_pointed_evidence",
          "_ocr_error", "_number_error", "_rtl")
_ERRORS = (OSError, ValueError, TypeError, KeyError, OverflowError, zlib.error, RecursionError)


def _model_key(doc, options):
    """Include local overrides, installed released pins, and stock OCR data."""
    from heocr.ocr.tesseract import OcrUnavailable, Tesseract

    result = {}
    for name in ("ocr_model", "ocr_line_v6", "crnn_model", "nakdan_model", "handwriting",
                 "handwriting_segmenter", "hw_page_segmenter", "hw_page_reader", "form_templates",
                 "hw_nc_bundle", "tables_models", "ocr_old_print_model", "phone_model",
                 "ocr_numeric_lattice", "vlm_base", "vlm_adapter", "vlm_merged_dir"):
        value = options.get(name)
        if isinstance(value, (str, Path)) and value:
            path = Path(value)
            if path.is_file():
                result[name] = models.sha256_of(path)
            elif path.is_dir():
                result[name] = {str(p): models.sha256_of(p) for p in path.rglob("*") if p.is_file()}
    if doc._ocr_settings is None:
        return result
    for model in (models.MODELS | models.other_files()).values():
        # An installed reader is used only if it passes its published hash.
        # Track changes to its availability as well as its expected identity.
        for root in (models.cache_dir(), models.bundled_dir()):
            for stem in {model.name, model.public_id}:
                path = root / (stem + model.suffix)
                if path.is_file():
                    info = path.stat()
                    result[str(path)] = (model.sha256, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    for lang in {"heb", "eng", *doc._ocr_settings["lang"].split("+")}:
        try:
            result[lang] = Tesseract.find(cmd=doc._ocr_settings["cmd"], lang=lang).provenance()
        except OcrUnavailable:
            result[lang] = None
    return result


def _key(doc, options):
    from heocr import __version__

    evidence = [1, doc.sha256, __version__, doc.components, options, doc.options, _model_key(doc, options)]
    return hashlib.sha256(json.dumps(evidence, sort_keys=True, default=str).encode()).hexdigest()


def _root():
    return models.user_cache_dir() / "pdf-resume"


def _private(info, kind):
    return (kind(info.st_mode) and (os.name == "nt" or
            (info.st_uid == os.getuid() and not info.st_mode & 0o077)))


def _open(path, create):
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if path.is_symlink():
        raise OSError("unsafe checkpoint path")
    file = os.fdopen(os.open(path, flags | (os.O_CREAT if create else 0), 0o600), "r+b")
    try:
        info = os.fstat(file.fileno())
        if not _private(info, stat.S_ISREG) or info.st_nlink != 1:
            raise OSError("checkpoint is not private")
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not os.path.samestat(info, path.lstat()):
            raise OSError("checkpoint changed")
        return file
    except BaseException:
        file.close()
        raise


def _remove(file, path):
    # Compare the open inode under lock before unlinking. Windows requires
    # closing our handle before unlink, and denies deletion by a second owner.
    if os.path.samestat(os.fstat(file.fileno()), path.lstat()):
        if os.name == "nt":
            file.close()
        path.unlink()


def _expire():
    root = _root()
    try:
        if not _private(root.lstat(), stat.S_ISDIR):
            return
        cutoff = time.time() - LIFETIME
        for path in root.glob("*.pages"):
            if re.fullmatch(r"[a-f0-9]{64}\.pages", path.name):
                try:
                    if path.lstat().st_mtime < cutoff:
                        with _open(path, False) as file:
                            if os.fstat(file.fileno()).st_mtime < cutoff:
                                _remove(file, path)
                except OSError:
                    pass  # still active, or another read removed it
    except OSError:
        pass


@contextmanager
def command():
    run = _Run()
    token = _current.set(run)
    try:
        yield run
    finally:
        _current.reset(token)
        run.stop()


def restore(doc, pages, forms, digits):
    run = _current.get()
    if run is None or run.options is None or pages < MIN_PAGES or doc.format != "pdf" or time_up(doc):
        return None
    try:
        run.open(doc, forms, digits, pages)
    except _ERRORS as exc:
        run.disable(exc)
        return None
    return run


def _say(message):
    print(f"heocr: {message}", file=sys.stderr, flush=True)


class _Run:
    file = None
    options = None
    done = 0

    def prepare(self, args):
        self.stop()
        _expire()
        self.options = None if args.no_resume else vars(args)
        self.done = 0
        self.reading = False

    def open(self, doc, forms, digits, pages):
        root = _root()
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not _private(root.lstat(), stat.S_ISDIR):
            raise OSError("cache folder is not private")
        key = _key(doc, self.options)
        self.path = root / (key + ".pages")
        self.chain = bytes.fromhex(key)
        self.reading = True
        self.file = _open(self.path, True)
        self.forms, self.digits = forms, digits
        pending = {name: [] for name in _LISTS}
        images = {}
        size = os.fstat(self.file.fileno()).st_size
        if os.fstat(self.file.fileno()).st_mtime < time.time() - LIFETIME:
            size = 0
        end = 0
        while self.done < pages and end + _HEADER.size <= size:
            length, index, digest = _HEADER.unpack(self.file.read(_HEADER.size))
            if index != self.done or length > size - self.file.tell():
                break
            payload = self.file.read(length)
            if self._digest(payload) != digest:
                break
            try:
                rows, state, regions, radios, fonts = _page_data.unpack(payload)
                if len(rows["pages"]) != 1 or rows["pages"][0].index != index:
                    break
            except _ERRORS:
                break
            for name in _LISTS:
                pending[name].extend(rows[name])
            images.update(regions)
            self.chain = digest
            self.done += 1
            end = self.file.tell()
            last = state, radios, fonts
        self.file.seek(end)
        if end != os.fstat(self.file.fileno()).st_size:
            self.file.truncate()
        self.reading = False
        if self.done:
            for name, values in pending.items():
                getattr(doc, name).extend(values)
            doc._regions_read.update(images)
            state, forms.radios, fonts = last
            digits.fonts, digits.votes = fonts.fonts, fonts.votes
            for name in _STATE:
                setattr(doc, name, state[name])
            _say(f"restored pages 1–{self.done} of {pages} from {self.path}")
        self._position(doc)
        _say(f"keeping finished pages in {self.path} until success or seven days of inactivity. "
             "Run the same command to resume. Use --no-resume to read without saving pages.")

    def _digest(self, payload):
        # Bind the prefix to this input and these settings, even if a file
        # is renamed or records from different reads are spliced together.
        digest = hashlib.sha256(self.chain)
        digest.update(payload)
        return digest.digest()

    def _position(self, doc):
        self.offsets = {name: len(getattr(doc, name)) for name in _LISTS}
        self.regions = set(doc._regions_read)

    def save(self, doc, index):
        if not self.file or index != self.done or time_up(doc) or "time_limit_reached" in doc.flags:
            return
        try:
            rows = {name: getattr(doc, name)[n:] for name, n in self.offsets.items()}
            state = {name: getattr(doc, name) for name in _STATE}
            regions = {k: v for k, v in doc._regions_read.items() if k not in self.regions}
            payload = _page_data.pack((rows, state, regions, self.forms.radios, self.digits))
            self.chain = self._digest(payload)
            self.file.write(_HEADER.pack(len(payload), index, self.chain))
            self.file.write(payload)
            self.file.flush()
            os.fsync(self.file.fileno())
            self.done += 1
            self._position(doc)
        except _ERRORS as exc:
            self.disable(exc)

    def disable(self, exc):
        _say(f"cannot save further pages ({exc}). Continuing without checkpoints.")
        self.stop()

    def stop(self, complete=False):
        if self.file is None:
            return
        file, self.file = self.file, None
        try:
            with file:
                if self.reading:
                    _say(f"stopped restoring {self.path}. Run the same command to resume.")
                elif complete or not self.done:
                    _remove(file, self.path)
                    if not complete:
                        _say("no complete pages to save. Run the same command to start again.")
                else:
                    _say(f"pages 1–{self.done} saved in {self.path}. Run the same command to resume.")
        except OSError as exc:
            _say(f"check the saved pages at {self.path} ({exc})")
