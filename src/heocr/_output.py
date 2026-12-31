"""Publish each completed export in one rename."""

from __future__ import annotations

import errno
import io
import os
import secrets
import stat
from pathlib import Path


def write_output(path: Path, content: str | bytes) -> None:
    """Keep a previous result intact until writing and closing its replacement succeed."""
    try:
        original = path.stat()
    except FileNotFoundError:
        original = None
    if original is not None:
        if not stat.S_ISREG(original.st_mode):  # e.g. a named pipe or /dev/stdout
            if isinstance(content, bytes):
                path.write_bytes(content)
            else:
                path.write_text(content, encoding="utf-8")
            return
        if not os.access(path, os.W_OK):  # a writable directory alone must not grant permission
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
    if path.is_symlink():
        path = path.resolve()  # update the file the link names, leaving the link in place

    # In the same directory for an atomic rename. Keep existing private files
    # private throughout the write. New files use the caller's usual umask.
    temp = path.with_name(f".heocr-{secrets.token_hex(12)}.tmp")
    binary = isinstance(content, bytes)

    def create(name, flags):
        return os.open(name, flags, 0o600 if original is not None else 0o666)

    opened = io.open(temp, "xb" if binary else "x", encoding=None if binary else "utf-8", opener=create)
    try:
        with opened as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if original is not None:
            temp.chmod(original.st_mode & 0o777)
        temp.replace(path)
    except BaseException as exc:
        temp.unlink(missing_ok=True)
        if isinstance(exc, OSError) and exc.filename is None:
            exc.filename = str(path)
        raise
