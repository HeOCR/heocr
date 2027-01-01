"""The single lazy import of ONNX Runtime for HeOCR."""

import os
import sys
from functools import lru_cache


@lru_cache(maxsize=1)
def _pressure_relief():
    """Apple's allocator can keep even very large freed arrays resident."""
    if sys.platform == "darwin":
        try:
            import ctypes

            release = ctypes.CDLL(None).malloc_zone_pressure_relief
            release.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
            release.restype = ctypes.c_size_t
            return release
        except (ImportError, AttributeError, OSError):
            pass
    return None


def release_workspace() -> None:
    """Offer unused buffers back to macOS between large page operations."""
    if (release := _pressure_relief()) is not None:
        release(None, 0)


def use_arena() -> bool:
    """A session arena would keep the temporary buffers live across these calls."""
    return _pressure_relief() is None


def runtime():
    """Turn off telemetry in this process before ONNX Runtime creates its environment.

    The 1DS uploader can start on import. The Python switch alone is too late
    for its first event. Also call the switch for older Windows providers and
    for applications that already loaded the runtime before calling HeOCR.
    """
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import onnxruntime

    onnxruntime.disable_telemetry_events()
    return onnxruntime


def allocation_failed(exc: Exception) -> bool:
    """ONNX Runtime can wrap C++ allocation failures in a provider exception."""
    if isinstance(exc, MemoryError):
        return True
    if not type(exc).__module__.startswith("onnxruntime."):
        return False
    return "std::bad_alloc" in str(exc) or "Failed to allocate memory" in str(exc)
