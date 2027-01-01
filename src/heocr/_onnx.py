"""The single lazy import of ONNX Runtime for HeOCR."""

import os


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
