"""A weightless ONNX model written byte by byte: one Identity node, float32 [1, 1, H, W] in and out.

It stands in for a trained model file in tests (no `onnx` package needed, nothing downloaded). As a line segmenter
(`heocr.handwriting_page.HeocrSegmenter`) it calls every inked pixel a line pixel.
"""


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _field(number: int, payload: bytes | str | int) -> bytes:
    if isinstance(payload, int):
        return _varint(number << 3) + _varint(payload)
    data = payload.encode() if isinstance(payload, str) else payload
    return _varint(number << 3 | 2) + _varint(len(data)) + data


def _tensor_value(name: str) -> bytes:
    """ValueInfoProto: float32 [1, 1, height, width] with symbolic height and width."""
    dims = (_field(1, _field(1, 1)), _field(1, _field(1, 1)), _field(1, _field(2, "height")),
            _field(1, _field(2, "width")))
    tensor = _field(1, 1) + _field(2, b"".join(dims))  # elem_type FLOAT, shape
    return _field(1, name) + _field(2, _field(1, tensor))


def identity_model(input_name: str = "pixels", output_name: str = "lines") -> bytes:
    node = _field(1, input_name) + _field(2, output_name) + _field(3, "identity") + _field(4, "Identity")
    graph = (_field(1, node) + _field(2, "invented-identity") + _field(11, _tensor_value(input_name))
             + _field(12, _tensor_value(output_name)))
    opset = _field(1, "") + _field(2, 13)
    return _field(1, 7) + _field(2, "heocr-tests") + _field(7, graph) + _field(8, opset)
