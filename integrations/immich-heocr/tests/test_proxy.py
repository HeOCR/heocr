import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import numpy as np
from PIL import Image
from starlette.testclient import TestClient

import proxy
from reader import Reader, detection_score, pieces


def preview():
    data = io.BytesIO()
    Image.new("RGB", (400, 200), "white").save(data, format="PNG")
    return data.getvalue()


def request_parts(data, detection=0.5, recognition=0.8):
    config = {
        "detection": {"modelName": "PP-OCRv5_mobile", "options": {"minScore": detection, "maxResolution": 200}},
        "recognition": {"modelName": "PP-OCRv5_mobile", "options": {"minScore": recognition}},
    }
    return {"entries": (None, json.dumps({"ocr": config})), "image": ("blob", data)}


class TestAdapter(unittest.TestCase):
    def setUp(self):
        self.stock = Mock(return_value=httpx.Response(201, json={"clip": [0.25]}))
        self.reader = Reader.__new__(Reader)
        self.reader.detector = Mock()
        self.reader.detector.probabilities.return_value = np.full((50, 100), 0.75), (2, 2)
        self.reader.reader = Mock()
        self.reader.reader.read_many.return_value = [SimpleNamespace(text="שלום עולם", confidence=0.875)]
        app = proxy.create_app(lambda: self.reader, httpx.MockTransport(self.stock))
        self.client = self.enterContext(TestClient(app))

    def test_ping_and_prediction(self):
        self.assertEqual(self.client.get("/ping").text, "pong")
        with patch.object(pieces, "pieces_in", return_value=[pieces.Piece((100, 50), 100, 50, 0)]):
            response = self.client.post("/predict", files=request_parts(preview()))
        self.assertEqual(response.json(), {
            "imageWidth": 400, "imageHeight": 200,
            "ocr": {"text": ["שלום עולם"], "box": [0.25, 0.25, 0.75, 0.25, 0.75, 0.75, 0.25, 0.75],
                    "boxScore": [0.75], "textScore": [0.875]},
        })
        self.assertEqual(self.reader.detector.probabilities.call_args.args[0].size, (200, 100))
        self.stock.assert_not_called()

    def test_thresholds_or_missing_confidence_omit_whole_record(self):
        for detection, recognition, score in [(0.8, 0, 0.99), (0, 0.95, 0.9), (0, 0, None)]:
            with self.subTest(detection=detection, recognition=recognition):
                lines = [] if detection else [SimpleNamespace(text="שלום", confidence=score)]
                self.reader.reader.read_many.return_value = lines
                with patch.object(pieces, "pieces_in", return_value=[pieces.Piece((50, 20), 60, 20, 0)]):
                    response = self.client.post("/predict", files=request_parts(preview(), detection, recognition))
                self.assertEqual(response.json()["ocr"], {"box": [], "boxScore": [], "text": [], "textScore": []})

    def test_only_foreground_in_rotated_polygon_contributes(self):
        values = np.zeros((5, 5))
        values[0, 0] = 1
        values[2, 2:4] = [0.5, 0.75]
        diamond = [(0, 2), (2, 0), (4, 2), (2, 4)]
        self.assertEqual(detection_score(values, diamond), 0.625)
        self.assertIsNone(detection_score(np.zeros_like(values), diamond))

    def test_malformed_or_oversized_input_stays_local(self):
        missing = request_parts(preview())
        del missing["image"]
        for files in (missing, request_parts(b"broken"), request_parts(preview(), detection=-0.1)):
            self.assertEqual(self.client.post("/predict", files=files).status_code, 422)
        with patch.object(proxy, "LIMIT", 5):
            self.assertEqual(self.client.post("/predict", content=b"123456").status_code, 413)
        self.stock.assert_not_called()

    def test_non_ocr_multipart_is_byte_preserving(self):
        for task in ({"clip": {"textual": {}}}, {"facial-recognition": {}}, {"ocr": {}, "clip": {}}):
            files = {"entries": (None, json.dumps(task)), "image": ("blob", b"\x00\xfe"), "text": (None, "שלום")}
            response = self.client.post("/predict?x=1", files=files, headers={"Authorization": "private"})
            self.assertEqual(response.status_code, 201)
            self.assertEqual(response.json(), {"clip": [0.25]})
            sent = self.stock.call_args.args[0]
            self.assertEqual(str(sent.url), "http://immich-machine-learning:3003/predict?x=1")
            self.assertEqual(sent.content, response.request.content)
            self.assertEqual(sent.headers["content-type"], response.request.headers["content-type"])
            self.assertNotIn("authorization", sent.headers)
        self.reader.detector.probabilities.assert_not_called()

    def test_proxy_preserves_failure_and_handles_disconnect(self):
        self.stock.return_value = httpx.Response(429, content=b"busy", headers={"retry-after": "3"})
        response = self.client.get("/other")
        self.assertEqual((response.status_code, response.content, response.headers["retry-after"]), (429, b"busy", "3"))
        self.stock.side_effect = httpx.ConnectError("private details")
        response = self.client.get("/")
        self.assertEqual((response.status_code, response.text), (502, "Stock ML unavailable"))


if __name__ == "__main__":
    unittest.main()
