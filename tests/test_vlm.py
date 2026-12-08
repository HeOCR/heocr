"""The whole-page route with invented input and a deterministic model boundary."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from heocr import VlmConfig, extract
from heocr.cli import main
from heocr.ocr.vlm import MODEL_ID, VlmReader, _verified_adapter
from heocr.table_export import table_grid
from tests.synth.pdf import PdfPage, lines_block, make_pdf

MODEL_HASH = "f" * 64
ANSWER = ('מסמך לדוגמה &amp; נספח\n\n<table dir="rtl"><tr><th rowspan="2">שם</th>'
          '<td colspan="2">סכום<br>בשקלים</td></tr><tr><td>17</td><td></td></tr></table>\n\nסוף')


def image_bytes(fmt="PNG", pages=1):
    frame = Image.new("RGB", (220, 300), "white")
    ImageDraw.Draw(frame).rectangle((15, 15, 80, 22), fill="black")
    stream = BytesIO()
    frame.save(stream, format=fmt, save_all=pages > 1, append_images=[frame] * (pages - 1))
    return stream.getvalue()


def load_stub(reader, doc):
    reader.model = object()


class WholePageVlmTest(unittest.TestCase):
    config = VlmConfig("private-base", "private-adapter", MODEL_HASH, device="cpu")

    def test_explicit_opt_in_preserves_pages_text_tables_and_spans(self):
        with patch.object(VlmReader, "_load", autospec=True, side_effect=load_stub) as load:
            with patch.object(VlmReader, "_generate", return_value=(ANSWER, True)) as generate:
                doc = extract(image_bytes("TIFF", pages=2), ocr_model="heavy-documents", vlm=self.config,
                              repairs=False)
        load.assert_called_once()
        self.assertEqual(generate.call_count, 2)
        record = doc.to_dict()
        self.assertEqual(record["schema"], "heocr_document.v1")
        self.assertEqual(record["options"]["ocr"]["model"], MODEL_ID)
        self.assertEqual([p["route"] for p in record["pages"]], ["vlm", "vlm"])
        self.assertEqual([b.kind for b in doc.blocks], ["text", "table", "text"] * 2)
        self.assertEqual(doc.blocks[0].text, "מסמך לדוגמה & נספח")
        self.assertEqual(record["blocks"][1]["cells"][1][0], {"text": "", "flags": ["merged_above"]})
        self.assertEqual(table_grid(doc.blocks[1]),
                         ([["שם", "סכום\nבשקלים", ""], ["", "17", ""]], [(0, 0, 2, 1), (0, 1, 1, 2)]))
        self.assertTrue(all(b["ocr"]["status"] == "unverified" for b in record["blocks"]))
        self.assertNotIn("private-adapter", doc.to_json())
        self.assertEqual(doc.unread, [])

    def test_pdf_with_text_layer_still_sees_raster_and_reports_disagreement(self):
        pdf = make_pdf([PdfPage(lines_block(["שדה שלא זוהה"]))])
        with patch.object(VlmReader, "_load", autospec=True, side_effect=load_stub):
            with patch.object(VlmReader, "_generate", return_value=("שדה", True)) as generate:
                doc = extract(pdf, vlm=self.config, repairs=False)
        self.assertEqual(generate.call_args.args[0].mode, "RGB")
        self.assertEqual(doc.to_dict()["pages"][0]["coverage"]["status"], "partial")
        self.assertIn("vlm_text_layer_disagreement", {u.reason for u in doc.unread})
        self.assertEqual(doc.blocks[0].text, "שדה")

    def test_truncation_and_invalid_markup_keep_the_read_prefix(self):
        malformed = "כותרת\n\n<table><tr><td>נתון"
        with patch.object(VlmReader, "_load", autospec=True, side_effect=load_stub):
            with patch.object(VlmReader, "_generate", return_value=(malformed, False)):
                doc = extract(image_bytes(), vlm=self.config, repairs=False)
        self.assertEqual({u.reason for u in doc.unread}, {"vlm_truncated", "vlm_invalid_markup"})
        self.assertIn("נתון", doc.text)
        self.assertEqual(doc.to_dict()["pages"][0]["coverage"]["status"], "partial")

    def test_default_does_not_load_vlm_and_unavailable_route_is_visible(self):
        with patch.object(VlmReader, "_load", side_effect=ImportError) as load:
            normal = extract(image_bytes(), ocr=False)
            load.assert_not_called()
            heavy = extract(image_bytes(), vlm=self.config)
            load.assert_called_once()
        self.assertNotEqual(normal.pages[0].route, "vlm")
        self.assertEqual(heavy.to_dict()["unread"][0]["reason"], "vlm_unavailable")

    def test_page_limit_and_generation_failure(self):
        with patch.object(VlmReader, "_load", autospec=True, side_effect=load_stub):
            with patch.object(VlmReader, "_generate", side_effect=RuntimeError):
                doc = extract(image_bytes("TIFF", pages=2), vlm=self.config, max_pages=1)
        self.assertEqual(doc.to_dict()["document"]["page_count"], 2)
        self.assertEqual({u.reason for u in doc.unread}, {"page_limit", "vlm_inference_failed"})

    def test_auto_device_prefers_cuda_and_loads_the_adapter_strictly(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
                                bfloat16=object(), __version__="test")
        processor = Mock()
        base_model = Mock()
        transformers = SimpleNamespace(AutoProcessor=Mock(), AutoModelForImageTextToText=Mock(), __version__="test")
        transformers.AutoProcessor.from_pretrained.return_value = processor
        transformers.AutoModelForImageTextToText.from_pretrained.return_value = base_model
        peft = SimpleNamespace(PeftModel=Mock(), __version__="test")
        with TemporaryDirectory() as temp:
            base = Path(temp)
            (base / "config.json").write_text('{"model_type":"qwen3_vl"}', encoding="utf-8")
            config = VlmConfig(base, base, MODEL_HASH)
            with patch.dict("sys.modules", {"torch": torch, "transformers": transformers, "peft": peft}):
                with patch("heocr.ocr.vlm._verified_adapter", return_value=(base, MODEL_HASH)):
                    with patch.object(VlmReader, "_generate", return_value=("דוגמה", True)):
                        record = extract(image_bytes(), vlm=config).to_dict()
        self.assertEqual(record["options"]["ocr"]["device"], "cuda")
        self.assertIs(transformers.AutoModelForImageTextToText.from_pretrained.call_args.kwargs["dtype"], torch.bfloat16)
        base_model.to.assert_called_once_with("cuda")
        peft.PeftModel.from_pretrained.assert_called_once_with(base_model.to.return_value, base, local_files_only=True,
                                                              strict_adapter_check="error")

    def test_cli_opt_in(self):
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr:
            source = Path(temp) / "invented.png"
            source.write_bytes(image_bytes())
            with patch.object(VlmReader, "_load", autospec=True, side_effect=load_stub):
                with patch.object(VlmReader, "_generate", return_value=(ANSWER, True)):
                    code = main([str(source), "-f", "json", "--no-repairs", "--ocr-model", "heavy-documents",
                                 "--vlm-base", temp, "--vlm-adapter", temp,
                                 "--vlm-adapter-sha256", MODEL_HASH, "--vlm-device", "cpu"])
        self.assertEqual(code, 0, stderr.getvalue())
        self.assertEqual(json.loads(stdout.getvalue())["blocks"][1]["kind"], "table")

    def test_local_and_explicit_hub_adapters_use_verified_files(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            meta = b'{"peft_type":"LORA","task_type":"CAUSAL_LM"}'
            weights = b"invented adapter bytes"
            (root / "adapter_config.json").write_bytes(meta)
            (root / "adapter_model.safetensors").write_bytes(weights)
            digest = sha256(weights).hexdigest()
            meta_digest = sha256(meta).hexdigest()
            self.assertEqual(_verified_adapter(VlmConfig(root, root, digest)), (root, meta_digest))
            with self.assertRaisesRegex(ValueError, "verification failed"):
                _verified_adapter(VlmConfig(root, root, MODEL_HASH))
            with self.assertRaisesRegex(ValueError, "COMMIT"):
                VlmConfig(root, "hf://example/adapter@main", digest, meta_digest)
            calls = []
            hub, utils = ModuleType("huggingface_hub"), ModuleType("huggingface_hub.utils")
            utils.HfHubHTTPError = type("HfHubHTTPError", (OSError,), {})

            def download(repo, filename, *, revision, headers):
                calls.append((repo, filename, revision))
                return str(root / filename)

            hub.hf_hub_download = download
            revision = "0" * 40
            with patch.dict("sys.modules", {"huggingface_hub": hub, "huggingface_hub.utils": utils}):
                remote = VlmConfig(root, f"hf://example/adapter@{revision}", digest, meta_digest)
                self.assertEqual(_verified_adapter(remote), (root, meta_digest))
            self.assertEqual(calls, [("example/adapter", "adapter_config.json", revision),
                                     ("example/adapter", "adapter_model.safetensors", revision)])
