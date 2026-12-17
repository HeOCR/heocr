"""The automatic VLM pass: used only on a CUDA GPU with its models already here, and only on pages with a table."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from heocr.contract import Block
from heocr.ocr import vlm
from heocr.ocr.vlm import ARMS, MODES, VlmConfig, VlmReader, auto_config, read_pages

from tests.test_vlm import TABLE, heocr_doc, stub_load, tiff

LIGHT = ARMS[MODES["light"]]


def snapshot(root, repo, revision, shards=("model-1.safetensors",)):
    """A complete model snapshot in a fake hub cache: config, weight index and shards (empty files)."""
    path = Path(root) / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {f"w{i}": s for i, s in enumerate(shards)}}))
    for shard in shards:
        (path / shard).write_bytes(b"")
    return path


def adapter_dir(root):
    path = Path(root) / "adapter"
    path.mkdir()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        (path / name).write_bytes(b"")
    return path


def fake_torch(cuda=True, gib=24):
    props = SimpleNamespace(total_memory=int(gib * 2**30), name="GPU")
    return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda, get_device_properties=lambda i: props))


def specs(*present):
    return lambda name, *args: object() if name in present else None


class AutoConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.env = patch.dict(os.environ, {"HF_HUB_CACHE": self.tmp.name}, clear=False)
        self.env.start()
        os.environ.pop("HEOCR_VLM", None)
        os.environ.pop("HEOCR_VLM_ADAPTER", None)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def light_ready(self):
        base = snapshot(self.tmp.name, LIGHT.base_model, LIGHT.base_revision)
        os.environ["HEOCR_VLM_ADAPTER"] = str(adapter_dir(self.tmp.name))
        return base

    def test_without_models_torch_is_never_looked_for(self):
        asked = []
        with patch.object(vlm.importlib.util, "find_spec", side_effect=lambda name, *a: asked.append(name)):
            self.assertIsNone(auto_config())
        self.assertNotIn("torch", asked)

    def test_light_on_a_cuda_gpu_with_enough_memory(self):
        base = self.light_ready()
        with patch.object(vlm.importlib.util, "find_spec", side_effect=specs("torch", "transformers", "peft")), \
                patch.dict(sys.modules, {"torch": fake_torch(gib=24)}):
            config = auto_config()
        self.assertEqual((config.arm, config.device, config.tables_only), (MODES["light"], "cuda", True))
        self.assertEqual(Path(config.base), base)

    def test_light_uses_only_the_complete_pinned_cache_unless_overridden(self):
        snapshot(self.tmp.name, LIGHT.base_model, LIGHT.base_revision)
        repo, revision = LIGHT.hub.removeprefix("hf://").split("@")
        root = Path(self.tmp.name) / ("models--" + repo.replace("/", "--")) / "snapshots"
        adapter = adapter_dir(self.tmp.name)
        root.mkdir(parents=True)
        adapter.rename(root / "wrong-revision")
        with patch.object(vlm.importlib.util, "find_spec", side_effect=specs("torch", "transformers", "peft")), \
                patch.dict(sys.modules, {"torch": fake_torch(gib=22)}):
            self.assertIsNone(auto_config())
            folder = (root / "wrong-revision").rename(root / revision)
            config = auto_config()
            self.assertEqual((config.adapter, config.arm, config.tables_only), (folder, MODES["light"], True))
            os.environ["HEOCR_VLM_ADAPTER"] = str(adapter)
            self.assertIsNone(auto_config())
            self.assertEqual(adapter_dir(self.tmp.name), auto_config().adapter)
            del os.environ["HEOCR_VLM_ADAPTER"]
            (folder / "adapter_model.safetensors").unlink()
            self.assertIsNone(auto_config())

    def test_not_on_cpu_a_small_gpu_or_when_turned_off(self):
        self.light_ready()
        found = specs("torch", "transformers", "peft")
        for torch, env in ((fake_torch(cuda=False), {}), (fake_torch(gib=16), {}), (fake_torch(), {"HEOCR_VLM": "off"})):
            with patch.object(vlm.importlib.util, "find_spec", side_effect=found), \
                    patch.dict(sys.modules, {"torch": torch}), patch.dict(os.environ, env):
                self.assertIsNone(auto_config())

    def test_not_without_the_packages_or_the_adapter(self):
        self.light_ready()
        with patch.object(vlm.importlib.util, "find_spec", side_effect=specs("torch", "transformers")), \
                patch.dict(sys.modules, {"torch": fake_torch()}):
            self.assertIsNone(auto_config())
        os.environ["HEOCR_VLM_ADAPTER"] = str(Path(self.tmp.name) / "missing")
        with patch.object(vlm.importlib.util, "find_spec", side_effect=specs("torch", "transformers", "peft")), \
                patch.dict(sys.modules, {"torch": fake_torch()}):
            self.assertIsNone(auto_config())

    def test_an_incomplete_snapshot_does_not_count(self):
        base = self.light_ready()
        (base / "model-1.safetensors").unlink()
        with patch.object(vlm.importlib.util, "find_spec", side_effect=specs("torch", "transformers", "peft")), \
                patch.dict(sys.modules, {"torch": fake_torch()}):
            self.assertIsNone(auto_config())


class TablesOnlyTest(unittest.TestCase):
    def config(self):
        return VlmConfig("private-base", "private-adapter", mode="light", device="cpu", tables_only=True)

    def test_only_pages_with_a_table_are_read_again(self):
        doc = heocr_doc(("ocr", "ocr"))
        doc.blocks.append(Block("table", "", page=1, source="ocr", ocr={"engine": "tesseract", "status": "unverified"}))
        read = []

        def generate(reader, image, *, second, seconds):
            read.append(image)
            return "ok", TABLE

        with patch.object(VlmReader, "load", autospec=True, side_effect=stub_load), \
                patch.object(VlmReader, "generate", autospec=True, side_effect=generate):
            read_pages(doc, tiff(2), self.config())
        self.assertEqual(len(read), 1)
        self.assertEqual([p.route for p in doc.pages], ["ocr", "vlm"])
        self.assertEqual(doc.options["vlm"]["pages"], "tables")

    def test_a_document_without_a_table_is_left_as_it_was(self):
        doc = heocr_doc(("ocr", "ocr"))
        before = doc.to_dict()
        with patch.object(VlmReader, "load", autospec=True) as load:
            read_pages(doc, tiff(2), self.config())
        load.assert_not_called()
        self.assertEqual(doc.to_dict(), before)

    def test_tables_only_is_checked(self):
        with self.assertRaises(ValueError):
            VlmConfig("b", "a", tables_only="yes")


if __name__ == "__main__":
    unittest.main()
