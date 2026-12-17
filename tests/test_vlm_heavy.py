"""The heavy VLM mode (the 32B arm on vLLM) and the choice between heavy and light, with vLLM, torch and the GPU
stubbed: no test needs a GPU, a model or a network."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from heocr import VlmConfig, extract
from heocr.cli import main
from heocr.contract import Block, Document, Page, Unread
from heocr.ocr import vlm, vlm_merge, vlm_vllm
from heocr.ocr.vlm import (ARMS, BASE_MODEL, BASE_REVISION, CHECK_EVERY, DEFAULT_ARM, DEFAULT_MODE, HEAVY_ADAPTER_HUB,
                           HEAVY_BASE_MODEL, HEAVY_BASE_REVISION, MODES, PROMPT_SHA256, Arm, VlmReader, read_pages)
from heocr.ocr.vlm_vllm import (BASE_FILES, HEAVY_BASE_FILES, MARKER, VllmReader, VlmUnavailable, check_runtime, finish,
                                loop_cut, merged_key, merged_model, resolve_base)

HEAVY = MODES["heavy"]
LIGHT = MODES["light"]
TABLE = '<table dir="rtl"><tr><th>שם</th><td>17</td></tr></table>'
HEAVY_CONFIG = VlmConfig("private-base", "private-adapter")
LIGHT_CONFIG = VlmConfig("private-base", "private-adapter", mode="light", device="cpu")


def tiff(pages=1):
    frame = Image.new("RGB", (220, 300), "white")
    ImageDraw.Draw(frame).rectangle((15, 15, 80, 22), fill="black")
    stream = BytesIO()
    frame.save(stream, format="TIFF", save_all=pages > 1, append_images=[frame] * (pages - 1))
    return stream.getvalue()


def heocr_doc(routes=("ocr",)):
    doc = Document("0" * 64, 1, "tiff", "magic")
    for index, route in enumerate(routes):
        doc.pages.append(Page(index, 220, 300, "T5", route, {}, {"chars_total": 9, "chars_read": 9, "status": "ocr"}))
        doc.blocks.append(Block("text", f"מילה אחת שתיים שלוש עמוד {index}", page=index, source="ocr",
                                ocr={"engine": "tesseract", "status": "unverified"}))
        doc.unread.append(Unread(scope="page", reason="ocr_low_confidence", page=index))
    return doc


def fake_torch(memory_gib=80.0, cuda=True):
    torch = types.ModuleType("torch")
    torch.__version__ = "2.8.0"
    props = types.SimpleNamespace(name="Stub GPU", total_memory=int(memory_gib * 2**30))
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda, device_count=lambda: 1 if cuda else 0,
                                       get_device_properties=lambda index: props)
    return torch


class ArmsTest(unittest.TestCase):
    def test_the_heavy_arm_is_the_32b_on_vllm_with_its_pins(self):
        arm = ARMS[HEAVY]
        self.assertEqual(HEAVY, "v6-32b")
        self.assertEqual(arm.name, "heocr-vlm-documents v6")
        self.assertEqual(arm.engine, "vllm")
        self.assertEqual((arm.base_model, arm.base_revision),
                         ("Qwen/Qwen3-VL-32B-Instruct", "0cfaf48183f594c314753d30a4c4974bc75f3ccb"))
        self.assertEqual(arm.adapter_sha256, "fa1ccc7a706df8356661f3757ab4cd1a4a2a03947120b37cd7812d2b6f4a5458")
        self.assertEqual(arm.adapter_config_sha256, "ea14896a9ba2154177e23e95038c9b036a32a431a7f127bd75474524914b440e")
        self.assertEqual((arm.repetition_penalty, arm.row_stop, arm.decode_a), (1.05, False, False))
        self.assertEqual(arm.hub, HEAVY_ADAPTER_HUB)

    def test_the_light_arm_is_v4_unchanged(self):
        self.assertEqual(LIGHT, "v4")
        self.assertEqual(ARMS["v4"], Arm("heocr-vlm-documents v4",
                                         "8e3c3370874b27cd53c2234fbaa018a0d129df12640db29ea2b9aad3bf727f1a",
                                         "48f3d213845a47caa94951780461c7b7841be83b8786c406da30cb508f1964e2",
                                         hub=vlm.LIGHT_ADAPTER_HUB, number_share=0.9))
        self.assertEqual((ARMS["v4"].engine, ARMS["v4"].base_model, ARMS["v4"].base_revision),
                         ("transformers", BASE_MODEL, BASE_REVISION))
        self.assertEqual(ARMS["v5"].engine, "transformers")

    def test_modes_and_the_default(self):
        self.assertEqual((DEFAULT_MODE, DEFAULT_ARM), ("heavy", HEAVY))
        self.assertEqual({mode: ARMS[arm].engine for mode, arm in MODES.items()}, {"heavy": "vllm", "light": "transformers"})

    def test_the_heavy_base_is_pinned_file_by_file(self):
        shards = [name for name in HEAVY_BASE_FILES if name.endswith(".safetensors")]
        self.assertEqual(len(shards), 14)
        self.assertEqual(sum(HEAVY_BASE_FILES[name][1] for name in shards), 66_714_912_872)
        for sha, size in HEAVY_BASE_FILES.values():
            self.assertRegex(sha, r"\A[0-9a-f]{64}\Z")
            self.assertGreater(size, 0)
        self.assertIs(BASE_FILES[(HEAVY_BASE_MODEL, HEAVY_BASE_REVISION)], HEAVY_BASE_FILES)

    def test_both_default_adapters_use_full_commit_pins(self):
        for arm in MODES.values():
            self.assertRegex(ARMS[arm].hub, r"\Ahf://[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}\Z")


class SelectionTest(unittest.TestCase):
    def test_mode_and_arm(self):
        self.assertEqual(VlmConfig("b", "a").arm, HEAVY)
        self.assertEqual(VlmConfig("b", "a", mode="heavy").arm, HEAVY)
        self.assertEqual(VlmConfig("b", "a", mode="light").arm, LIGHT)
        self.assertEqual(VlmConfig("b", "a", arm="v5").arm, "v5")
        self.assertEqual(VlmConfig("b", "a", mode="light", arm="v5").arm, "v5")
        for kwargs in ({"mode": "light", "arm": HEAVY}, {"mode": "heavy", "arm": "v4"}, {"mode": "medium"},
                       {"arm": "v9"}, {"batch": 0}, {"batch": 257}, {"batch": 2.0}, {"merged_dir": ""}):
            with self.assertRaises(ValueError, msg=kwargs):
                VlmConfig("b", "a", **kwargs)

    def test_the_heavy_mode_runs_on_cuda_only(self):
        with self.assertRaisesRegex(ValueError, "CUDA GPU only"):
            VlmConfig("b", "a", device="cpu")
        VlmConfig("b", "a", device="cuda")
        VlmConfig("b", "a", mode="light", device="cpu")

    def test_the_heavy_base_may_be_its_pinned_hub_revision(self):
        VlmConfig(f"hf://{HEAVY_BASE_MODEL}@{HEAVY_BASE_REVISION}", "a")
        for base in (f"hf://{HEAVY_BASE_MODEL}@{'0' * 40}", f"hf://{BASE_MODEL}@{BASE_REVISION}", "https://x/y"):
            with self.assertRaisesRegex(ValueError, "local snapshot"):
                VlmConfig(base, "a")
        with self.assertRaisesRegex(ValueError, "local snapshot"):
            VlmConfig(f"hf://{BASE_MODEL}@{BASE_REVISION}", "a", mode="light")

    def test_no_published_adapter_is_refused_and_a_published_one_is_the_default(self):
        with patch.dict(vlm.ARMS, {HEAVY: replace(ARMS[HEAVY], hub=None)}):
            with self.assertRaisesRegex(ValueError, "not published yet"):
                VlmConfig("b")
        hub = "hf://HeOCR/heocr-vlm-documents@" + "a" * 40
        with patch.dict(vlm.ARMS, {HEAVY: replace(ARMS[HEAVY], hub=hub)}):
            self.assertEqual(VlmConfig("b").adapter, hub)
        self.assertEqual(VlmConfig("b", mode="light").adapter,
                         "hf://HeOCR/heocr-vlm-documents-light@f40d43ce8878bc2296e8755936645e25b3141e56")
        self.assertEqual(VlmConfig("b", "local", mode="light").adapter, "local")
        with self.assertRaisesRegex(ValueError, "not published yet"):
            VlmConfig("b", mode="light", arm="v5")

    def test_read_pages_picks_the_modes_engine(self):
        seen = []

        def heavy_load(reader, doc):
            seen.append(type(reader).__name__)

        def light_load(reader, doc):
            seen.append(type(reader).__name__)
            reader.model = object()

        with patch.object(VllmReader, "load", autospec=True, side_effect=heavy_load), \
                patch.object(VllmReader, "read", autospec=True, return_value=[("ok", TABLE)]), \
                patch.object(VlmReader, "load", autospec=True, side_effect=light_load), \
                patch.object(VlmReader, "generate", autospec=True, return_value=("ok", TABLE)):
            heavy, light = heocr_doc(), heocr_doc()
            read_pages(heavy, tiff(), HEAVY_CONFIG)
            read_pages(light, tiff(), LIGHT_CONFIG)
        self.assertEqual(seen, ["VllmReader", "VlmReader"])
        self.assertEqual(heavy.options["vlm"]["engine"], "vllm")
        self.assertEqual(heavy.options["vlm"]["base"], HEAVY_BASE_MODEL)
        self.assertEqual(light.pages[0].route, "vlm")
        self.assertEqual(heavy.pages[0].route, "vlm")

    def test_the_light_record_is_as_before(self):
        doc = heocr_doc(("text_layer",))
        read_pages(doc, tiff(), LIGHT_CONFIG)
        self.assertEqual(doc.options["vlm"], {
            "model": "heocr-vlm-documents v4", "arm": "v4", "base": BASE_MODEL, "base_revision": BASE_REVISION,
            "adapter_sha256": ARMS["v4"].adapter_sha256, "prompt_sha256": PROMPT_SHA256, "router": "v03",
            "max_new_tokens": 8192})


class _Ids:
    """Just enough of a token-id tensor for the light reader (as in test_vlm)."""

    device = "cpu"

    def __init__(self, values, rows=1):
        self.values, self.rows = list(values), rows
        self.shape = (1, len(self.values)) if rows else (len(self.values),)

    def __getitem__(self, key):
        return _Ids(self.values[key[1] if isinstance(key, tuple) else key], rows=0)

    def tolist(self):
        return list(self.values)


EOS = 99
VOCAB = {i: chr(0x05D0 + (i - 1) % 27) for i in range(1, 60)}
VOCAB.update({60: "<table>", 61: "<tr><td>", 62: "</td></tr>", 63: "</table>", 64: "<incomplete/>"})


def decode(tokens):
    return "".join(VOCAB[t] for t in tokens if t != EOS)


def light_reading(produced, max_new_tokens):
    """The light mode's reading (VlmReader.generate, the real method) of a model that writes ``produced``."""
    settings = []

    class Tokenizer:
        def convert_tokens_to_ids(self, token):
            return EOS

        def decode(self, tokens, **options):
            return decode(tokens)

    class Processor:
        tokenizer = Tokenizer()

        def apply_chat_template(self, messages, **options):
            return "prompt"

        def __call__(self, **options):
            class Features(dict):
                def to(self, device):
                    return self
            return Features(input_ids=_Ids([0] * 5))

    class Model:
        device = "cpu"

        def generate(self, **options):
            settings.append(options)
            ids = [0] * 5
            for token in produced[:options["max_new_tokens"]]:
                ids.append(token)
                if token == EOS or any(stop(_Ids(ids), None) for stop in options["stopping_criteria"]):
                    break
            return _Ids(ids)

    reader = VlmReader(replace(LIGHT_CONFIG, max_new_tokens=max_new_tokens))
    reader.model, reader.processor = Model(), Processor()
    reader.torch = types.SimpleNamespace(tensor=lambda values, device=None: values[0],
                                         inference_mode=lambda: __import__("contextlib").nullcontext())
    transformers = types.ModuleType("transformers")
    transformers.StoppingCriteria = object
    transformers.StoppingCriteriaList = list
    with patch.dict("sys.modules", {"transformers": transformers}):
        return reader.generate(Image.new("RGB", (8, 8)), second=False, seconds=None)


def vllm_output(produced, max_new_tokens, keep_eos):
    """What vLLM returns for the same model: everything up to the end token or the token limit, no loop stop."""
    tokens = []
    for token in produced[:max_new_tokens]:
        tokens.append(token)
        if token == EOS:
            return (tokens if keep_eos else tokens[:-1]), "stop"
    return tokens, "length"


def heavy_reading(produced, max_new_tokens, keep_eos):
    tokens, reason = vllm_output(produced, max_new_tokens, keep_eos)
    return finish(*loop_cut(tokens, EOS, reason), EOS, max_new_tokens, decode)


def random_reading(rng):
    tokens = [rng.randint(1, 64) for _ in range(rng.randint(0, 400))]
    if rng.random() < 0.7:  # a looping tail, of a period up to the longest the stop looks for
        period = rng.choice([1, 2, 3, 5, 7, 16, 17, 40, 64, 100, 255, 256, 257])
        block = [rng.randint(1, 64) for _ in range(period)]
        tokens += block * rng.randint(1, 1200 // period + 2)
    if rng.random() < 0.6:
        tokens.insert(rng.randint(0, len(tokens)), EOS)
    if rng.random() < 0.3:
        tokens += [rng.randint(1, 64) for _ in range(rng.randint(0, 50))]
    return tokens


class LoopStopTest(unittest.TestCase):
    def test_the_post_check_equals_the_light_modes_stopping_criterion(self):
        rng = random.Random(20261211)
        statuses = set()
        for case in range(400):
            produced = random_reading(rng)
            max_new_tokens = rng.choice([16, 100, 256, 300, 512, 1500, 8192])
            expected = light_reading(produced, max_new_tokens)
            statuses.add(expected[0])
            for keep_eos in (True, False):
                self.assertEqual(heavy_reading(produced, max_new_tokens, keep_eos), expected,
                                 msg=f"case {case}, max_new_tokens {max_new_tokens}, keep_eos {keep_eos}")
        self.assertEqual(statuses, {"ok", "truncated", "incomplete", "loop_stopped"})

    def test_the_cut_is_at_the_first_checked_length_and_trimmed_by_trim_loop(self):
        head = list(range(1, 41))
        produced = head + [7, 8, 9] * 300 + [EOS]
        tokens, stopped = loop_cut(produced, EOS, "stop")
        self.assertTrue(stopped)
        self.assertEqual(len(tokens) % CHECK_EVERY, 0)
        self.assertEqual(vlm.periodic_tail(tokens[:len(tokens) - CHECK_EVERY]), 0)
        self.assertEqual(finish(tokens, stopped, EOS, 8192, decode), ("loop_stopped", decode(head + [7, 8, 9])))
        self.assertEqual(vlm.trim_loop(tokens), head + [7, 8, 9])

    def test_the_end_token_is_put_back_only_after_a_stop(self):
        self.assertEqual(loop_cut([1, 2], EOS, "stop"), ([1, 2, EOS], False))
        self.assertEqual(loop_cut([1, 2, EOS], EOS, "stop"), ([1, 2, EOS], False))
        self.assertEqual(loop_cut([1, 2], EOS, "length"), ([1, 2], False))
        self.assertEqual(finish([1, 2, EOS], False, EOS, 8192, decode), ("ok", "אב"))
        self.assertEqual(finish([1, 2], False, EOS, 2, decode), ("truncated", "אב"))
        self.assertEqual(finish([1, 64, EOS], False, EOS, 8192, decode)[0], "incomplete")


class _Completion:
    def __init__(self, token_ids, finish_reason):
        self.token_ids, self.finish_reason = token_ids, finish_reason


def fake_vllm(calls, fail_first=False, outputs=None):
    module = types.ModuleType("vllm")
    module.__version__ = "0.11.0"

    class LLM:
        def __init__(self, **options):
            calls.append(("LLM", options))
            if fail_first and len([c for c in calls if c[0] == "LLM"]) == 1:
                raise RuntimeError("CUDA graph capture failed")

        def generate(self, requests, params, use_tqdm=True):
            calls.append(("generate", requests, params))
            return [types.SimpleNamespace(outputs=[_Completion(*outputs[i])]) for i in range(len(requests))]

    def sampling_params(**options):
        calls.append(("SamplingParams", options))
        return options

    module.LLM, module.SamplingParams = LLM, sampling_params
    return module


def fake_transformers(size=None):
    module = types.ModuleType("transformers")
    module.__version__ = "4.57.6"

    class Tokenizer:
        def convert_tokens_to_ids(self, token):
            return EOS

        def decode(self, tokens, **options):
            return decode(tokens)

    class Processor:
        image_processor = types.SimpleNamespace(size=size or {"longest_edge": 2_352_000, "shortest_edge": 3136})
        tokenizer = Tokenizer()

        def apply_chat_template(self, messages, **options):
            return "<chat>" + messages[0]["content"][1]["text"]

    module.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda path, **options: Processor())
    return module


class ReaderTest(unittest.TestCase):
    def loaded(self, calls, config=HEAVY_CONFIG, fail_first=False, outputs=None, size=None):
        doc = heocr_doc()
        doc.options["vlm"] = {}
        modules = {"vllm": fake_vllm(calls, fail_first, outputs), "transformers": fake_transformers(size),
                   "torch": fake_torch()}
        reader = VllmReader(config)
        with patch.dict("sys.modules", modules), patch.object(vlm_vllm, "check_runtime"), \
                patch.object(vlm_vllm, "_verified_adapter", return_value=Path("adapter")), \
                patch.object(vlm_vllm, "resolve_base", return_value=Path("base")), \
                patch.object(vlm_vllm, "merged_model", return_value=Path("merged")), \
                patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_NO_USAGE_STATS", None)
            reader.load(doc)
            self.assertEqual(os.environ.get("VLLM_NO_USAGE_STATS"), "1")
        return reader, doc

    def test_the_engine_settings_are_the_dev_builds(self):
        calls = []
        _, doc = self.loaded(calls, config=replace(HEAVY_CONFIG, batch=8))
        (_, llm), (_, params) = [c for c in calls if c[0] in ("LLM", "SamplingParams")]
        self.assertEqual(llm, {"model": "merged", "dtype": "bfloat16", "max_model_len": 12288, "max_num_seqs": 8,
                               "limit_mm_per_prompt": {"image": 1, "video": 0}, "seed": 0, "generation_config": "vllm",
                               "trust_remote_code": False, "tensor_parallel_size": 1, "gpu_memory_utilization": 0.92,
                               "enforce_eager": False})
        self.assertEqual(params, {"temperature": 0.0, "max_tokens": 8192, "repetition_penalty": 1.05,
                                  "stop_token_ids": [EOS], "skip_special_tokens": True, "detokenize": False})
        self.assertEqual(doc.components["vllm"], "0.11.0")
        self.assertEqual(doc.options["vlm"]["device"], "cuda")

    def test_a_failed_start_is_tried_once_more_eagerly(self):
        calls = []
        self.loaded(calls, fail_first=True)
        starts = [c[1] for c in calls if c[0] == "LLM"]
        self.assertEqual([(s["enforce_eager"], s["gpu_memory_utilization"]) for s in starts], [(False, 0.92), (True, 0.95)])

    def test_a_merged_copy_with_another_image_size_is_refused(self):
        with self.assertRaisesRegex(ValueError, "image size"):
            self.loaded([], size={"longest_edge": 12_845_056, "shortest_edge": 3136})

    def test_pages_are_read_in_one_batch_with_the_light_statuses(self):
        calls = []
        loop = list(range(1, 41)) + [5, 6] * 400
        outputs = [([60, 61, 1, 62, 63, EOS], "stop"), ([60, 61, 1, 62, 63], "stop"), (loop, "length"),
                   ([1, 2, 3], "length"), ([64], "stop")]
        reader, _ = self.loaded(calls, outputs=outputs, config=replace(HEAVY_CONFIG, max_new_tokens=8192))
        images = [Image.new("RGB", (8, 8)) for _ in outputs]
        with patch.dict("sys.modules", {"vllm": fake_vllm(calls, outputs=outputs)}):
            results = reader.read(images)
        self.assertEqual([status for status, _ in results], ["ok", "ok", "loop_stopped", "truncated", "incomplete"])
        self.assertEqual(results[0][1], "<table><tr><td>א</td></tr></table>")
        self.assertEqual(results[2][1], decode(list(range(1, 41)) + [5, 6]))
        (_, requests, _), = [c for c in calls if c[0] == "generate"]
        self.assertEqual(len(requests), 5)
        self.assertTrue(requests[0]["prompt"].startswith("<chat>Transcribe"))
        self.assertIs(requests[1]["multi_modal_data"]["image"], images[1])


class BatchPassTest(unittest.TestCase):
    def test_pages_go_in_batches_and_each_is_routed(self):
        batches = []

        def read(reader, images):
            batches.append(len(images))
            return [("ok", TABLE) if len(batches) == 1 else ("ok", "רק טקסט")] * len(images)

        doc = heocr_doc(("ocr", "text_layer", "ocr", "ocr"))
        with patch.object(VllmReader, "load", autospec=True), patch.object(VllmReader, "read", autospec=True, side_effect=read):
            read_pages(doc, tiff(4), replace(HEAVY_CONFIG, batch=2))
        self.assertEqual(batches, [2, 1])
        self.assertEqual([p.route for p in doc.pages], ["vlm", "text_layer", "vlm", "ocr"])
        self.assertEqual(doc.pages[3].signals["vlm"]["reason"], "no_table")
        self.assertEqual([doc.pages[i].signals["vlm"]["batch"] for i in (0, 2, 3)], [2, 2, 1])
        self.assertNotIn("vlm", doc.pages[1].signals)
        options = doc.options["vlm"]
        self.assertEqual((options["mode"], options["engine"], options["weights"], options["batch"], options["arm"]),
                         ("heavy", "vllm", "merged-bf16", 2, HEAVY))
        self.assertNotIn("private-", doc.to_json())

    def test_a_failed_batch_keeps_heocrs_pages_and_a_late_one_is_not_started(self):
        doc = heocr_doc(("ocr", "ocr"))
        with patch.object(VllmReader, "load", autospec=True), \
                patch.object(VllmReader, "read", autospec=True, side_effect=RuntimeError("out of memory")):
            read_pages(doc, tiff(2), HEAVY_CONFIG)
        self.assertEqual([p.signals["vlm"]["status"] for p in doc.pages], ["error:RuntimeError"] * 2)
        self.assertTrue(all("vlm_inference_failed" in p.flags for p in doc.pages))
        doc = heocr_doc(("ocr", "ocr"))
        with patch.object(VllmReader, "load", autospec=True), patch.object(VllmReader, "read", autospec=True) as read_, \
                patch.object(vlm, "time_up", return_value=True), patch.object(vlm, "time_limit_reached") as limit:
            read_pages(doc, tiff(2), HEAVY_CONFIG)
        read_.assert_not_called()
        self.assertEqual(limit.call_count, 2)


class RefusalTest(unittest.TestCase):
    def test_no_vllm(self):
        with patch.object(vlm_vllm.importlib.util, "find_spec", return_value=None):
            with self.assertRaisesRegex(VlmUnavailable, r"heocr\[heavy\]"):
                check_runtime()

    def test_no_gpu_or_a_small_one(self):
        spec = object()
        with patch.object(vlm_vllm.importlib.util, "find_spec", return_value=spec), \
                patch.object(vlm_vllm, "_gpu_memory", return_value=None):
            with patch.dict("sys.modules", {"torch": fake_torch(cuda=False)}):
                with self.assertRaisesRegex(VlmUnavailable, "no CUDA GPU"):
                    check_runtime()
            with patch.dict("sys.modules", {"torch": fake_torch(memory_gib=47.5)}):
                with self.assertRaisesRegex(VlmUnavailable, "Stub GPU has 48 GiB"):
                    check_runtime()
            for gib in (79.2, 80.0, 139.8):  # an H100 80GB, an A100 80GB, an H200
                with patch.dict("sys.modules", {"torch": fake_torch(memory_gib=gib)}):
                    check_runtime()

    def test_the_gpu_check_does_not_start_cuda_when_nvidia_smi_answers(self):
        torch = fake_torch(memory_gib=10)
        torch.cuda.get_device_properties = Mock(side_effect=AssertionError("starts CUDA"))
        with patch.object(vlm_vllm.importlib.util, "find_spec", return_value=object()), \
                patch.dict("sys.modules", {"torch": torch}), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,1"}), \
                patch.object(vlm_vllm.subprocess, "run") as run:
            run.return_value = types.SimpleNamespace(stdout="NVIDIA A100-SXM4-80GB, 81920\n")
            check_runtime()
            self.assertEqual(run.call_args.args[0][:3], ["nvidia-smi", "-i", "3"])
            run.return_value = types.SimpleNamespace(stdout="NVIDIA L40S, 46068\n")
            with self.assertRaisesRegex(VlmUnavailable, "NVIDIA L40S has 45 GiB"):
                check_runtime()
        torch.cuda.get_device_properties.assert_not_called()

    def test_without_nvidia_smi_the_memory_comes_from_torch(self):
        with patch.object(vlm_vllm.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")):
            self.assertIsNone(vlm_vllm._gpu_memory())
        with patch.object(vlm_vllm.subprocess, "run", return_value=types.SimpleNamespace(stdout="")):
            self.assertIsNone(vlm_vllm._gpu_memory())

    def test_extract_refuses_before_reading(self):
        with patch.object(vlm_vllm, "check_runtime", side_effect=VlmUnavailable("needs vLLM")), \
                patch("heocr.ocr.vlm.read_pages") as pass_:
            with self.assertRaisesRegex(VlmUnavailable, "needs vLLM"):
                extract(tiff(), vlm=HEAVY_CONFIG)
        pass_.assert_not_called()
        with patch.object(vlm_vllm, "check_runtime") as check, patch("heocr.ocr.vlm.read_pages"):
            extract(tiff(), vlm=LIGHT_CONFIG)
        check.assert_not_called()

    def test_the_cli_says_what_is_missing(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.tiff"
            path.write_bytes(tiff())
            err = StringIO()
            with patch.object(vlm_vllm.importlib.util, "find_spec", return_value=None), \
                    redirect_stdout(StringIO()), redirect_stderr(err):
                self.assertEqual(main([str(path), "--vlm-base", "base", "--vlm-adapter", "adapter", "-q"]), 1)
            self.assertIn("heocr[heavy]", err.getvalue())
            err = StringIO()
            with patch.dict(vlm.ARMS, {HEAVY: replace(ARMS[HEAVY], hub=None)}), redirect_stdout(StringIO()), \
                    redirect_stderr(err):
                self.assertEqual(main([str(path), "--vlm-base", "base", "-q"]), 1)
            self.assertIn("not published yet", err.getvalue())

    def test_the_cli_builds_each_mode(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.tiff"
            path.write_bytes(tiff())
            empty = Document("0" * 64, 1, "tiff", "magic")
            hub_base = f"hf://{HEAVY_BASE_MODEL}@{HEAVY_BASE_REVISION}"
            with patch("heocr.cli.extract", return_value=empty) as call, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                main([str(path), "--vlm-base", hub_base, "--vlm-adapter", "adapter", "--vlm-batch", "16",
                      "--vlm-merged-dir", tmp, "-q"])
                heavy = call.call_args.kwargs["vlm"]
                main([str(path), "--vlm-base", "base", "--vlm-mode", "light", "-q"])
                light = call.call_args.kwargs["vlm"]
            self.assertEqual((heavy.base, heavy.arm, heavy.batch, heavy.merged_dir), (hub_base, HEAVY, 16, tmp))
            self.assertEqual((light.arm, light.device, light.adapter), (LIGHT, "auto", ARMS[LIGHT].hub))

    def test_a_load_failure_in_the_pass_is_one_unread_entry(self):
        doc = heocr_doc()
        with patch.object(vlm_vllm, "check_runtime", side_effect=VlmUnavailable("no GPU")):
            read_pages(doc, tiff(), HEAVY_CONFIG)
        self.assertEqual(doc.unread[-1].reason, "vlm_unavailable")
        self.assertEqual(doc.pages[0].route, "ocr")
        doc = heocr_doc()
        with patch.object(VllmReader, "load", side_effect=ImportError):
            read_pages(doc, tiff(), HEAVY_CONFIG)
        self.assertIn("heocr[heavy]", doc.unread[-1].detail)


def fake_base(root: Path) -> dict:
    """A small directory with the base's file names, and pins for it in BASE_FILES' form."""
    root.mkdir(parents=True, exist_ok=True)
    pins = {}
    for name in HEAVY_BASE_FILES:
        body = (json.dumps({"model_type": "qwen3_vl"}) if name == "config.json" else f"{name} bytes").encode()
        (root / name).write_bytes(body)
        pins[name] = (hashlib.sha256(body).hexdigest(), len(body))
    return pins


class MergeCacheTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.pins = fake_base(self.root / "base")
        self.base_files = patch.dict(vlm_vllm.BASE_FILES, {(HEAVY_BASE_MODEL, HEAVY_BASE_REVISION): self.pins})
        self.base_files.start()
        self.config = replace(HEAVY_CONFIG, base=self.root / "base", merged_dir=self.root / "merged")
        self.runs = []
        self.disk = patch.object(vlm_vllm.shutil, "disk_usage", return_value=types.SimpleNamespace(free=10**12))
        self.disk.start()

    def tearDown(self):
        self.disk.stop()
        self.base_files.stop()
        self.tmp.cleanup()

    def run_merge(self, command, check, stdout):
        self.runs.append(command)
        self.assertEqual(command[1:3], ["-m", "heocr.ocr.vlm_merge"])
        out = Path(command[5])
        out.mkdir()
        (out / "model-00001-of-00002.safetensors").write_bytes(b"w" * 10)
        (out / "model-00002-of-00002.safetensors").write_bytes(b"w" * 4)
        (out / "config.json").write_text("{}")

    def test_the_base_is_checked(self):
        self.assertEqual(resolve_base(self.config), self.root / "base")
        (self.root / "base" / "config.json").write_text('{"model_type": "qwen3_vl", "x": 1}')
        with self.assertRaisesRegex(ValueError, "config.json"):
            resolve_base(self.config)
        snapshot = self.root / "hub" / "snapshots" / ("1" * 40)
        fake_base(snapshot)
        with self.assertRaisesRegex(ValueError, "at revision"):
            resolve_base(replace(self.config, base=snapshot))

    def test_a_shard_is_checked_in_full_before_a_merge(self):
        shard = self.root / "base" / "model-00003-of-00014.safetensors"
        shard.write_bytes(b"X" + shard.read_bytes()[1:])  # same size, other bytes
        resolve_base(self.config)  # sizes only
        with patch.object(vlm_vllm.subprocess, "run", side_effect=self.run_merge):
            with self.assertRaisesRegex(ValueError, "model-00003"):
                merged_model(self.root / "base", Path("adapter"), self.config)
        self.assertEqual(self.runs, [])

    def test_the_merge_runs_once_per_base_revision_and_adapter(self):
        with patch.object(vlm_vllm.subprocess, "run", side_effect=self.run_merge):
            first = merged_model(self.root / "base", Path("adapter"), self.config)
            again = merged_model(self.root / "base", Path("adapter"), self.config)
        self.assertEqual(first, again)
        self.assertEqual(len(self.runs), 1)
        self.assertEqual(first.name, merged_key(self.config))
        self.assertIn(HEAVY_BASE_REVISION, first.name)
        self.assertIn(ARMS[HEAVY].adapter_sha256, first.name)
        marker = json.loads((first / MARKER).read_text())
        self.assertEqual(marker["weights"], {"model-00001-of-00002.safetensors": 10, "model-00002-of-00002.safetensors": 4})
        self.assertEqual(sorted(p.name for p in (self.root / "merged").iterdir()), [first.name])  # no partial left
        other = replace(ARMS[HEAVY], adapter_sha256="b" * 64)
        with patch.dict(vlm.ARMS, {HEAVY: other}), patch.dict(vlm_vllm.ARMS, {HEAVY: other}), \
                patch.object(vlm_vllm.subprocess, "run", side_effect=self.run_merge):
            self.assertNotEqual(merged_model(self.root / "base", Path("adapter"), self.config), first)
        self.assertEqual(len(self.runs), 2)

    def test_a_damaged_copy_is_merged_again_and_a_failed_merge_leaves_nothing(self):
        with patch.object(vlm_vllm.subprocess, "run", side_effect=self.run_merge):
            first = merged_model(self.root / "base", Path("adapter"), self.config)
            (first / "model-00002-of-00002.safetensors").write_bytes(b"w")
            merged_model(self.root / "base", Path("adapter"), self.config)
        self.assertEqual(len(self.runs), 2)

        def fail(command, check, stdout):
            Path(command[5]).mkdir()
            raise vlm_vllm.subprocess.CalledProcessError(1, command)

        config = replace(self.config, merged_dir=self.root / "other")
        with patch.object(vlm_vllm.subprocess, "run", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "merge failed"):
                merged_model(self.root / "base", Path("adapter"), config)
        self.assertEqual(list((self.root / "other").iterdir()), [])

    def test_too_little_disk_is_refused_before_merging(self):
        with patch.object(vlm_vllm.shutil, "disk_usage", return_value=types.SimpleNamespace(free=10**9)), \
                patch.object(vlm_vllm.subprocess, "run", side_effect=self.run_merge):
            with self.assertRaisesRegex(OSError, "GB free"):
                merged_model(self.root / "base", Path("adapter"), self.config)
        self.assertEqual(self.runs, [])


class MergeScriptTest(unittest.TestCase):
    def test_the_merge_saves_merged_weights_and_the_readers_image_size(self):
        saved = []

        class Merged:
            def named_parameters(self):
                return [("model.layers.0.self_attn.q_proj.weight", None)]

            def parameters(self):
                return iter([types.SimpleNamespace(dtype="torch.bfloat16")])

            def save_pretrained(self, out, **options):
                saved.append(options)
                (out / "model-00001-of-00001.safetensors").write_bytes(b"w")

        class Peft:
            def named_modules(self):
                return [("a.q_proj.lora_A", None), ("a.v_proj.lora_A", None), ("a.q_proj", None)]

            def merge_and_unload(self):
                return Merged()

        base_model = types.SimpleNamespace(to=lambda device: base_model)
        transformers = types.ModuleType("transformers")
        transformers.Qwen3VLForConditionalGeneration = types.SimpleNamespace(from_pretrained=lambda *a, **k: base_model)
        peft = types.ModuleType("peft")
        peft.PeftModel = types.SimpleNamespace(from_pretrained=lambda model, adapter, **k: Peft())
        torch = fake_torch(cuda=False)
        torch.bfloat16 = "bf16"
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            fake_base(base)
            (base / "preprocessor_config.json").write_text(json.dumps({"size": {"longest_edge": 16777216}, "x": 1}))
            with patch.dict("sys.modules", {"transformers": transformers, "peft": peft, "torch": torch}):
                report = vlm_merge.merge(base, Path(tmp) / "adapter", Path(tmp) / "out", 2_352_000)
            out = Path(tmp) / "out"
            self.assertEqual(json.loads((out / "preprocessor_config.json").read_text()),
                             {"size": {"longest_edge": 2_352_000, "shortest_edge": 3136}, "x": 1})
            for name in vlm_merge.COPIED:
                self.assertEqual((out / name).read_bytes(), (base / name).read_bytes())
        self.assertEqual(report["lora_modules_merged"], 2)
        self.assertEqual(saved, [{"safe_serialization": True, "max_shard_size": "5GB"}])
        self.assertEqual(vlm_merge.COPIED, vlm_vllm.COPIED)


if __name__ == "__main__":
    unittest.main()
