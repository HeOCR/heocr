"""The opt-in whole-page VLM pass: the v02 router, the decoding stops and the record, with a stubbed model."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from heocr import VlmConfig, extract
from heocr.cli import main
from heocr.contract import Block, Document, Page, Unread
from heocr.ocr import vlm
from heocr.ocr.vlm import (ARMS, MIN_NUMBERS, MODES, PROMPT, PROMPT_SHA256, VlmReader, _base_revision, _verified_adapter,
                           count_numbers, cut_rows, keeps_heocr, periodic_tail, read_pages, repeated_rows, trim_loop)
from heocr.table_export import table_grid

TABLE = ('מסמך לדוגמה &amp; נספח\n\n<table dir="rtl"><tr><th rowspan="2">שם</th>'
         '<td colspan="2">סכום<br>בשקלים</td></tr><tr><td>17</td><td></td></tr></table>\n\nסוף')
LIGHT = MODES["light"]  # the 8B arm on transformers (v4)
CONFIG = VlmConfig("private-base", "private-adapter", mode="light", device="cpu")


def tiff(pages=2):
    frame = Image.new("RGB", (220, 300), "white")
    ImageDraw.Draw(frame).rectangle((15, 15, 80, 22), fill="black")
    stream = BytesIO()
    frame.save(stream, format="TIFF", save_all=pages > 1, append_images=[frame] * (pages - 1))
    return stream.getvalue()


def heocr_doc(routes=("ocr", "ocr")):
    """A document as heocr leaves it: one paragraph and one unread note per page."""
    doc = Document("0" * 64, 1, "tiff", "magic")
    for index, route in enumerate(routes):
        doc.pages.append(Page(index, 220, 300, "T5", route, {}, {"chars_total": 9, "chars_read": 9, "status": "ocr"}))
        doc.blocks.append(Block("text", f"מילה אחת שתיים שלוש עמוד {index}", page=index, source="ocr",
                                ocr={"engine": "tesseract", "status": "unverified"}))
        doc.unread.append(Unread(scope="page", reason="ocr_low_confidence", page=index))
    return doc


def stub_load(reader, doc):
    reader.model = object()


class RouterTest(unittest.TestCase):
    def test_no_table_keeps_heocr(self):
        self.assertEqual(keeps_heocr("טקסט בלי טבלה", "ok", "טקסט"), "no_table")
        self.assertEqual(keeps_heocr("<table><tr></tr></table>", "ok", "טקסט"), "no_table")

    def test_a_clean_table_reading_is_kept_whatever_its_length(self):
        self.assertIsNone(keeps_heocr("<table><tr><td>א</td></tr></table>", "ok", "מילה " * 100))

    def test_an_unclean_reading_is_kept_only_with_half_of_heocrs_words(self):
        reading = "<table><tr><td>א ב</td><td>ג</td></tr></table>"  # 3 words once the tags are gone
        self.assertEqual(keeps_heocr(reading, "loop_stopped", "| א | ב | ג |\n|---|---|---|\n| ד | ה | ו | ז |"), "short")
        self.assertIsNone(keeps_heocr(reading, "truncated", "| א | ב |\n| ג | ד | ה | ו |"))  # 6 words: 3 is half
        self.assertIsNone(keeps_heocr(reading, "row_stopped", "א ב ג ד ה"))


def number_table(values):
    """An invented table reading with one number per cell."""
    return "<table>" + "".join(f"<tr><td>שורה</td><td>{v}</td></tr>" for v in values) + "</table>"


def number_markdown(values):
    return "| שורה | ערך |\n|---|---|\n" + "\n".join(f"| שורה | {v} |" for v in values)


class FewerNumbersTest(unittest.TestCase):
    """Router v03 (the light arm): a clean reading with under 0.9 of heocr's numbers keeps heocr's page."""

    def test_numbers_are_counted_with_two_digits_or_more_in_any_script(self):
        self.assertEqual(count_numbers("<td>12</td> <td>3</td> | 4.5 | (67) -89 12% ١٢ abc12 1,234"), 7)

    def test_the_share_rule_keeps_heocr_below_nine_tenths(self):
        heocr = number_markdown(range(100, 140))  # 40 numbers
        self.assertEqual(keeps_heocr(number_table(range(100, 135)), "ok", heocr, 0.9), "fewer_numbers")  # 35 < 36
        self.assertIsNone(keeps_heocr(number_table(range(100, 136)), "ok", heocr, 0.9))  # 36 is not under 36
        self.assertIsNone(keeps_heocr(number_table(range(100, 135)), "ok", heocr))  # v02: no share rule

    def test_the_rule_needs_enough_numbers_on_heocrs_page(self):
        few = number_markdown(range(10, 10 + MIN_NUMBERS - 1))
        self.assertIsNone(keeps_heocr(number_table([10]), "ok", few, 0.9))
        enough = number_markdown(range(10, 10 + MIN_NUMBERS))
        self.assertEqual(keeps_heocr(number_table([10]), "ok", enough, 0.9), "fewer_numbers")

    def test_only_the_light_arm_uses_it(self):
        self.assertEqual({name: arm.router for name, arm in ARMS.items()}, {"v4": "v03", "v5": "v02", "v6-32b": "v02"})
        self.assertEqual(MODES["light"], "v4")


class StopsTest(unittest.TestCase):
    def test_a_looping_tail_is_found_and_trimmed_to_one_copy(self):
        head = list(range(1000, 1040))
        tokens = head + [7, 8, 9] * 120
        self.assertEqual(periodic_tail(tokens), 3)
        self.assertEqual(trim_loop(tokens), head + [7, 8, 9])
        self.assertEqual(periodic_tail(list(range(400))), 0)
        self.assertEqual(periodic_tail([5] * 100), 0)  # shorter than the minimum span

    def test_three_identical_rows_with_content_stop_and_keep_one(self):
        row = "<tr><td>א</td><td>1</td></tr>"
        text = "<table><tr><td>שם</td></tr>" + row * 3
        self.assertTrue(repeated_rows(text))
        self.assertFalse(repeated_rows("<table>" + "<tr><td></td></tr>" * 3))
        self.assertFalse(repeated_rows("<table>" + row * 2))
        self.assertEqual(cut_rows(text), "<table><tr><td>שם</td></tr>" + row + "</table>")


class _Ids:
    """Just enough of a token-id tensor for the reader: ids[0, start:], [-n:], .shape, .device and .tolist()."""

    device = "cpu"

    def __init__(self, values, rows=1):
        self.values, self.rows = list(values), rows
        self.shape = (1, len(self.values)) if rows else (len(self.values),)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return _Ids(self.values[key[1]], rows=0)
        return _Ids(self.values[key], rows=0)

    def tolist(self):
        return list(self.values)


class GenerateTest(unittest.TestCase):
    """VlmReader.generate with stubbed torch and transformers: statuses, trimming, the stops and the settings."""

    EOS, PREFIX = 99, 5

    def reader(self, produced, arm=LIGHT, max_new_tokens=8192):
        test = self

        class Tokenizer:
            def convert_tokens_to_ids(self, token):
                return test.EOS

            def decode(self, tokens, **options):
                return "".join(test.vocab[t] for t in tokens if t != test.EOS)

        class Processor:
            tokenizer = Tokenizer()

            def apply_chat_template(self, messages, **options):
                return "prompt"

            def __call__(self, **options):
                class Features(dict):
                    def to(self, device):
                        return self
                return Features(input_ids=_Ids([0] * test.PREFIX))

        class Model:
            device = "cpu"

            def generate(self, **options):
                test.settings.append(options)
                ids = [0] * test.PREFIX
                for token in produced[:options["max_new_tokens"]]:
                    ids.append(token)
                    if token == test.EOS or any(stop(_Ids(ids), None) for stop in options["stopping_criteria"]):
                        break
                return _Ids(ids)

        reader = VlmReader(replace(CONFIG, arm=arm, max_new_tokens=max_new_tokens))
        reader.model, reader.processor = Model(), Processor()
        reader.torch = type("torch", (), {"tensor": staticmethod(lambda values, device=None: values[0]),
                                          "inference_mode": staticmethod(lambda: __import__("contextlib").nullcontext())})
        return reader

    def run_reader(self, produced, **kwargs):
        import types

        self.settings = []
        transformers = types.ModuleType("transformers")
        transformers.StoppingCriteria = object
        transformers.StoppingCriteriaList = list
        with patch.dict("sys.modules", {"transformers": transformers}):
            return self.reader(produced, **{k: v for k, v in kwargs.items() if k != "second"}).generate(
                Image.new("RGB", (8, 8)), second=kwargs.get("second", False), seconds=None)

    def setUp(self):
        self.vocab = {i: chr(0x05D0 + (i - 1) % 27) for i in range(1, 60)}
        self.vocab.update({60: "<table>", 61: "<tr><td>", 62: "</td></tr>", 63: "</table>", 64: "<incomplete/>"})

    def test_a_clean_end_is_ok_and_uses_the_arms_penalty(self):
        self.assertEqual(self.run_reader([60, 61, 1, 62, 63, self.EOS]), ("ok", "<table><tr><td>א</td></tr></table>"))
        self.assertEqual(self.settings[0]["repetition_penalty"], 1.05)
        self.assertIs(self.settings[0]["do_sample"], False)
        self.assertEqual(len(self.settings[0]["stopping_criteria"]), 1)  # v4: loop stop only

    def test_the_second_reading_uses_both_stops_and_the_stronger_penalty(self):
        self.run_reader([1, self.EOS], arm="v5", second=True)
        self.assertEqual(self.settings[0]["repetition_penalty"], 1.1)
        self.assertEqual(len(self.settings[0]["stopping_criteria"]), 2)
        self.run_reader([1, self.EOS], arm="v5")
        self.assertEqual(self.settings[0]["repetition_penalty"], 1.05)
        self.assertEqual(len(self.settings[0]["stopping_criteria"]), 2)  # v5 stops on rows in its first reading too

    def test_truncated_incomplete_and_empty(self):
        self.assertEqual(self.run_reader([1, 2, 3], max_new_tokens=3)[0], "truncated")
        self.assertEqual(self.run_reader([1, 64, self.EOS])[0], "incomplete")
        self.assertEqual(self.run_reader([self.EOS])[0], "incomplete")

    def test_a_loop_is_stopped_and_one_copy_kept(self):
        head = list(range(1, 12))
        status, text = self.run_reader(head + [20, 21, 22] * 200 + [self.EOS])
        self.assertEqual(status, "loop_stopped")
        self.assertEqual(text, "".join(self.vocab[t] for t in head + [20, 21, 22]))

    def test_repeated_rows_are_cut_to_one(self):
        row = [61, 3, 4, 62]
        status, text = self.run_reader([60, 61, 1, 62] + row * 3 + [self.EOS], arm="v5")
        self.assertEqual(status, "row_stopped")
        self.assertEqual(text, "<table><tr><td>א</td></tr><tr><td>גד</td></tr></table>")


class PassTest(unittest.TestCase):
    def run_pass(self, answers, routes=("ocr", "ocr"), config=CONFIG):
        doc = heocr_doc(routes)
        calls = []

        def generate(reader, image, *, second, seconds):
            calls.append(second)
            return answers.pop(0)

        with patch.object(VlmReader, "load", autospec=True, side_effect=stub_load), \
                patch.object(VlmReader, "generate", autospec=True, side_effect=generate):
            read_pages(doc, tiff(len(routes)), config)
        return doc, calls

    def test_a_table_page_replaces_heocrs_and_a_plain_page_keeps_it(self):
        doc, calls = self.run_pass([("ok", TABLE), ("ok", "רק טקסט, בלי טבלה")])
        self.assertEqual(calls, [False, False])
        first, second = doc.pages
        self.assertEqual((first.route, second.route), ("vlm", "ocr"))
        self.assertEqual([b.kind for b in doc.blocks], ["text", "table", "text", "text"])
        self.assertEqual([b.page for b in doc.blocks], [0, 0, 0, 1])
        self.assertEqual(doc.blocks[0].text, "מסמך לדוגמה & נספח")
        self.assertEqual(table_grid(doc.blocks[1]),
                         ([["שם", "סכום\nבשקלים", ""], ["", "17", ""]], [(0, 0, 2, 1), (0, 1, 1, 2)]))
        self.assertEqual([u.page for u in doc.unread], [1])  # heocr's notes on the replaced page go with its reading
        self.assertEqual(first.signals["vlm"]["kept"], "vlm")
        self.assertEqual((second.signals["vlm"]["kept"], second.signals["vlm"]["reason"]), ("heocr", "no_table"))
        self.assertIn("vlm_kept_heocr", second.flags)
        self.assertEqual(first.coverage["status"], "ocr")
        record = doc.to_dict()
        self.assertEqual(record["options"]["vlm"]["arm"], LIGHT)
        self.assertEqual(record["options"]["vlm"]["adapter_sha256"], ARMS[LIGHT].adapter_sha256)
        self.assertEqual(record["options"]["vlm"]["prompt_sha256"], hashlib.sha256(PROMPT.encode()).hexdigest())
        self.assertEqual(PROMPT_SHA256, hashlib.sha256(PROMPT.encode()).hexdigest())
        self.assertTrue(all(b["ocr"]["status"] == "unverified" for b in record["blocks"][:3]))
        self.assertEqual(record["blocks"][1]["cells"][1][0], {"text": "", "flags": ["merged_above"]})
        self.assertNotIn("private-adapter", doc.to_json())

    def test_a_light_reading_with_too_few_numbers_keeps_heocr_and_v5_keeps_it(self):
        def run(config):
            doc = heocr_doc(("ocr",))
            doc.blocks[0].text = " ".join(str(n) for n in range(100, 140))  # heocr read 40 numbers on the page
            with patch.object(VlmReader, "load", autospec=True, side_effect=stub_load), \
                    patch.object(VlmReader, "generate", autospec=True, return_value=("ok", number_table(range(100, 120)))):
                read_pages(doc, tiff(1), config)
            return doc.pages[0]
        light = run(CONFIG)
        self.assertEqual((light.route, light.signals["vlm"]["kept"], light.signals["vlm"]["reason"]),
                         ("ocr", "heocr", "fewer_numbers"))
        self.assertIn("vlm_kept_heocr", light.flags)
        self.assertEqual(run(replace(CONFIG, arm="v5")).route, "vlm")  # v5 routes by v02

    def test_a_short_unclean_reading_keeps_heocr(self):
        doc, _ = self.run_pass([("loop_stopped", "<table><tr><td>א</td></tr></table>")], routes=("ocr",))
        self.assertEqual(doc.pages[0].route, "ocr")
        self.assertEqual(doc.pages[0].signals["vlm"]["reason"], "short")

    def test_an_unclean_reading_that_is_kept_is_flagged_unread(self):
        long = "<table>" + "<tr><td>א ב ג ד ה ו ז ח ט</td></tr>" * 2 + "</table>"
        doc, _ = self.run_pass([("truncated", long)], routes=("ocr",))
        self.assertEqual(doc.pages[0].route, "vlm")
        self.assertEqual([u.reason for u in doc.unread], ["vlm_truncated"])
        self.assertEqual(doc.pages[0].coverage["status"], "partial")

    def test_the_v4_arm_reads_once_and_v5_reads_an_unclean_page_again(self):
        _, calls = self.run_pass([("loop_stopped", TABLE)], routes=("ocr",))
        self.assertEqual(calls, [False])
        doc, calls = self.run_pass([("loop_stopped", TABLE), ("ok", TABLE)], routes=("ocr",),
                                   config=replace(CONFIG, arm="v5"))
        self.assertEqual(calls, [False, True])
        self.assertEqual(doc.pages[0].signals["vlm"]["decode"], "A")
        self.assertEqual(doc.pages[0].signals["vlm"]["status"], "ok")
        _, calls = self.run_pass([("ok", TABLE)], routes=("ocr",), config=replace(CONFIG, arm="v5"))
        self.assertEqual(calls, [False])

    def test_text_layer_pages_are_not_read_and_nothing_loads_without_ocr_pages(self):
        with patch.object(VlmReader, "load", autospec=True) as load:
            doc = heocr_doc(("text_layer", "none"))
            read_pages(doc, tiff(2), CONFIG)
        load.assert_not_called()
        self.assertEqual(doc.options["vlm"]["router"], "v03")
        self.assertTrue(all("vlm" not in p.signals for p in doc.pages))

    def test_a_missing_runtime_or_a_failed_reading_keeps_heocrs_reading(self):
        doc = heocr_doc(("ocr",))
        with patch.object(VlmReader, "load", side_effect=ImportError):
            read_pages(doc, tiff(1), CONFIG)
        self.assertEqual(doc.unread[-1].reason, "vlm_unavailable")
        self.assertEqual(doc.blocks[0].source, "ocr")
        with patch.object(VlmReader, "load", side_effect=ValueError("not the pinned adapter")):
            read_pages(heocr_doc(("ocr",)), tiff(1), CONFIG)
        doc = heocr_doc(("ocr",))
        with patch.object(VlmReader, "load", autospec=True, side_effect=stub_load), \
                patch.object(VlmReader, "generate", side_effect=RuntimeError("out of memory")):
            read_pages(doc, tiff(1), CONFIG)
        self.assertEqual(doc.pages[0].route, "ocr")
        self.assertIn("vlm_inference_failed", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].signals["vlm"]["status"], "error:RuntimeError")


class WiringTest(unittest.TestCase):
    def test_extract_runs_heocr_first_then_the_pass(self):
        with patch("heocr.ocr.vlm.read_pages") as pass_:
            doc = extract(tiff(1), vlm=CONFIG)
        pass_.assert_called_once()
        self.assertIs(pass_.call_args.args[0], doc)
        self.assertEqual(pass_.call_args.args[2], CONFIG)
        with patch("heocr.ocr.vlm.read_pages") as pass_, patch("heocr.ocr.vlm.auto_config", return_value=None):
            extract(tiff(1))
        pass_.assert_not_called()
        auto = replace(CONFIG, tables_only=True)
        with patch("heocr.ocr.vlm.read_pages") as pass_, patch("heocr.ocr.vlm.auto_config", return_value=auto) as found:
            extract(tiff(1))
        pass_.assert_called_once()
        self.assertEqual(pass_.call_args.args[2], auto)
        with patch("heocr.ocr.vlm.read_pages") as pass_, patch("heocr.ocr.vlm.auto_config", return_value=auto) as found:
            extract(tiff(1), vlm=None)
            extract(tiff(1), ocr=False)
            extract("שלום".encode())
        found.assert_not_called()
        pass_.assert_not_called()

    def test_extract_refuses_what_the_pass_cannot_read(self):
        with self.assertRaisesRegex(ValueError, "PDFs and image files"):
            extract("שלום".encode(), vlm=CONFIG)
        with self.assertRaisesRegex(ValueError, "OCR"):
            extract(tiff(1), vlm=CONFIG, ocr=False)
        with self.assertRaisesRegex(ValueError, "VlmConfig"):
            extract(tiff(1), vlm={"base": "x"})

    def test_config_checks(self):
        for args, kwargs in ((("", "a"), {}), (("https://x", "a"), {}), (("b", ""), {}), (("b", "hf://o/r"), {}),
                             (("b", "a"), {"arm": "v9"}), (("b", "a"), {"device": "tpu"}),
                             (("b", "a"), {"max_new_tokens": 0})):
            with self.assertRaises(ValueError):
                VlmConfig(*args, **kwargs)
        VlmConfig("b", "hf://HeOCR/adapter@" + "a" * 40, arm="v5")

    def test_cli_opt_in(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.tiff"
            path.write_bytes(tiff(1))
            with patch("heocr.cli.extract", return_value=Document("0" * 64, 1, "tiff", "magic")) as call, \
                    redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                main([str(path), "--vlm-base", "base", "--vlm-adapter", "adapter", "--vlm-arm", "v5",
                      "--vlm-device", "cpu", "-q"])
            config = call.call_args.kwargs["vlm"]
            self.assertEqual((str(config.base), config.adapter, config.arm, config.device), ("base", "adapter", "v5", "cpu"))
            with patch("heocr.cli.extract", return_value=Document("0" * 64, 1, "tiff", "magic")) as call, \
                    redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                main([str(path), "-q"])
            self.assertEqual(call.call_args.kwargs["vlm"], "auto")
            with patch("heocr.cli.extract", return_value=Document("0" * 64, 1, "tiff", "magic")) as call, \
                    redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                main([str(path), "--no-vlm", "-q"])
            self.assertIsNone(call.call_args.kwargs["vlm"])
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.assertNotEqual(main([str(path), "--vlm-base", "base", "-q"]), 0)
                self.assertNotEqual(main([str(path), "--no-vlm", "--vlm-base", "base", "--vlm-adapter", "a", "-q"]), 0)


class PinsTest(unittest.TestCase):
    def test_only_the_pinned_adapter_files_load(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
            (root / "adapter_model.safetensors").write_bytes(b"weights")
            config = VlmConfig("base", root, mode="light")
            with self.assertRaisesRegex(ValueError, "not the pinned"):
                _verified_adapter(config)
            arm = replace(ARMS[LIGHT], adapter_sha256=hashlib.sha256(b"weights").hexdigest(),
                          adapter_config_sha256=hashlib.sha256((root / "adapter_config.json").read_bytes()).hexdigest())
            with patch.dict(vlm.ARMS, {LIGHT: arm}):
                self.assertEqual(_verified_adapter(config), root)

    def test_light_fetches_only_the_pinned_pair_and_checks_the_bytes(self):
        config = VlmConfig("base", mode="light")
        repo, revision = config.adapter.removeprefix("hf://").split("@")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []

            def download(model, name, *, revision, headers):
                calls.append((model, name, revision))
                return str(root / name)

            hub = SimpleNamespace(hf_hub_download=download)
            utils = SimpleNamespace(HfHubHTTPError=OSError)
            (root / "adapter_config.json").write_bytes(b"{}")
            weights = root / "adapter_model.safetensors"
            weights.write_bytes(b"fixture")
            arm = replace(ARMS[LIGHT], adapter_sha256=hashlib.sha256(b"fixture").hexdigest(),
                          adapter_config_sha256=hashlib.sha256(b"{}").hexdigest())
            with patch.dict(sys.modules, {"huggingface_hub": hub, "huggingface_hub.utils": utils}), \
                    patch.dict(ARMS, {LIGHT: arm}):
                self.assertEqual(_verified_adapter(config), root)
                self.assertEqual(calls, [(repo, "adapter_config.json", revision),
                                         (repo, "adapter_model.safetensors", revision)])
                weights.write_bytes(b"wrong")
                with self.assertRaisesRegex(ValueError, "not the pinned"):
                    _verified_adapter(config)

    def test_arms_are_complete_pins(self):
        for arm in ARMS.values():
            self.assertRegex(arm.adapter_sha256, r"\A[0-9a-f]{64}\Z")
            self.assertRegex(arm.adapter_config_sha256, r"\A[0-9a-f]{64}\Z")
        self.assertIn(LIGHT, ARMS)

    def test_a_cache_snapshot_names_its_revision(self):
        rev = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
        self.assertEqual(_base_revision(Path("/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots") / rev), rev)
        self.assertIsNone(_base_revision(Path("/models/qwen8b")))


if __name__ == "__main__":
    unittest.main()
