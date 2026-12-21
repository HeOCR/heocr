"""The opt-in non-commercial handwriting reader (--hw-nc): wiring, pins and decoder, on invented input only."""
import io
import json
import struct
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from heocr import extract, validate
from heocr.cli import _parser as build_parser
from heocr.cli import main
from heocr.contract import Document
from heocr.handwriting_page import HandwritingPageConfig, HandwritingPageReader
from heocr.models import HANDWRITING_NC_FILES, download, files_for
from heocr.ocr import handwriting_lines, handwriting_nc as nc


class StandIn:
    licence = "CC-BY-NC-SA-4.0"

    def read(self, image):
        return "", 0.0


class Registry(TestCase):
    def test_five_pinned_files_on_an_immutable_revision(self):
        self.assertEqual(set(HANDWRITING_NC_FILES), set(nc.NC_FILES))
        for role, model in HANDWRITING_NC_FILES.items():
            self.assertEqual(model.licence, "CC-BY-NC-SA-4.0")
            self.assertFalse(model.bundled)
            self.assertRegex(model.sha256, "^[0-9a-f]{64}$")
            self.assertIn(f"/resolve/{model.hf_revision}/{role}", model.url)
            self.assertTrue(model.url.startswith("https://huggingface.co/HeOCR/heocr-reader-handwriting-nc/"))

    def test_download_name_expands_to_the_five_files(self):
        names = files_for("heocr-reader-handwriting-nc")
        self.assertEqual(names, tuple(m.name for m in HANDWRITING_NC_FILES.values()))

    def test_nc_release_has_one_revision_and_its_own_cache_namespace(self):
        bundle = "heocr-reader-handwriting-nc"
        names = files_for(f"{bundle}-v1.2")
        self.assertEqual(names, files_for(bundle))
        self.assertEqual(len(set(names)), 5)
        for model in HANDWRITING_NC_FILES.values():
            self.assertTrue(model.public_id.startswith(f"{bundle}-v1.2-"))
            self.assertEqual(model.hf_revision, "ca2cfccdf67b68843cf34153d336eacd4ec89592")

    def test_v10_cache_does_not_satisfy_an_nc3_download(self):
        model = HANDWRITING_NC_FILES["charset.json"]
        with tempfile.TemporaryDirectory() as cache, patch.dict("os.environ", {"HEOCR_MODELS": cache}):
            old = Path(cache) / f"heocr-reader-handwriting-nc-v1.0-charset{model.suffix}"
            old.write_bytes(b"old")
            with patch("urllib.request.urlopen", side_effect=OSError("offline")) as fetch:
                with self.assertRaises(OSError):
                    download(model.name)
            fetch.assert_called_once()
            self.assertEqual(old.read_bytes(), b"old")

    def test_never_part_of_auto(self):
        from heocr.models import other_files

        self.assertFalse(set(other_files()) & set(files_for("heocr-reader-handwriting-nc")))

    def test_download_knows_each_file(self):
        with tempfile.TemporaryDirectory() as cache, patch.dict("os.environ", {"HEOCR_MODELS": cache}):
            model = HANDWRITING_NC_FILES["charset.json"]
            target = Path(cache) / f"{model.public_id}{model.suffix}"
            with patch("heocr.models.sha256_of", return_value=model.sha256):
                target.write_text("[]")
                self.assertEqual(download(model.name), target)


class Options(TestCase):
    def test_cli_flag_is_off_by_default(self):
        args = build_parser().parse_args(["x.png"])
        self.assertFalse(args.hw_nc)
        self.assertIsNone(args.hw_nc_bundle)
        args = build_parser().parse_args(["--hw-nc", "x.png"])
        self.assertTrue(args.hw_nc)
        self.assertEqual(args.file, ["x.png"])
        self.assertEqual(build_parser().parse_args(["--hw-nc-bundle", "b", "x.png"]).hw_nc_bundle, Path("b"))

    def test_page_config_refuses_two_readers(self):
        with self.assertRaises(ValueError):
            HandwritingPageConfig("kraken-blla", reader_model="m.onnx", reader_sha256="0" * 64, reader_nc=True)
        pins = HandwritingPageConfig("kraken-blla", reader_nc=True).provenance()
        self.assertEqual(pins["reader"], "heocr-reader-handwriting-nc-v1.2")
        self.assertEqual(pins["reader_licence"], "CC-BY-NC-SA-4.0")
        with self.assertRaisesRegex(ValueError, "requires an NC handwriting reader"):
            HandwritingPageConfig("kraken-blla", reader_nc_half_char_lm=True)
        config = HandwritingPageConfig("kraken-blla", reader_nc=True, reader_nc_half_char_lm=True)
        self.assertTrue(config.provenance()["reader_nc_half_char_lm"])
        page_reader = HandwritingPageReader(config)
        reader = StandIn()
        with (patch("heocr.handwriting_page.load_segmenter"),
              patch("heocr.ocr.handwriting_nc.load", return_value=(reader, "local NC", {})) as load):
            page_reader._load()
        load.assert_called_once_with(None, half_char_lm=True)
        self.assertIs(page_reader.reader, reader)

    def test_one_line_route_loads_the_nc_reader_and_names_it(self):
        doc = Document(sha256="0" * 64, size=1, format="png", format_evidence="test")
        doc._ocr_settings, doc._handwriting_lines, doc._handwriting_nc = {"model": "m"}, True, True
        with patch("heocr.ocr.handwriting_nc.load", return_value=(StandIn(), "heocr-reader-handwriting-nc v1.2",
                                                                   {"backbone.fp16.onnx": "sha256:" + "1" * 64})) as load:
            self.assertIsInstance(handwriting_lines._reader(doc), StandIn)
        load.assert_called_once_with(None, half_char_lm=False)
        self.assertEqual(handwriting_lines._tool(doc), "heocr-reader-handwriting-nc v1.2")
        self.assertEqual(doc.components["handwriting_reader_licence"], "CC-BY-NC-SA-4.0")

    def test_missing_download_keeps_the_print_reading(self):
        doc = Document(sha256="0" * 64, size=1, format="png", format_evidence="test")
        doc._ocr_settings, doc._handwriting_lines, doc._handwriting_nc = {"model": "m"}, True, True
        with tempfile.TemporaryDirectory() as cache, patch.dict("os.environ", {"HEOCR_MODELS": cache}):
            self.assertIsNone(handwriting_lines._reader(doc))
        self.assertIn("handwriting_reader_unavailable", doc.flags)

    def test_manuscript_nc_prior_matches_provenance_and_stays_local_to_page_reader(self):
        own = dict(segmenter_model="own.safetensors", segmenter_sha256="a" * 64)
        for segmenter, bundle, explicit, expected in [
            ("kraken-own", True, False, True),
            ("kraken-own", Path("local"), False, True),
            ("kraken-own", True, True, True),
            ("kraken-blla", True, False, False),
            ("ruled", True, False, False),
            ("ruled", True, True, True),
        ]:
            with self.subTest(segmenter=segmenter, bundle=bundle, explicit=explicit):
                config = HandwritingPageConfig(
                    segmenter, reader_nc=bundle, reader_nc_half_char_lm=explicit,
                    **(own if segmenter == "kraken-own" else {}),
                )
                self.assertEqual(config.provenance().get("reader_nc_half_char_lm", False), expected)
                with (patch("heocr.handwriting_page.load_segmenter"),
                      patch.object(nc, "load", return_value=(StandIn(), "local NC", {})) as load):
                    HandwritingPageReader(config)._load()
                load.assert_called_once_with(None if bundle is True else bundle, half_char_lm=expected)
        self.assertNotIn("reader_nc_half_char_lm", HandwritingPageConfig("kraken-own", **own).provenance())

    def test_character_prior_can_suppress_a_visible_manuscript_letter(self):
        # Two independent frames. The second weak letter competes with a blank.
        lp = np.log([[.01, .98, .01], [.29, .01, .70]])
        lm = Mock()
        lm.logprob.side_effect = lambda prefix, c: -5.0 if c == 2 else 0.0
        model = Mock()
        model.logprobs.return_value = lp
        image = np.zeros((8, 16), dtype=np.uint8)
        for half, expected in [(False, "א"), (True, "אב")]:
            reader = nc.Reader(model, ["", "א", "ב"], lm, None, half_char_lm=half)
            text, scores = reader.read_view(image)
            self.assertEqual(text, expected)
            self.assertIs(scores, lp)

    def test_manuscript_balances_only_hebrew_letter_mass_on_letter_frames(self):
        lm = Mock()
        lm.logprob.side_effect = lambda ctx, c: {2: -2., 4: -5.}[c]
        reader = nc.Reader(None, ["", "5", "ב", "'", "ך"], lm, None)
        lp = np.log(np.array([[.05, .02, .54, .01, .38], [.8, .01, .12, .01, .06],
                              [.1, .6, .1, .1, .1], [.1, .1, .1, .6, .1]], dtype=np.float32))
        before = lp.copy()
        scores = reader._balance_letters(lp)
        self.assertEqual(scores[0].argmax(), 4)
        np.testing.assert_array_equal(lp, before)
        np.testing.assert_array_equal(scores[1:], lp[1:])
        np.testing.assert_array_equal(scores[:, [0, 1, 3]], lp[:, [0, 1, 3]])
        np.testing.assert_allclose(np.exp(scores).sum(axis=1), 1., atol=1e-6)
        self.assertEqual([call.args for call in lm.logprob.call_args_list], [((), 2), ((), 4)])

    def test_only_confident_manuscript_views_use_balanced_scores_and_retry_with_original(self):
        model, lm, words = Mock(), Mock(), Mock()
        lm.logprob.side_effect = lambda ctx, c: -2. if c == 1 else -5.
        reader = nc.Reader(model, ["", "א", "ב"], lm, words, half_char_lm=True)
        image = np.zeros((8, 16), dtype=np.uint8)
        for manuscript, peak, balanced in [(True, .9, True), (True, .6, False), (False, .9, False)]:
            with self.subTest(manuscript=manuscript, peak=peak):
                lp = np.log([[.01, peak, .99 - peak]])
                model.logprobs.return_value = lp
                with patch.object(nc, "beam_search", side_effect=[[], [1]] if manuscript else [[1]]) as beam:
                    text, original = reader.read_view(image, manuscript=manuscript)
                self.assertEqual(text, "א")
                self.assertIs(original, lp)
                first = beam.call_args_list[0].args[0]
                self.assertEqual(bool(first[0, 2] > lp[0, 2]), balanced)
                self.assertIs(beam.call_args.args[0], lp)
                self.assertIs(beam.call_args.args[2], words)

    def test_manuscript_word_bonus_cannot_override_ink_at_space_or_line_end(self):
        model, lm, words = Mock(), Mock(), Mock()
        lm.logprob.return_value = -1.0
        words.bonus.side_effect = lambda word: 5.0 if word == (2,) else 0.0
        chars = ["", "א", "ב"] + ["?"] * (nc.SPACE - 3) + [" "]
        reader = nc.Reader(model, chars, lm, words, half_char_lm=True)
        image = np.zeros((8, 16), dtype=np.uint8)
        # Ink favors alef, the word model favors bet. Test both places
        # where the beam scores a completed word.
        for trailing in ("", " "):
            lp = np.full((1 + len(trailing), len(chars)), -30.)
            lp[0, 1:3] = np.log([.6, .4])
            if trailing:
                lp[1, nc.SPACE] = 0.
            model.logprobs.return_value = lp
            for manuscript, letter in [(False, "ב"), (True, "א"), (False, "ב")]:
                with self.subTest(trailing=trailing, manuscript=manuscript):
                    words.reset_mock()
                    text, scores = reader.read_view(image, manuscript=manuscript)
                    self.assertEqual(text, letter + trailing)
                    self.assertIs(scores, lp)
                    self.assertEqual(words.bonus.called, not manuscript)

    def test_blank_manuscript_view_reuses_logits_for_original_word_score(self):
        model, lm, words = Mock(), Mock(), Mock()
        lp = np.log([[.4, .6]])
        model.logprobs.return_value = lp
        reader = nc.Reader(model, ["", "א", " "], lm, words, half_char_lm=True)
        for blank in ([], [2]):
            with self.subTest(blank=blank), patch.object(nc, "beam_search", side_effect=[blank, [1]]) as beam:
                model.reset_mock()
                text, scores = reader.read_view(np.zeros((8, 16), dtype=np.uint8), manuscript=True)
                self.assertEqual(text, "א")
                self.assertIs(scores, lp)
                model.logprobs.assert_called_once()
                first, retry = beam.call_args_list
                self.assertIsNone(first.args[2])
                self.assertIs(retry.args[2], words)
                self.assertIs(retry.args[0], first.args[0])
                self.assertEqual(first.kwargs, retry.kwargs)
                self.assertEqual(retry.kwargs["length_bonus"], 0.)

    def test_uncertain_manuscript_view_does_not_reward_an_extra_letter(self):
        # The first letter is clear. On the second frame of ink, the length
        # bonus alone makes a weak second letter beat a blank.
        model, lm = Mock(), Mock()
        lm.logprob.side_effect = lambda prefix, c: -5.0 if c == 2 else 0.0
        image = np.zeros((8, 16), dtype=np.uint8)
        lp = np.log([[.24, .75, .01], [.34, .01, .65]] + [[.998, .001, .001]] * 10)
        self.assertGreater(nc.confidence(lp, False), .9)
        self.assertLess(nc.confidence(lp, True), .8)
        model.logprobs.return_value = lp
        reader = nc.Reader(model, ["", "א", "ב"], lm, None, half_char_lm=True)
        for manuscript, expected in [(False, "אב"), (True, "א"), (False, "אב")]:
            text, scores = reader.read_view(image, manuscript=manuscript)
            self.assertEqual(text, expected)
            self.assertIs(scores, lp)

    def test_manuscript_length_bonus_is_per_view_and_preserves_character_weight(self):
        model = Mock()
        low, high = np.log([[.4, .6]]), np.log([[.1, .9]])
        model.logprobs.side_effect = [low, high, low]
        reader = nc.Reader(model, ["", "א"], Mock(), None, half_char_lm=True)
        with patch.object(nc, "beam_search", return_value=[1]) as beam:
            line = reader.read_line(np.zeros((8, 16), dtype=np.uint8), manuscript=True)
        self.assertEqual([call.kwargs["length_bonus"] for call in beam.call_args_list], [0., .6, 0.])
        self.assertEqual([call.kwargs["lm_weight"] for call in beam.call_args_list], [.2] * 3)
        self.assertEqual(line["confidence"], nc.confidence(low, False))
        self.assertEqual(model.logprobs.call_count, 3)

    def test_half_char_lm_changes_only_its_decoder_weight(self):
        model = Mock()
        model.logprobs.return_value = np.zeros((2, 2), dtype=np.float32)
        image = np.zeros((8, 16), dtype=np.uint8)
        lm, words = Mock(), Mock()
        baseline = nc.Reader(model, ["", "א"], lm, words)
        half = nc.Reader(model, ["", "א"], lm, words, half_char_lm=True)
        with patch("heocr.ocr.handwriting_nc.beam_search", return_value=[1]) as beam:
            self.assertEqual(baseline.read_view(image)[0], "א")
            self.assertEqual(half.read_view(image)[0], "א")
        self.assertEqual(beam.call_args_list[0].kwargs["lm_weight"], 0.4)
        self.assertEqual(beam.call_args_list[1].kwargs["lm_weight"], 0.2)
        self.assertEqual(beam.call_args_list[1].kwargs, beam.call_args_list[0].kwargs | {"lm_weight": 0.2})


class DeclaredLine(TestCase):
    @staticmethod
    def png():
        stream = io.BytesIO()
        Image.new("L", (80, 20), 242).save(stream, format="PNG")
        return stream.getvalue()

    def test_reads_nc_without_the_print_pipeline(self):
        reader = StandIn()
        with patch.object(reader, "read", return_value=("כתב יד 123", 0.45)) as read, patch(
                "heocr.ocr.handwriting_nc.load",
                return_value=(reader, "local NC", {"backbone.fp16.onnx": "sha256:" + "1" * 64})), patch(
                "heocr.pdf.reader._ocr_page", side_effect=AssertionError("print must not run")):
            doc = extract(self.png(), handwriting_nc=True, handwriting_nc_line=True)
        read.assert_called_once()
        self.assertEqual(read.call_args.args[0].size, (80, 20))
        self.assertEqual(doc.text.strip(), "כתב יד 123")
        self.assertEqual(doc.pages[0].signals["handwriting_lines"], {"reason": "declared_nc_line", "chosen": True})
        self.assertEqual(doc.components["handwriting_reader_licence"], "CC-BY-NC-SA-4.0")
        self.assertEqual(validate(json.loads(doc.to_json())), [])

    def test_empty_result_is_reported(self):
        with patch("heocr.ocr.handwriting_nc.load", return_value=(
                StandIn(), "local NC", {"backbone.fp16.onnx": "sha256:" + "1" * 64})):
            doc = extract(self.png(), handwriting_nc=True, handwriting_nc_line=True)
        self.assertFalse(doc.text.strip())
        self.assertEqual(doc.pages[0].coverage["status"], "unread")
        self.assertEqual(doc.unread[0].reason, "handwriting_reader_no_text")

    def test_cli_reads_with_the_requested_local_bundle(self):
        reader = StandIn()
        with tempfile.TemporaryDirectory() as directory, patch.object(
                reader, "read", return_value=("כתב יד", 0.5)), patch(
                "heocr.ocr.handwriting_nc.load",
                return_value=(reader, "local NC", {"backbone.fp16.onnx": "sha256:" + "1" * 64})) as load, patch(
                "sys.stderr", new_callable=io.StringIO):
            root = Path(directory)
            source, output = root / "line.png", root / "out.txt"
            source.write_bytes(DeclaredLine.png())
            self.assertEqual(main([str(source), "--hw-nc-bundle", str(root), "--hw-nc-line", "--hw-nc-half-char-lm",
                                   "-o", str(output)]), 0)
            self.assertEqual(output.read_text(encoding="utf-8").strip(), "כתב יד")
        load.assert_called_once_with(root, half_char_lm=True)

    def test_requires_an_nc_reader_and_single_frame(self):
        with self.assertRaisesRegex(ValueError, "NC handwriting reader"):
            extract(self.png(), handwriting_nc_line=True)
        with self.assertRaisesRegex(ValueError, "NC handwriting reader"):
            extract(self.png(), handwriting_nc_half_char_lm=True)
        stream = io.BytesIO()
        image = Image.new("L", (8, 8))
        image.save(stream, format="TIFF", save_all=True, append_images=[image.copy()])
        with self.assertRaisesRegex(ValueError, "single-frame image"):
            extract(stream.getvalue(), handwriting_nc=True, handwriting_nc_line=True)
        args = build_parser().parse_args(["--hw-nc-bundle", "b", "--hw-nc-line", "x.png"])
        self.assertTrue(args.hw_nc_line)
        self.assertFalse(build_parser().parse_args(["x.png"]).hw_nc_line)


class Decoder(TestCase):
    """Invented 4-class model: blank, א, ב, space."""

    def test_only_shared_isolated_hebrew_insertions(self):
        best = "שלם לכולם"
        self.assertEqual(nc._restore_letters(best, [best, "שלום לכולם", "שלום לכולם!"]), "שלום לכולם")
        for other, last in [
            ("שלום לכולם", best), ("שלום לכולם", "שלים לכולם"),
            ("שלום לכולם", ""), ("שילוב לכולם", "שילוב לכולם"),
            ("שלם 2לכולם", "שלם 2לכולם"), ("שם לכולם", "שם לכולם"),
            ("שלם לכלם", "שלם לכלם"), ("שלום לכולם", "שלום לכולם" + "א" * 256),
        ]:
            with self.subTest(other=other, last=last):
                self.assertEqual(nc._restore_letters(best, [best, other, last]), best)
        self.assertEqual(nc._restore_letters("", ["", "א", "א"]), "")

    def test_only_unambiguous_manuscript_marks_at_matching_gaps(self):
        restore = nc._restore_manuscript_marks
        best = "תשרי תשפד עמ"
        for marked in ['תשרי תשפ"ד עמ', "תשרי תשפ״ד עמ׳", "תשרי תשפד עמ'"]:
            with self.subTest(marked=marked):
                self.assertEqual(restore(best, [best, marked, best]), marked)
                self.assertEqual(restore(best, [best, marked, marked]), marked)
        for alternate, third in [
            ("תשרי תשפ״ד עמ", "תשרי תשפ׳ד עמ"),
            ("תשרי תשפ״ד עמ", "תשרי תש״פד עמ"),
            ("תשרי תשפ״ד עמ", ""),
            ("תשרי תשפ״ד עמ", "א" * 257),
            ("תשרי תשפ״ה עמ", best),
            ("תשרי תשפד עמ״", best),
            ("תשרי ״תשפד עמ", best),
            ("תשרי תשפד ׳ עמ", best),
        ]:
            with self.subTest(alternate=alternate, third=third):
                self.assertEqual(restore(best, [best, alternate, third]), best)
        for plain, other in [("אב2", "א״ב2"), ("א", "א׳"), ("AB", "A'B"), ("תשפ״ד", "תש׳פ״ד")]:
            self.assertEqual(restore(plain, [plain, other, plain]), plain)

    def test_mark_recovery_uses_only_existing_manuscript_views(self):
        reader = nc.Reader(None, [], None, None)
        image = np.zeros((8, 16), dtype=np.uint8)
        views = [(text, np.log([[1 - p, p]])) for text, p in
                 [("צהר", .95), ("צה״ר", .85), ("צהר", .8)]]
        with patch.object(reader, "read_view", side_effect=views * 2) as decode:
            plain = reader.read_line(image)
            manuscript = reader.read_line(image, manuscript=True)
        self.assertEqual(plain["text"], "צהר")
        self.assertEqual(manuscript["text"], "צה״ר")
        self.assertEqual(plain["confidence"], manuscript["confidence"])
        self.assertEqual(decode.call_count, 6)

    def test_manuscript_uses_existing_views_and_preserves_confidence(self):
        from heocr.handwriting_page import TextLine, read_lines

        reader = object.__new__(nc.NCLineReader)
        reader.reader = nc.Reader(None, [], None, None)
        line = TextLine((), ((0, 0), (50, 0), (50, 15), (0, 15)))
        sheet = Image.new("L", (51, 16), 255)
        views = [(text, np.log([[1 - p, p]])) for text, p in
                 [("שלם", .95), ("שלום", .8), ("שלום", .7)]]
        with patch.object(reader.reader, "read_view", side_effect=views * 3) as decode:
            baseline = reader.read(sheet)
            self.assertEqual(baseline[0], "שלם")
            for name, expected in [("kraken-own", "שלום"), ("ruled", "שלם")]:
                segmenter = Mock(spec=["name", "segment"])
                segmenter.name = name
                segmenter.segment.return_value = [line]
                result, = read_lines(sheet, segmenter, reader).read
                self.assertEqual(result.text, expected)
                self.assertEqual(result.confidence, baseline[1])
            self.assertEqual(decode.call_count, 9)

    def test_greedy_and_beam_without_lm(self):
        lp = np.log(np.array([[.1, .8, .05, .05], [.1, .8, .05, .05], [.8, .1, .05, .05], [.1, .05, .8, .05]], "f4"))
        self.assertEqual(nc.greedy(lp), [1, 2])

    def test_topk_ties_go_to_the_lower_index(self):
        self.assertEqual(nc.topk_desc(np.array([0.5, 0.9, 0.9, 0.1]), 3), [1, 2, 0])

    def test_pins_are_checked_before_reading(self):
        with tempfile.TemporaryDirectory() as d:
            for name in nc.NC_FILES:
                Path(d, name).write_bytes(b"x")
            with self.assertRaises(ValueError):
                nc.NCLineReader({n: Path(d, n) for n in nc.NC_FILES}, {n: "0" * 64 for n in nc.NC_FILES})

    def _htr_bundle(self, d, **extra):
        files = {}
        for name in nc.HTR_FILES:
            Path(d, name).write_bytes(name.encode())
            files[name] = "sha256:" + nc._sha256(Path(d, name))
        Path(d, "PINS.json").write_text(json.dumps({"name": "nc-test", "format": nc.HTR_FORMAT, "files": files} | extra))
        return files

    def test_htr_format_bundle_loads_the_apache_reader_class_under_the_nc_licence(self):
        with tempfile.TemporaryDirectory() as d, patch("heocr.ocr.handwriting_reader.HandwritingLineReader") as cls:
            files = self._htr_bundle(d)
            reader, tool, pins = nc.load(d)
        self.assertIsInstance(reader, nc.NCHtrLineReader)
        self.assertEqual(reader.licence, "CC-BY-NC-SA-4.0")
        self.assertEqual(tool, "local NC handwriting line reader nc-test")
        self.assertEqual(pins, files)
        self.assertEqual(nc.primary_pin(pins), files["model.onnx"])
        args, kwargs = cls.call_args
        self.assertEqual([a.name for a in args], list(nc.HTR_FILES))
        self.assertEqual(kwargs["model_sha256"], files["model.onnx"].removeprefix("sha256:"))
        self.assertEqual(kwargs["priors_sha256"], files["priors.json.gz"].removeprefix("sha256:"))

    def test_htr_format_reads_through_the_wrapped_reader(self):
        with tempfile.TemporaryDirectory() as d, patch("heocr.ocr.handwriting_reader.HandwritingLineReader") as cls:
            self._htr_bundle(d)
            cls.return_value.read.return_value = ("כתב", 0.9)
            reader, _, _ = nc.load(d)
        image = Image.new("RGB", (40, 16), "white")
        self.assertEqual(reader.read(image), ("כתב", 0.9))
        cls.return_value.read.assert_called_once_with(image)

    def test_htr_format_ignores_half_char_lm_and_refuses_unknown_formats(self):
        with tempfile.TemporaryDirectory() as d, patch("heocr.ocr.handwriting_reader.HandwritingLineReader"):
            self._htr_bundle(d)
            self.assertIsInstance(nc.load(d, half_char_lm=True)[0], nc.NCHtrLineReader)
            self.assertEqual(nc.bundle_format(d), nc.HTR_FORMAT)
            self._htr_bundle(d, format="other")
            with self.assertRaises(ValueError):
                nc.load(d)
        self.assertEqual(nc.bundle_format(None), "mishkefet")

    def test_manuscript_page_loads_an_htr_format_bundle(self):
        # kraken-own pages ask for the half character LM by default; this format has none and must still load.
        with tempfile.TemporaryDirectory() as d, patch("heocr.ocr.handwriting_reader.HandwritingLineReader"):
            self._htr_bundle(d)
            config = HandwritingPageConfig("kraken-own", segmenter_model=Path(d, "seg.safetensors"),
                                            segmenter_sha256="0" * 64, reader_nc=Path(d))
            self.assertTrue(config._use_half_char_lm)
            page_reader = HandwritingPageReader(config)
            with patch("heocr.handwriting_page.load_segmenter"):
                page_reader._load()
            self.assertIsInstance(page_reader.reader, nc.NCHtrLineReader)
            self.assertEqual(page_reader.load_error, 0)
            self.assertEqual(nc.primary_pin(page_reader.nc_pins), json.loads(Path(d, "PINS.json").read_text())["files"]["model.onnx"])

    def test_cli_refuses_half_char_lm_with_an_htr_bundle_and_keeps_mishkefet_credit(self):
        with tempfile.TemporaryDirectory() as d:
            self._htr_bundle(d)
            source = Path(d, "line.png"); source.write_bytes(DeclaredLine.png())
            with patch("sys.stderr", new_callable=io.StringIO) as err:
                self.assertNotEqual(main([str(source), "--hw-nc-bundle", d, "--hw-nc-line", "--hw-nc-half-char-lm"]), 0)
            self.assertIn("character language model", err.getvalue())
        reader = StandIn()
        with tempfile.TemporaryDirectory() as d, patch.object(reader, "read", return_value=("כתב", 0.5)), patch(
                "heocr.ocr.handwriting_nc.load", return_value=(reader, "local NC", {"backbone.fp16.onnx": "sha256:" + "1" * 64})), patch(
                "sys.stderr", new_callable=io.StringIO) as err:
            Path(d, "PINS.json").write_text(json.dumps({"files": {}}))
            source = Path(d, "line.png"); source.write_bytes(DeclaredLine.png())
            self.assertEqual(main([str(source), "--hw-nc-bundle", d, "--hw-nc-line", "-o", str(Path(d, "o.txt"))]), 0)
            self.assertIn("Mishkefet-v1", err.getvalue())

    def test_mishkefet_bundles_keep_their_pin_and_reader(self):
        self.assertEqual(nc.primary_pin({"backbone.fp16.onnx": "sha256:" + "1" * 64}), "sha256:" + "1" * 64)
        with tempfile.TemporaryDirectory() as d:
            for name in nc.NC_FILES:
                Path(d, name).write_bytes(b"x")
            Path(d, "PINS.json").write_text(json.dumps({"files": {n: "0" * 64 for n in nc.NC_FILES}}))
            with self.assertRaises(ValueError):  # still the Mishkefet loader, which checks each pin
                nc.load(d)

    def test_one_line_route_names_an_htr_format_nc_reader_by_its_model_pin(self):
        doc = Document(sha256="0" * 64, size=1, format="png", format_evidence="test")
        doc._ocr_settings, doc._handwriting_lines, doc._handwriting_nc = {"model": "m"}, True, "bundle"
        pins = {"model.onnx": "sha256:" + "2" * 64, "alphabet.json": "sha256:" + "3" * 64,
                "priors.json.gz": "sha256:" + "4" * 64}
        with patch("heocr.ocr.handwriting_nc.load", return_value=(StandIn(), "local NC handwriting line reader x", pins)):
            self.assertIsInstance(handwriting_lines._reader(doc), StandIn)
        self.assertEqual(doc.components["handwriting_reader:local NC handwriting line reader x"], pins["model.onnx"])
        self.assertEqual(doc.components["handwriting_reader_licence"], "CC-BY-NC-SA-4.0")

    def test_head_and_lm_formats(self):
        with tempfile.TemporaryDirectory() as d:
            w = np.arange(6, dtype="<f4").reshape(3, 2)
            Path(d, "head.bin").write_bytes(b"MKH1" + struct.pack("<II", 3, 2) + w.tobytes() + np.ones(3, "<f4").tobytes())
            got_w, got_b = nc.read_head(Path(d, "head.bin"))
            np.testing.assert_array_equal(got_w, w)
            np.testing.assert_array_equal(got_b, np.ones(3, "f4"))
            Path(d, "charset.json").write_text(json.dumps(["", "א"]), encoding="utf-8")
            self.assertEqual(nc.charset(Path(d, "charset.json")), ["", "א"])
