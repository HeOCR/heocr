"""Optional local Dicta prior for marks supported by the line reader's frames."""

from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from heocr.models import pin_sha256
from heocr.ocr.convention import CONVENTIONS
from heocr.ocr.crnn import ctc_characters

_MARKS = "\u05b0-\u05bd\u05bf\u05c1\u05c2\u05c7"
_WORD = re.compile(rf"(?:[א-ת][{_MARKS}]*)+")
_GLYPH = re.compile(rf"([א-ת])([{_MARKS}]*)")
_MARKS_ONLY = re.compile(rf"[{_MARKS}]*")
_STRIP = re.compile(rf"[{_MARKS}]")
_EXTRA = frozenset("\u05bd\u05bf")  # Dicta does not predict meteg or rafe
_STRENGTH = {"biblical": .25, "modern": .25, "liturgical": .5}
EXPORT_NAME = "dicta-menaked-4dfc20b9.onnx"
EXPORT_SHA256 = "2de86bb4dbf9522e746122eb17e5781f9093c3c7ada93932508da27fc75035bc"
_CLEAR_MARK = .94
_INK_MARGIN = 1.5


def _bare(text):
    return _STRIP.sub("", unicodedata.normalize("NFD", text))


def _log_probs(logits):
    return logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)


def _ctc(frames, symbols):
    """Sum the image probability of paths that emit one fixed symbol sequence."""
    target = np.zeros(2 * len(symbols) + 1, dtype=np.int64)
    target[1::2] = symbols
    skip = np.r_[False, False, (target[2:] != 0) & (target[2:] != target[:-2])]
    state = np.full(len(target), -np.inf)
    state[0] = 0.
    one = np.full_like(state, -np.inf)
    two = np.full_like(state, -np.inf)
    for probabilities in frames[:, target]:
        one[1:] = state[:-1]
        two[2:] = state[:-2]
        state = np.logaddexp(np.logaddexp(state, one), np.where(skip, two, -np.inf)) + probabilities
    return float(np.logaddexp(state[-1], state[-2]))


def _substitute(text, matches, replacements):
    for match, word in reversed(list(zip(matches, replacements, strict=True))):
        if match[0] != word:
            text = text[:match.start()] + word + text[match.end():]
    return text


class _WordInk:
    def __init__(self, word, indices, runs, winners, frames, vocabulary):
        self.glyphs = _GLYPH.findall(word)
        self.marks = tuple(mark for _, mark in self.glyphs)
        self.vocabulary = vocabulary
        self.local = []
        boundaries = [max(0, runs[0][0] - 4),
                      *((one[1] + two[0]) // 2 for one, two in zip(runs, runs[1:])),
                      min(len(frames), runs[-1][1] + 4)]
        first, last = min(indices), max(indices)
        self.frames = frames[boundaries[first]:boundaries[last + 1]]
        self.raw_symbols = tuple(int(winners[a]) for a, _ in runs[first:last + 1])
        start = 0
        for _, marks in self.glyphs:
            positions = indices[start:start + 1 + len(marks)]
            left, right = min(positions), max(positions)
            if right - left + 1 != len(positions):
                raise ValueError("interleaved glyph frames")
            strong = {mark for pos, mark in zip(positions[1:], marks, strict=True)
                      if np.exp(frames[runs[pos][0]:runs[pos][1]].max()) >= _CLEAR_MARK}
            local = frames[boundaries[left]:boundaries[right + 1]]
            ids = tuple(int(winners[a]) for a, _ in runs[left:right + 1])
            self.local.append((local, strong, ids))
            start += len(positions)

    def _choices(self, position, prior):
        base, original = self.glyphs[position]
        local, strong, old_ids = self.local[position]
        options = {}
        for option, likelihood in prior.items():
            marks = unicodedata.normalize("NFD", "".join(c for c in original if c in _EXTRA and c not in option) + option)
            options[marks] = float(np.logaddexp(options.get(marks, -np.inf), likelihood))
        ordered = dict(sorted(options.items(), key=lambda item: -item[1])[:8])
        ordered[original] = options.get(original, -30.)
        baseline = _ctc(local, old_ids)
        choices = [(original, old_ids, baseline, ordered[original])]
        for marks, likelihood in ordered.items():
            if marks == original or not strong.issubset(marks) or any(c not in self.vocabulary for c in marks):
                continue
            ids = tuple(self.vocabulary[c] for c in (base + marks)[::-1])
            evidence = _ctc(local, ids)
            if np.isfinite(evidence) and evidence >= baseline - _INK_MARGIN:
                choices.append((marks, ids, evidence, likelihood))
        return choices

    def vote(self, priors):
        """Resolve ambiguous liturgical marks using local evidence at each letter."""
        result = []
        for i, (base, original) in enumerate(self.glyphs):
            choices = self._choices(i, priors[i])
            # The first choice is always the printed reading. Compare its
            # share of the viable CTC paths with Dicta's best supported vote.
            visual = np.array([option[2] for option in choices])
            support = np.exp(visual[0] - np.logaddexp.reduce(visual))
            marks, _, _, likelihood = max(choices, key=lambda choice: choice[3])
            probability = np.exp(likelihood)
            result.append(base + (marks if probability >= .90 and probability > support else original))
        return "".join(result)

    def read(self, priors, strength):
        paths = [(0., (), ())]
        for i, prior in enumerate(priors):
            choices = self._choices(i, prior)
            paths = sorted(((total + image + strength * language, (*marks, mark), ids + prefix)
                            for total, marks, prefix in paths for mark, ids, image, language in choices),
                           reverse=True)[:4]
        baseline = _ctc(self.frames, self.raw_symbols)
        for _, marks, ids in paths:
            if marks == self.marks:
                break
            if _ctc(self.frames, ids) >= baseline - _INK_MARGIN:
                return "".join(base + marks[i] for i, (base, _) in enumerate(self.glyphs))
        return "".join(base + marks for base, marks in self.glyphs)


def _pointed(reading):
    return reading is not None and len(_STRIP.findall(reading.text)) >= 3


def _revise(reader, logits, reading, posterior, convention):
    frames = _log_probs(logits)
    winners = logits.argmax(axis=-1)
    changes = np.flatnonzero(np.r_[True, winners[1:] != winners[:-1], True])
    runs = [(int(a), int(b)) for a, b in zip(changes[:-1], changes[1:]) if winners[a]]
    visual, _ = ctc_characters(winners, reader.alphabet)
    decoded, order = reader._output_logical(visual)
    mapped = list(_WORD.finditer(decoded))
    words = list(_WORD.finditer(reading.text))
    aligned = SequenceMatcher(None, [m[0] for m in words], [m[0] for m in mapped], autojunk=False)
    offsets = [m.start() for m in _WORD.finditer(_bare(reading.text))]
    vocabulary = {char: i + 1 for i, char in enumerate(reader.alphabet)}
    updated = [m[0] for m in words]
    if len(offsets) != len(words):
        return reading
    for left, right, size in aligned.get_matching_blocks():
        for i in range(size):
            word, match = words[left + i][0], mapped[right + i]
            indices = order[match.start():match.end()]
            start = offsets[left + i]
            priors = [posterior.get(start + j) for j in range(len(_bare(word)))]
            if max(indices) - min(indices) + 1 != len(indices) or not all(priors):
                continue
            try:
                ink = _WordInk(word, indices, runs, winners, frames, vocabulary)
            except ValueError:
                continue
            updated[left + i] = (ink.vote(priors) if convention == "liturgical"
                                 else ink.read(priors, _STRENGTH[convention]))
    text = _substitute(reading.text, words, updated)
    if text == reading.text:
        return reading
    alternate = reading.left
    if alternate:
        alternate_words = list(_WORD.finditer(alternate))
        if [m[0] for m in alternate_words] == [m[0] for m in words]:
            alternate = _substitute(alternate, alternate_words, updated)
    return reading._replace(text=text, left=alternate)


class PointingPrior:
    """Run a SHA-pinned, self-contained local ONNX export of Dicta's model."""

    automatic = False

    def __init__(self, model, expected_sha256):
        try:
            from heocr._onnx import runtime
            from tokenizers import Tokenizer

            ort = runtime()
        except ImportError as exc:
            raise ValueError("the local pointing prior requires heocr[nakdan]") from exc
        data = Path(model).read_bytes()
        self.sha256 = sha256(data).hexdigest()
        if self.sha256 != pin_sha256(expected_sha256):
            raise ValueError("pointing prior SHA-256 mismatch")
        options = ort.SessionOptions()
        options.log_severity_level = 3  # errors only: its warnings are about the model file, not the document
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        try:
            self.session = ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise ValueError("cannot load the local pointing prior ONNX export") from exc
        meta = self.session.get_modelmeta().custom_metadata_map
        if (meta.get("heocr.nakdan.schema") != "heocr.nakdan.v1"
                or [i.name for i in self.session.get_inputs()] != ["input_ids", "attention_mask"]
                or [o.name for o in self.session.get_outputs()] != ["nikud", "shin"]):
            raise ValueError("invalid pointing prior ONNX schema")
        try:
            self.tokenizer = Tokenizer.from_str(meta["heocr.nakdan.tokenizer"])
            self.nikud = json.loads(meta["heocr.nakdan.nikud"])
            self.shin = json.loads(meta["heocr.nakdan.shin"])
            if (not isinstance(self.nikud, list) or not self.nikud or not all(
                    isinstance(option, str) and (option == "<MAT_LECT>" or _MARKS_ONLY.fullmatch(option))
                    for option in self.nikud) or self.shin != ["\u05c1", "\u05c2"]):
                raise ValueError("invalid pointing inventory")
        except Exception as exc:
            raise ValueError("invalid pointing prior tokenizer or inventory") from exc

    def _predict(self, texts):
        encoded = self.tokenizer.encode_batch(texts)
        width = max(len(entry.ids) for entry in encoded)
        ids = np.full((len(encoded), width), 3, dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, entry in enumerate(encoded):
            ids[i, :len(entry.ids)] = entry.ids
            mask[i, :len(entry.ids)] = 1
        vowel, shin = map(_log_probs, self.session.run(["nikud", "shin"], {"input_ids": ids, "attention_mask": mask}))
        if vowel.shape != (*ids.shape, len(self.nikud)) or shin.shape != (*ids.shape, len(self.shin)):
            raise ValueError("invalid pointing prior output")
        for i, (entry, text) in enumerate(zip(encoded, texts, strict=True)):
            result = {}
            for position, (start, end) in enumerate(entry.offsets):
                if end - start != 1 or not "א" <= text[start] <= "ת":
                    continue
                alternatives = {}
                dots = zip(self.shin, shin[i, position], strict=True) if text[start] == "ש" else (("", 0.),)
                for dot, dot_probability in dots:
                    for mark, probability in zip(self.nikud, vowel[i, position], strict=True):
                        parts = dot if mark == "<MAT_LECT>" else mark + dot
                        marks = unicodedata.normalize("NFD", parts)
                        alternatives[marks] = float(np.logaddexp(alternatives.get(marks, -np.inf), probability + dot_probability))
                result[start] = alternatives
            yield result

    def reread(self, reader, frames, readings, tags):
        ready = [i for i, reading in enumerate(readings) if _pointed(reading) and len(reading.text) <= 2046
                 and (not self.automatic or CONVENTIONS[tags[i]] != "biblical")]
        if not ready:
            return readings
        texts = [_bare(readings[i].text) for i in ready]
        for i, posterior in zip(ready, self._predict(texts), strict=True):
            readings[i] = _revise(reader, frames[i], readings[i], posterior, CONVENTIONS[tags[i]])
        return readings


def installed_prior():
    """Use the verified local FP32 export only. Never fetch a language model during OCR."""
    from heocr.models import cache_dir

    path = cache_dir() / EXPORT_NAME
    if not path.is_file():
        return None
    try:
        prior = PointingPrior(path, EXPORT_SHA256)
    except (OSError, ValueError):
        return None
    prior.automatic = True
    return prior
