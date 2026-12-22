"""Opt-in whole-page vision reading behind heocr's own reading, in two modes.

- **heavy** (the default when the pass is asked for): Qwen3-VL-32B with a HeOCR LoRA adapter merged into a bf16 copy
  of the base, served with vLLM, pages read in batches. One CUDA GPU with 80 GB of memory; the ``heocr[heavy]`` extra.
- **light**: Qwen3-VL-8B with a HeOCR LoRA adapter through HF transformers, one page at a time (bf16, about 20 GB in
  practice); the ``heocr[vlm]`` extra.

heocr reads the document first, as it always does. Then every page that heocr read by OCR is read again by the
model, and the router keeps one of the two readings per page (no mixing of values):

- heocr's page is kept when the model's reading has no table cell at all, or when it did not end cleanly
  (status other than ``ok``) and has fewer than half as many words as heocr's page (router v02, both modes);
- in the light mode (router v03), heocr's page is also kept when heocr's page has at least ``MIN_NUMBERS`` numbers
  (tokens of two digits or more) and the model's reading has fewer than ``Arm.number_share`` (0.9) times as many:
  the 8B arm can end cleanly yet leave out rows of a long table;
- otherwise the model's page replaces heocr's.

Pages with a text layer keep heocr's reading. With ``tables_only`` (the automatic pass, ``auto_config``), only pages on
which heocr found a table are read again. Decoding is greedy, with a light repetition penalty and a stop on a
looping tail; an arm may also stop on repeated table rows and read a page that did not end cleanly a second time
with a stronger penalty ("decode A"). Which model and adapter are used, and how they decode, is one pinned arm in
``ARMS``; ``MODES`` names the arm of each mode. Neither mode is ever on by default.
"""

from dataclasses import dataclass
import hashlib
import html
import importlib.util
import json
import os
from pathlib import Path
import re
import time

from heocr.contract import Document, Unread, time_left, time_limit_reached, time_up
from heocr.models import pin_sha256, sha256_of

PROMPT = ("Transcribe every visible word in this Hebrew document page in logical reading order. "
          "Keep the original spelling, punctuation, numbers and script. Use paragraphs for text and HTML "
          "tables in their original position, with cells from the start of each row and row/column spans. "
          "Return only the transcription. If you cannot read the full page, return <incomplete/>.")
PROMPT_SHA256 = "56151a1b171d3ee3a5c1d97e0c73be6fac2c043fb2f28818e92d65e354829b49"
BASE_MODEL = "Qwen/Qwen3-VL-8B-Instruct"  # the light arms' base
BASE_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
HEAVY_BASE_MODEL = "Qwen/Qwen3-VL-32B-Instruct"
HEAVY_BASE_REVISION = "0cfaf48183f594c314753d30a4c4974bc75f3ccb"
LIGHT_ADAPTER_HUB = "hf://HeOCR/heocr-vlm-documents-light@f40d43ce8878bc2296e8755936645e25b3141e56"
# The heavy adapter, heocr-vlm-documents v6.0 on Hugging Face (tag v6.0), at its commit: the default when no adapter is given.
HEAVY_ADAPTER_HUB: str | None = "hf://HeOCR/heocr-vlm-documents@9f560cf768a9018c768e1bb78195d05905a41382"
EOS = "<|im_end|>"
MAX_PIXELS = 2_352_000
MAX_NEW_TOKENS = 8192
RENDER_DPI = 200
# Loop stop: every CHECK_EVERY tokens, a tail that repeats a period of at most MAX_PERIOD tokens MIN_REPEATS times
# over at least MIN_SPAN tokens ends the reading. Row stop: the last ROW_REPEATS complete rows are the same row.
MIN_REPEATS, MAX_PERIOD, CHECK_EVERY, MIN_SPAN = 4, 256, 16, 256
ROW_REPEATS, ROW_WINDOW = 3, 4096
FALLBACK_SHARE = 0.5
MIN_NUMBERS = 20  # router v03: heocr's page must show this many numbers before a count of numbers is compared


@dataclass(frozen=True)
class Arm:
    """One registered model and its decoding: the adapter's pins and what the first and second readings do."""

    name: str
    adapter_sha256: str  # adapter_model.safetensors
    adapter_config_sha256: str  # adapter_config.json
    repetition_penalty: float = 1.05
    row_stop: bool = False
    decode_a: bool = False  # read a page that did not end cleanly again, with the settings below
    decode_a_repetition_penalty: float = 1.1
    engine: str = "transformers"  # "transformers": one page at a time; "vllm": the adapter merged, pages in batches
    base_model: str = BASE_MODEL
    base_revision: str = BASE_REVISION
    hub: str | None = None  # the adapter's default pinned hf:// reference, once it is published
    number_share: float | None = None  # router v03: keep heocr's page when the reading has fewer numbers than this share

    @property
    def router(self) -> str:
        return "v02" if self.number_share is None else "v03"


ARMS = {
    # vlm-dev-v2 arms (restricted-eval #3223 and #3224). Both are LoRA adapters (r 16, q/v projections) on the 8B base.
    # v4 is the light mode's arm and routes by v03 (a reading with under 0.9 of heocr's numbers keeps heocr's page).
    "v4": Arm("heocr-vlm-documents v4", "8e3c3370874b27cd53c2234fbaa018a0d129df12640db29ea2b9aad3bf727f1a",
              "48f3d213845a47caa94951780461c7b7841be83b8786c406da30cb508f1964e2", number_share=0.9, hub=LIGHT_ADAPTER_HUB),
    "v5": Arm("heocr-vlm-documents v5", "c96d134af6328c540f4ccd3e72c0f0ee9c2857794b24e85c5458f490f67d71cf",
              "ea14896a9ba2154177e23e95038c9b036a32a431a7f127bd75474524914b440e", row_stop=True, decode_a=True),
    # The heavy arm: the v4 recipe (LoRA r 16, q/v projections) on the 32B base, merged into bf16 and served with vLLM
    # ("32B merged-bf16 vLLM + v02"). Loop stop only, as a post-check equal to the light arms' stopping criterion.
    "v6-32b": Arm("heocr-vlm-documents v6", "fa1ccc7a706df8356661f3757ab4cd1a4a2a03947120b37cd7812d2b6f4a5458",
                  "ea14896a9ba2154177e23e95038c9b036a32a431a7f127bd75474524914b440e", engine="vllm",
                  base_model=HEAVY_BASE_MODEL, base_revision=HEAVY_BASE_REVISION, hub=HEAVY_ADAPTER_HUB),
}
MODES = {"heavy": "v6-32b", "light": "v4"}  # each mode's arm; a mode is an engine: heavy = vllm, light = transformers
DEFAULT_MODE = "heavy"
DEFAULT_ARM = MODES[DEFAULT_MODE]
MAX_BATCH = 256

_HF = re.compile(r"hf://([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)@([0-9a-f]{40})\Z")
_ADAPTER_CONFIG = "adapter_config.json"
_ADAPTER_WEIGHTS = "adapter_model.safetensors"
_CELL = re.compile(r"<t[dh]\b[^>]*>.*?</t[dh]>", re.S)
_ROW = re.compile(r"<tr>.*?</tr>", re.S)
_TAG = re.compile(r"<[^>]+>")
_NUMBER = re.compile(r"[(\-]?\d[\d.,%]*\)?")
_SKIPPED_ROUTES = ("text_layer", "none")


def mode_of(arm: str) -> str:
    """The mode an arm belongs to: ``heavy`` for vLLM arms, ``light`` for transformers arms."""
    return "heavy" if ARMS[arm].engine == "vllm" else "light"


@dataclass(frozen=True)
class VlmConfig:
    """Where the base model and the adapter are, and which arm reads. Their identities are the arm's, checked on load.

    ``mode`` (``heavy``, the default, or ``light``) picks the mode's arm; ``arm`` picks one by name and must belong
    to the mode when both are given. Without ``adapter``, the arm's published default is used, and an arm with no
    published adapter is refused. ``batch`` (pages per vLLM batch) and ``merged_dir`` (where merged bf16 copies are
    cached; default under the model cache) apply to the heavy mode only. ``tables_only`` reads again only the pages on
    which heocr found a table.
    """

    base: str | Path
    adapter: str | Path | None = None
    arm: str | None = None
    device: str = "auto"
    max_new_tokens: int = MAX_NEW_TOKENS
    mode: str | None = None
    batch: int = 32
    merged_dir: str | Path | None = None
    tables_only: bool = False

    def __post_init__(self):
        if self.mode is not None and self.mode not in MODES:
            raise ValueError(f"VLM mode must be one of {', '.join(sorted(MODES))}")
        if self.arm is None:
            object.__setattr__(self, "arm", MODES[self.mode or DEFAULT_MODE])
        if self.arm not in ARMS:
            raise ValueError(f"VLM arm must be one of {', '.join(sorted(ARMS))}")
        if self.mode is not None and mode_of(self.arm) != self.mode:
            raise ValueError(f"VLM arm {self.arm} is not a {self.mode} arm")
        arm = ARMS[self.arm]
        heavy = arm.engine == "vllm"
        if not isinstance(self.base, (str, Path)) or not str(self.base):
            raise ValueError("VLM base must be a local snapshot directory of " + arm.base_model)
        if "://" in str(self.base) and (not heavy or str(self.base) != f"hf://{arm.base_model}@{arm.base_revision}"):
            raise ValueError("VLM base must be a local snapshot directory of " + arm.base_model + (
                f", or hf://{arm.base_model}@{arm.base_revision}" if heavy else ""))
        if self.adapter is None:
            if arm.hub is None:
                raise ValueError(f"{arm.name}'s adapter is not published yet: give a local adapter directory "
                                 "or a pinned hf://OWNER/REPO@COMMIT")
            object.__setattr__(self, "adapter", arm.hub)
        if not isinstance(self.adapter, (str, Path)) or not str(self.adapter):
            raise ValueError("VLM adapter needs a local directory or a pinned hf://OWNER/REPO@COMMIT")
        if "://" in str(self.adapter) and not _HF.fullmatch(str(self.adapter)):
            raise ValueError("VLM Hub adapter needs hf://OWNER/REPO@COMMIT")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("VLM device must be 'auto', 'cpu' or 'cuda'")
        if heavy and self.device == "cpu":
            raise ValueError("the heavy VLM mode runs on a CUDA GPU only; use mode='light' on other machines")
        if type(self.max_new_tokens) is not int or not 1 <= self.max_new_tokens <= MAX_NEW_TOKENS:
            raise ValueError(f"VLM max_new_tokens must be between 1 and {MAX_NEW_TOKENS}")
        if type(self.batch) is not int or not 1 <= self.batch <= MAX_BATCH:
            raise ValueError(f"VLM batch must be between 1 and {MAX_BATCH}")
        if self.merged_dir is not None and (not isinstance(self.merged_dir, (str, Path)) or not str(self.merged_dir)):
            raise ValueError("VLM merged_dir must be a directory")
        if type(self.tables_only) is not bool:
            raise ValueError("VLM tables_only must be True or False")


AUTO_ENV = "HEOCR_VLM"  # "off" (or 0, false, no) turns the automatic pass off
LIGHT_ADAPTER_ENV = "HEOCR_VLM_ADAPTER"  # local directory override for the pinned light adapter
LIGHT_MIN_GPU_GIB = 22  # the 8B reads in bf16 in about 20 GB


def _hub_cache() -> Path:
    """The Hugging Face hub cache, as huggingface_hub finds it (HF_HUB_CACHE, HF_HOME, the user's cache)."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser() / "huggingface" / "hub"


def _cached_snapshot(repo: str, revision: str, names=None) -> Path | None:
    """A complete local snapshot of ``repo`` at ``revision`` in the hub cache, or None. Without ``names``, a model
    snapshot: its config, its weight index and every shard the index names. Nothing is downloaded."""
    snapshot = _hub_cache() / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    if names is None:
        try:
            index = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))
            names = {"config.json", *index["weight_map"].values()}
        except (OSError, ValueError, KeyError, AttributeError, TypeError):
            return None
    return snapshot if all((snapshot / name).is_file() for name in names) else None


def _cached_adapter(arm: Arm, override: str = "") -> Path | None:
    names = (_ADAPTER_CONFIG, _ADAPTER_WEIGHTS)
    if override:
        directory = Path(override).expanduser()
        return directory if all((directory / name).is_file() for name in names) else None
    if arm.hub and (hub := _HF.fullmatch(arm.hub)):
        return _cached_snapshot(hub.group(1), hub.group(2), names)
    return None


def auto_config(merged_dir: str | Path | None = None) -> VlmConfig | None:
    """The automatic VLM pass for heocr's default reading, or None when it does not apply: only on a CUDA GPU with
    the memory the arm needs, with the arm's packages installed, and with its pinned base and adapter already on this
    machine (nothing is downloaded or merged for it). The heavy arm is preferred when its merged copy is on disk; then
    the light arm, whose cached adapter can be overridden by ``$HEOCR_VLM_ADAPTER``. Only pages with a detected table
    are read again (``tables_only``). ``$HEOCR_VLM=off`` turns it off. The model files are looked for before torch is
    imported, so a machine without them pays nothing. On CPU the light arm takes minutes and about 38 GB per page,
    and Apple's MPS is not a supported device, so neither is used automatically."""
    if os.environ.get(AUTO_ENV, "").strip().lower() in ("0", "off", "false", "no"):
        return None
    candidates = []
    heavy = ARMS[MODES["heavy"]]
    base = _cached_snapshot(heavy.base_model, heavy.base_revision)
    adapter = _cached_adapter(heavy)
    if base and adapter and importlib.util.find_spec("vllm") is not None:
        from heocr.ocr import vlm_vllm

        config = VlmConfig(base, adapter, mode="heavy", merged_dir=merged_dir, tables_only=True)
        if vlm_vllm._cached(vlm_vllm.merged_root(config) / vlm_vllm.merged_key(config), config):
            candidates.append((vlm_vllm.MIN_GPU_GIB, config))
    light = ARMS[MODES["light"]]
    base = _cached_snapshot(light.base_model, light.base_revision)
    adapter = _cached_adapter(light, os.environ.get(LIGHT_ADAPTER_ENV, "").strip())
    if base and adapter and all(importlib.util.find_spec(name) is not None for name in ("transformers", "peft")):
        candidates.append((LIGHT_MIN_GPU_GIB, VlmConfig(base, adapter, mode="light", device="cuda", tables_only=True)))
    if not candidates or importlib.util.find_spec("torch") is None:
        return None
    import torch

    if not torch.cuda.is_available():
        return None
    gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    return next((config for need, config in candidates if gib >= need), None)


def _adapter_files(config):
    if hub := _HF.fullmatch(str(config.adapter)):
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import HfHubHTTPError

        repo, revision = hub.groups()
        try:
            files = [Path(hf_hub_download(repo, name, revision=revision, headers={"user-agent": "research-crawler/1.0"}))
                     for name in (_ADAPTER_CONFIG, _ADAPTER_WEIGHTS)]
        except HfHubHTTPError as exc:
            raise OSError("Hub adapter download failed") from exc
        if files[0].parent != files[1].parent:
            raise ValueError("VLM adapter files must belong to the same snapshot")
        return files[0], files[1]
    root = Path(config.adapter).expanduser()
    return root / _ADAPTER_CONFIG, root / _ADAPTER_WEIGHTS


def _verified_adapter(config):
    arm = ARMS[config.arm]
    meta, weights = _adapter_files(config)
    if sha256_of(meta) != pin_sha256(arm.adapter_config_sha256) or sha256_of(weights) != pin_sha256(arm.adapter_sha256):
        raise ValueError(f"VLM adapter is not the pinned {arm.name}")
    return meta.parent


def _base_revision(base: Path) -> str | None:
    """The revision of a Hugging Face cache snapshot (``…/snapshots/<commit>``); None for any other directory."""
    return base.name if base.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", base.name) else None


def periodic_tail(tokens) -> int:
    """The period of a looping tail, or 0."""
    n = len(tokens)
    for period in range(1, MAX_PERIOD + 1):
        span = max(period * MIN_REPEATS, MIN_SPAN)
        if span > n:
            break
        tail = tokens[n - span:]
        if all(tail[i] == tail[i - period] for i in range(period, span)):
            return period
    return 0


def trim_loop(tokens):
    """Keep the reading up to and including one copy of the repeated block."""
    period = periodic_tail(tokens)
    if not period:
        return tokens
    start = len(tokens) - period
    while start - 1 >= 0 and tokens[start - 1] == tokens[start - 1 + period]:
        start -= 1
    return tokens[:start + period]


def repeated_rows(text: str) -> bool:
    rows = _ROW.findall(text[-20000:])
    if len(rows) < ROW_REPEATS:
        return False
    last = rows[-ROW_REPEATS:]
    return len(set(last)) == 1 and any(ch.isalnum() for ch in _TAG.sub("", last[0]))


def cut_rows(text: str) -> str:
    """Keep one copy of the repeated row and close the table."""
    rows = list(_ROW.finditer(text))
    keep = len(rows) - ROW_REPEATS + 1
    return text[:rows[keep - 1].end()] + "</table>"


def count_numbers(text: str) -> int:
    """Number-like tokens with at least two digits, tags and table pipes removed (any script's digits count)."""
    import unicodedata

    count = 0
    for token in re.sub(r"<[^>]+>|\|", " ", text).split():
        token = "".join(str(unicodedata.digit(ch)) if unicodedata.category(ch) == "Nd" else ch
                        for ch in unicodedata.normalize("NFKC", html.unescape(token)))
        if _NUMBER.fullmatch(token) and sum(ch.isdigit() for ch in token) >= 2:
            count += 1
    return count


def keeps_heocr(text: str, status: str, heocr_markdown: str, number_share: float | None = None) -> str | None:
    """The router: why heocr's page is kept (``no_table``, ``short`` or, with ``number_share`` (v03),
    ``fewer_numbers``), or None to keep the model's page."""
    if not _CELL.search(text):
        return "no_table"
    if status != "ok":
        words = len(_TAG.sub(" ", text).split())
        heocr_words = len(re.sub(r"<[^>]+>|\|", " ", heocr_markdown).split())
        if words < FALLBACK_SHARE * heocr_words:
            return "short"
    if number_share is not None:
        heocr_numbers = count_numbers(heocr_markdown)
        if heocr_numbers >= MIN_NUMBERS and count_numbers(text) < number_share * heocr_numbers:
            return "fewer_numbers"
    return None


class VlmReader:
    """Loads the base and the pinned adapter once, and reads page images."""

    def __init__(self, config: VlmConfig):
        self.config, self.arm = config, ARMS[config.arm]
        self.model = None

    def load(self, doc: Document) -> None:
        import peft
        import torch
        import transformers

        device = self.config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        base = Path(self.config.base).expanduser()
        options = json.loads((base / "config.json").read_text(encoding="utf-8"))
        if not isinstance(options, dict) or options.get("model_type") != "qwen3_vl":
            raise ValueError("VLM base must be " + BASE_MODEL)
        revision = _base_revision(base.resolve())
        if revision is not None and revision != BASE_REVISION:
            raise ValueError(f"VLM base must be {BASE_MODEL} at revision {BASE_REVISION}")
        adapter = _verified_adapter(self.config)
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        processor = transformers.AutoProcessor.from_pretrained(base, local_files_only=True, trust_remote_code=False)
        model = transformers.Qwen3VLForConditionalGeneration.from_pretrained(
            base, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=dtype,
            attn_implementation="sdpa").to(device)
        self.model = peft.PeftModel.from_pretrained(model, adapter, local_files_only=True).eval()
        self.torch, self.processor = torch, processor
        doc.options["vlm"].update(device=device, base_revision_checked=revision is not None)
        doc.components.update(torch=str(torch.__version__), transformers=transformers.__version__, peft=peft.__version__)

    def _stops(self, prefix, flag):
        from transformers import StoppingCriteria

        torch, tokenizer, arm = self.torch, self.processor.tokenizer, self.arm

        class LoopStop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                generated = input_ids[0, prefix:].tolist()
                hit = len(generated) % CHECK_EVERY == 0 and periodic_tail(generated) > 0
                flag["loop"] = flag["loop"] or hit
                return torch.tensor([hit], device=input_ids.device)

        class RowStop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                generated = input_ids[0, prefix:]
                hit = (generated.shape[0] % CHECK_EVERY == 0
                       and repeated_rows(tokenizer.decode(generated[-ROW_WINDOW:].tolist(), skip_special_tokens=False)))
                flag["row"] = flag["row"] or hit
                return torch.tensor([hit], device=input_ids.device)

        return [LoopStop(), RowStop()] if arm.row_stop or flag["second"] else [LoopStop()]

    def generate(self, image, *, second: bool, seconds: float | None) -> tuple[str, str]:
        """One greedy reading: (status, text). Status: ok, truncated, incomplete, loop_stopped or row_stopped."""
        from transformers import StoppingCriteriaList

        processor, tokenizer = self.processor, self.processor.tokenizer
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        features = processor(text=[prompt], images=[image], return_tensors="pt",
                             images_kwargs={"size": {"longest_edge": MAX_PIXELS, "shortest_edge": 56 * 56}})
        features = features.to(self.model.device)
        prefix = features["input_ids"].shape[1]
        flag = {"loop": False, "row": False, "second": second}
        penalty = self.arm.decode_a_repetition_penalty if second else self.arm.repetition_penalty
        eos = tokenizer.convert_tokens_to_ids(EOS)
        limits = {"max_time": seconds} if seconds is not None else {}
        with self.torch.inference_mode():
            output = self.model.generate(**features, do_sample=False, max_new_tokens=self.config.max_new_tokens,
                                         eos_token_id=eos, repetition_penalty=penalty,
                                         stopping_criteria=StoppingCriteriaList(self._stops(prefix, flag)), **limits)
        tokens = output[0, prefix:].tolist()
        complete = bool(tokens) and tokens[-1] == eos and len(tokens) < self.config.max_new_tokens
        if flag["loop"]:
            tokens = trim_loop(tokens)
        if complete:
            tokens = tokens[:-1]
        text = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if flag["row"] and not flag["loop"]:
            return "row_stopped", cut_rows(text)
        if flag["loop"]:
            return "loop_stopped", text
        if not complete:
            return "truncated", text
        if not text.strip() or "<incomplete/>" in text:
            return "incomplete", text
        return "ok", text


def _page_images(body: bytes, fmt: str, indexes):
    """The page images the model reads: image frames as stored, PDF pages rendered at RENDER_DPI."""
    if fmt == "pdf":
        import pypdfium2

        from heocr.pdf.pdfium_lock import PDFIUM

        with PDFIUM:
            pdf = pypdfium2.PdfDocument(body)
        try:
            for index in indexes:
                with PDFIUM:
                    page = pdf[index]
                    try:
                        image = page.render(scale=RENDER_DPI / 72).to_pil().convert("RGB")
                    finally:
                        page.close()
                yield index, image  # the model reads it without the lock
        finally:
            with PDFIUM:
                pdf.close()
        return
    from io import BytesIO

    from PIL import Image, ImageOps

    with Image.open(BytesIO(body)) as image:
        for index in indexes:
            image.seek(index)
            frame = ImageOps.exif_transpose(image) if index == 0 else image
            yield index, frame.convert("RGB")


def _page_markdown(doc: Document, index: int) -> str:
    from heocr.render import _md_block

    return "\n\n".join(md for block in doc.blocks if block.page == index and (md := _md_block(block)))


def _replace_page(doc: Document, page, text: str, status: str) -> None:
    from heocr.ocr.vlm_tables import transcription  # defusedxml: only when a page is replaced, so ``import heocr`` stays light

    blocks, invalid = transcription(text.replace("<incomplete/>", ""))
    for block in blocks:
        block.page, block.source, block.tool = page.index, "ocr", "heocr.ocr.vlm"
        block.ocr = {"engine": "vlm", "model": doc.options["vlm"]["model"], "status": "unverified"}
    places = [i for i, block in enumerate(doc.blocks) if block.page == page.index]
    at = places[0] if places else next((i for i, block in enumerate(doc.blocks)
                                        if block.page is not None and block.page > page.index), len(doc.blocks))
    doc.blocks[:] = [block for block in doc.blocks if block.page != page.index]
    doc.blocks[at:at] = blocks
    doc.unread[:] = [item for item in doc.unread if item.page != page.index]
    page.route = "vlm"
    page.flags.append("vlm_unverified")
    reasons = {"truncated": "vlm_truncated", "incomplete": "vlm_incomplete", "loop_stopped": "vlm_loop_stopped",
               "row_stopped": "vlm_row_stopped"}
    for reason in ([reasons[status]] if status in reasons else []) + (["vlm_invalid_markup"] if invalid else []):
        page.flags.append(reason)
        doc.unread.append(Unread(scope="page", reason=reason, page=page.index))
    chars = sum(len(block.text or "") + sum(len(cell.text) for row in block.cells or () for cell in row)
                for block in blocks)
    page.coverage = {**page.coverage, "chars_ocr": chars,
                     "status": "ocr" if status == "ok" and not invalid else "partial"}


def _keep(doc: Document, page, index: int, status: str, text: str, seconds: float, record: dict,
          arm: Arm | None = None) -> None:
    """Route one page's reading by the arm's router (v02, or v03 for the light arm) and record it in ``signals.vlm``."""
    record.update(status=status, seconds=seconds, text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())
    if status.startswith("error:"):
        record["kept"] = "heocr"
        page.flags.append("vlm_inference_failed")
    elif reason := keeps_heocr(text, status, _page_markdown(doc, index), arm.number_share if arm else None):
        record.update(kept="heocr", reason=reason)
        page.flags.append("vlm_kept_heocr")
    else:
        record["kept"] = "vlm"
        _replace_page(doc, page, text, status)
    page.signals["vlm"] = record


def read_pages(doc: Document, body: bytes, config: VlmConfig) -> None:
    """Read heocr's OCR pages with the arm's model and keep, per page, the reading the arm's router chooses."""
    arm = ARMS[config.arm]
    heavy = arm.engine == "vllm"
    indexes = [page.index for page in doc.pages if page.route not in _SKIPPED_ROUTES]
    if config.tables_only:  # the automatic pass leaves no trace on a document without a table
        tabled = {block.page for block in doc.blocks if block.kind == "table"}
        indexes = [index for index in indexes if index in tabled]
        if not indexes:
            return
    doc.options["vlm"] = {"model": arm.name, "arm": config.arm, "base": arm.base_model, "base_revision": arm.base_revision,
                          "adapter_sha256": arm.adapter_sha256, "prompt_sha256": PROMPT_SHA256,
                          "router": arm.router, "max_new_tokens": config.max_new_tokens}
    if config.tables_only:
        doc.options["vlm"]["pages"] = "tables"
    if heavy:
        doc.options["vlm"].update(mode="heavy", engine="vllm", weights="merged-bf16", batch=config.batch)
    if not indexes:
        return
    if heavy:
        from heocr.ocr.vlm_vllm import VllmReader

        reader = VllmReader(config)
    else:
        reader = VlmReader(config)
    try:
        reader.load(doc)
    except ImportError:
        doc.unread.append(Unread(scope="document", reason="vlm_unavailable",
                                 detail=f"VLM runtime unavailable. Install heocr[{'heavy' if heavy else 'vlm'}]."))
        return
    except (OSError, RuntimeError, ValueError) as exc:
        doc.unread.append(Unread(scope="document", reason="vlm_unavailable",
                                 detail=f"VLM model setup failed ({type(exc).__name__}). Check the model files and device."))
        return
    pages = {page.index: page for page in doc.pages}
    if heavy:
        _read_batches(doc, body, config, reader, indexes, pages)
        return
    for index, image in _page_images(body, doc.format, indexes):
        page = pages[index]
        if time_up(doc):
            page.flags.append("time_limit_reached")
            time_limit_reached(doc, "VLM reading was not started", scope="page", page=index)
            continue
        started = time.monotonic()
        record = {"decode": "first"}
        try:
            status, text = reader.generate(image, second=False, seconds=time_left(doc))
            if status != "ok" and arm.decode_a and not time_up(doc):
                status, text = reader.generate(image, second=True, seconds=time_left(doc))
                record["decode"] = "A"
        except (OSError, RuntimeError, ValueError) as exc:
            status, text = f"error:{type(exc).__name__}", ""
        _keep(doc, page, index, status, text, round(time.monotonic() - started, 2), record, arm)


def _read_batches(doc: Document, body: bytes, config: VlmConfig, reader, indexes, pages) -> None:
    """The heavy mode: pages go to the engine ``config.batch`` at a time. A batch that has started runs to its end;
    batches not started when the time limit is reached are left to heocr's reading. ``seconds`` is the batch's wall
    time over its pages (a page's own time is not defined in a batch)."""
    for at in range(0, len(indexes), config.batch):
        chunk = indexes[at:at + config.batch]
        if time_up(doc):
            for index in chunk:
                pages[index].flags.append("time_limit_reached")
                time_limit_reached(doc, "VLM reading was not started", scope="page", page=index)
            continue
        started = time.monotonic()
        images = list(_page_images(body, doc.format, chunk))
        try:
            results = reader.read([image for _, image in images])
        except (OSError, RuntimeError, ValueError) as exc:
            results = [(f"error:{type(exc).__name__}", "")] * len(images)
        seconds = round((time.monotonic() - started) / len(images), 2)
        for (index, _), (status, text) in zip(images, results):
            _keep(doc, pages[index], index, status, text, seconds, {"decode": "first", "batch": len(images)},
                  ARMS[config.arm])
