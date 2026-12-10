"""Opt-in heavy mode: a whole-page vision reader (Qwen3-VL-8B with a HeOCR LoRA adapter) behind heocr's own reading.

heocr reads the document first, as it always does. Then every page that heocr read by OCR is read again by the 8B
model, and the v02 router keeps one of the two readings per page (no mixing of values):

- heocr's page is kept when the 8B reading has no table cell at all, or when the 8B reading did not end cleanly
  (status other than ``ok``) and has fewer than half as many words as heocr's page;
- otherwise the 8B page replaces heocr's.

Pages with a text layer keep heocr's reading. Decoding is greedy, with a light repetition penalty and a stop on a
looping tail; an arm may also stop on repeated table rows and read a page that did not end cleanly a second time
with a stronger penalty ("decode A"). Which adapter is used, and how it decodes, is one pinned arm in ``ARMS``.
It needs a GPU in practice (bf16, about 20 GB) and the ``heocr[vlm]`` extra; it is never on by default.
"""

from dataclasses import dataclass
import hashlib
import json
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
BASE_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
BASE_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
EOS = "<|im_end|>"
MAX_PIXELS = 2_352_000
MAX_NEW_TOKENS = 8192
RENDER_DPI = 200
# Loop stop: every CHECK_EVERY tokens, a tail that repeats a period of at most MAX_PERIOD tokens MIN_REPEATS times
# over at least MIN_SPAN tokens ends the reading. Row stop: the last ROW_REPEATS complete rows are the same row.
MIN_REPEATS, MAX_PERIOD, CHECK_EVERY, MIN_SPAN = 4, 256, 16, 256
ROW_REPEATS, ROW_WINDOW = 3, 4096
FALLBACK_SHARE = 0.5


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


ARMS = {
    # vlm-dev-v2 arms (restricted-eval #3223 and #3224). Both are LoRA adapters (r 16, q/v projections) on the base above.
    "v4": Arm("heocr-vlm-documents v4", "8e3c3370874b27cd53c2234fbaa018a0d129df12640db29ea2b9aad3bf727f1a",
              "48f3d213845a47caa94951780461c7b7841be83b8786c406da30cb508f1964e2"),
    "v5": Arm("heocr-vlm-documents v5", "c96d134af6328c540f4ccd3e72c0f0ee9c2857794b24e85c5458f490f67d71cf",
              "ea14896a9ba2154177e23e95038c9b036a32a431a7f127bd75474524914b440e", row_stop=True, decode_a=True),
}
DEFAULT_ARM = "v4"  # the standing arm until eval's v4-vs-v5 decision; a new arm is a new entry here

_HF = re.compile(r"hf://([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)@([0-9a-f]{40})\Z")
_ADAPTER_CONFIG = "adapter_config.json"
_ADAPTER_WEIGHTS = "adapter_model.safetensors"
_CELL = re.compile(r"<t[dh]\b[^>]*>.*?</t[dh]>", re.S)
_ROW = re.compile(r"<tr>.*?</tr>", re.S)
_TAG = re.compile(r"<[^>]+>")
_SKIPPED_ROUTES = ("text_layer", "none")


@dataclass(frozen=True)
class VlmConfig:
    """Where the base model and the adapter are. Their identities are the pinned arm's, checked on load."""

    base: str | Path
    adapter: str | Path
    arm: str = DEFAULT_ARM
    device: str = "auto"
    max_new_tokens: int = MAX_NEW_TOKENS

    def __post_init__(self):
        if not isinstance(self.base, (str, Path)) or not str(self.base) or "://" in str(self.base):
            raise ValueError("VLM base must be a local snapshot directory of " + BASE_MODEL)
        if not isinstance(self.adapter, (str, Path)) or not str(self.adapter):
            raise ValueError("VLM adapter needs a local directory or a pinned hf://OWNER/REPO@COMMIT")
        if "://" in str(self.adapter) and not _HF.fullmatch(str(self.adapter)):
            raise ValueError("VLM Hub adapter needs hf://OWNER/REPO@COMMIT")
        if self.arm not in ARMS:
            raise ValueError(f"VLM arm must be one of {', '.join(sorted(ARMS))}")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("VLM device must be 'auto', 'cpu' or 'cuda'")
        if type(self.max_new_tokens) is not int or not 1 <= self.max_new_tokens <= MAX_NEW_TOKENS:
            raise ValueError(f"VLM max_new_tokens must be between 1 and {MAX_NEW_TOKENS}")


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


def keeps_heocr(text: str, status: str, heocr_markdown: str) -> str | None:
    """The v02 router: why heocr's page is kept (``no_table`` or ``short``), or None to keep the 8B page."""
    if not _CELL.search(text):
        return "no_table"
    if status != "ok":
        words = len(_TAG.sub(" ", text).split())
        heocr_words = len(re.sub(r"<[^>]+>|\|", " ", heocr_markdown).split())
        if words < FALLBACK_SHARE * heocr_words:
            return "short"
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
    """The page images the 8B reads: image frames as stored, PDF pages rendered at RENDER_DPI."""
    if fmt == "pdf":
        import pypdfium2

        pdf = pypdfium2.PdfDocument(body)
        try:
            for index in indexes:
                page = pdf[index]
                try:
                    yield index, page.render(scale=RENDER_DPI / 72).to_pil().convert("RGB")
                finally:
                    page.close()
        finally:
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


def read_pages(doc: Document, body: bytes, config: VlmConfig) -> None:
    """Read heocr's OCR pages with the 8B and keep, per page, the reading the v02 router chooses."""
    arm = ARMS[config.arm]
    doc.options["vlm"] = {"model": arm.name, "arm": config.arm, "base": BASE_MODEL, "base_revision": BASE_REVISION,
                          "adapter_sha256": arm.adapter_sha256, "prompt_sha256": PROMPT_SHA256,
                          "router": "v02", "max_new_tokens": config.max_new_tokens}
    indexes = [page.index for page in doc.pages if page.route not in _SKIPPED_ROUTES]
    if not indexes:
        return
    reader = VlmReader(config)
    try:
        reader.load(doc)
    except ImportError:
        doc.unread.append(Unread(scope="document", reason="vlm_unavailable",
                                 detail="VLM runtime unavailable. Install heocr[vlm]."))
        return
    except (OSError, RuntimeError, ValueError) as exc:
        doc.unread.append(Unread(scope="document", reason="vlm_unavailable",
                                 detail=f"VLM model setup failed ({type(exc).__name__}). Check the model files and device."))
        return
    pages = {page.index: page for page in doc.pages}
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
        record.update(status=status, seconds=round(time.monotonic() - started, 2),
                      text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())
        if status.startswith("error:"):
            record["kept"] = "heocr"
            page.flags.append("vlm_inference_failed")
        elif reason := keeps_heocr(text, status, _page_markdown(doc, index)):
            record.update(kept="heocr", reason=reason)
            page.flags.append("vlm_kept_heocr")
        else:
            record["kept"] = "vlm"
            _replace_page(doc, page, text, status)
        page.signals["vlm"] = record
