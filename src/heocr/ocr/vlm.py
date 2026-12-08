"""Opt-in whole-page vision OCR with a user-supplied, pinned LoRA adapter."""

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re

from heocr.contract import Document, Page, Unread, time_left, time_limit_reached, time_up
from heocr.models import pin_sha256, sha256_of
from heocr.ocr.vlm_tables import transcription

HEAVY_MODEL = "heavy-documents"
MODEL_ID = "heocr-vlm-documents-v1.0"
MAX_PIXELS = 2_352_000
MAX_NEW_TOKENS = 4096
PROMPT = ("Transcribe every visible word in this Hebrew document page in logical reading order. "
          "Keep the original spelling, punctuation, numbers and script. Use paragraphs for text and HTML "
          "tables in their original position, with cells from the start of each row and row/column spans. "
          "Return only the transcription. If you cannot read the full page, return <incomplete/>.")
_HF = re.compile(r"hf://([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)@([0-9a-f]{40})\Z")
_ADAPTER_CONFIG = "adapter_config.json"
_ADAPTER_WEIGHTS = "adapter_model.safetensors"
_WORD = re.compile(r"[^\W_]+")
_EOS = {"qwen3_vl": "<|im_end|>", "granite_docling": "<|end_of_text|>"}


@dataclass(frozen=True)
class VlmConfig:
    """Local base snapshot and a local or explicitly requested Hugging Face adapter."""

    base: str | Path
    adapter: str | Path
    adapter_sha256: str
    adapter_config_sha256: str | None = None
    device: str = "auto"
    max_new_tokens: int = MAX_NEW_TOKENS

    def __post_init__(self):
        if not isinstance(self.base, (str, Path)) or not str(self.base) or "://" in str(self.base):
            raise ValueError("VLM base must be a local model snapshot directory")
        if not isinstance(self.adapter, (str, Path)) or not str(self.adapter):
            raise ValueError("VLM adapter needs a local directory or a pinned hf:// reference")
        if not pin_sha256(self.adapter_sha256):
            raise ValueError("VLM adapter needs its expected weights SHA-256")
        if self.adapter_config_sha256 is not None and not pin_sha256(self.adapter_config_sha256):
            raise ValueError("VLM adapter config SHA-256 must contain 64 hex digits")
        if "://" in str(self.adapter) and (not _HF.fullmatch(str(self.adapter)) or not self.adapter_config_sha256):
            raise ValueError("VLM Hub adapter needs hf://OWNER/REPO@COMMIT and its config SHA-256")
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
    meta, weights = _adapter_files(config)
    config_sha = sha256_of(meta)
    if (config.adapter_config_sha256 is not None and config_sha != pin_sha256(config.adapter_config_sha256)
            or sha256_of(weights) != pin_sha256(config.adapter_sha256)):
        raise ValueError("VLM adapter SHA-256 verification failed")
    values = json.loads(meta.read_text(encoding="utf-8"))
    if not isinstance(values, dict) or values.get("peft_type") != "LORA" or values.get("task_type") != "CAUSAL_LM":
        raise ValueError("VLM adapter must be a causal-language-model LoRA")
    return meta.parent, config_sha


def _text(blocks):
    for block in blocks:
        if block.kind == "table":
            yield from (cell.text for row in block.cells for cell in row)
        else:
            yield block.text


class VlmReader:
    """Load once per document and transcribe pages without using the default OCR engines."""

    def __init__(self, config: VlmConfig):
        self.config = config
        self.model = None
        self.load_error = None

    def _load(self, doc):
        import peft
        import torch
        import transformers

        device = self.config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        base = Path(self.config.base).expanduser()
        base_options = json.loads((base / "config.json").read_text(encoding="utf-8"))
        backend = base_options.get("model_type") if isinstance(base_options, dict) else None
        if backend not in _EOS:
            raise ValueError("VLM base must be Qwen3-VL or Granite Docling V2")
        adapter, adapter_config_sha = _verified_adapter(self.config)
        if device == "cpu":
            dtype = torch.float32
        else:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        processor = transformers.AutoProcessor.from_pretrained(base, local_files_only=True, trust_remote_code=False)
        model = transformers.AutoModelForImageTextToText.from_pretrained(
            base, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=dtype,
            attn_implementation="sdpa",
        ).to(device)
        self.model = peft.PeftModel.from_pretrained(
            model, adapter, local_files_only=True, strict_adapter_check="error",
        ).eval()
        self.torch, self.processor, self.backend = torch, processor, backend
        doc.options["ocr"].update(device=device, backend=backend, adapter_config_sha256=adapter_config_sha)
        doc.components.update(torch=str(torch.__version__), transformers=transformers.__version__, peft=peft.__version__)

    def _generate(self, image, seconds):
        processor = self.processor
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if self.backend == "granite_docling":
            tile = processor.image_processor.size
            total_tiles = MAX_PIXELS // (tile["height"] * tile["width"])
            # A multi-tile page also carries a full-page thumbnail.
            image_options = {"max_patches": max(1, total_tiles - 1), "dense_max_patches": 0}
        else:
            image_options = {"size": {"longest_edge": MAX_PIXELS, "shortest_edge": 56 * 56}}
        features = processor(text=[prompt], images=[image], return_tensors="pt", images_kwargs=image_options)
        features = features.to(self.model.device)
        eos = processor.tokenizer.convert_tokens_to_ids(_EOS[self.backend])
        limits = {"max_time": seconds} if seconds is not None else {}
        with self.torch.inference_mode():
            output = self.model.generate(**features, do_sample=False, max_new_tokens=self.config.max_new_tokens,
                                         eos_token_id=eos, **limits)
        tokens = output[0, features["input_ids"].shape[1]:].tolist()
        terminated = bool(tokens) and tokens[-1] == eos
        complete = terminated and len(tokens) < self.config.max_new_tokens
        if terminated:
            tokens = tokens[:-1]
        text = processor.tokenizer.decode(tokens, skip_special_tokens=self.backend == "qwen3_vl",
                                          clean_up_tokenization_spaces=False)
        return text, complete

    def read_page(self, doc: Document, page: Page, image, layer: str = "") -> None:
        doc.pages.append(page)
        page.route = "vlm"
        page.flags.append("vlm_unverified")
        first_unread = len(doc.unread)

        def unread(reason, detail=None):
            page.flags.append(reason)
            doc.unread.append(Unread(scope="page", reason=reason, page=page.index, detail=detail))

        if self.model is None and self.load_error is None:
            try:
                self._load(doc)
            except ImportError:
                self.load_error = "VLM runtime unavailable. Install heocr[vlm]."
            except (OSError, RuntimeError, ValueError) as exc:
                self.load_error = f"VLM model setup failed ({type(exc).__name__}). Check model files, pins and device."
        if self.load_error:
            unread("vlm_unavailable", self.load_error)
            return
        if time_up(doc):
            page.flags.append("time_limit_reached")
            time_limit_reached(doc, "VLM generation was not started", scope="page", page=page.index)
            return
        try:
            text, complete = self._generate(image, time_left(doc))
        except (OSError, RuntimeError, ValueError) as exc:
            unread("vlm_inference_failed", f"VLM generation failed ({type(exc).__name__}).")
            return
        if not complete:
            unread("vlm_truncated")
            if time_up(doc):
                page.flags.append("time_limit_reached")
                time_limit_reached(doc, "VLM generation did not finish", scope="page", page=page.index)
        if "<incomplete/>" in text:
            unread("vlm_incomplete")
            text = text.replace("<incomplete/>", "")
        blocks, invalid = transcription(text)
        if invalid:
            unread("vlm_invalid_markup")
        rendered = "\n".join(_text(blocks))
        if not rendered.strip():
            unread("vlm_no_text")
        if witness := Counter(_WORD.findall(layer)):
            spoken = Counter(_WORD.findall(rendered))
            if witness != spoken:
                unread("vlm_text_layer_disagreement")
                page.signals["vlm_word_difference"] = {"missing": sum((witness - spoken).values()),
                                                        "extra": sum((spoken - witness).values())}
        for block in blocks:
            block.page, block.source, block.tool = page.index, "ocr", "heocr.ocr.vlm"
            block.ocr = {"engine": "vlm", "model": MODEL_ID, "status": "unverified"}
        doc.blocks.extend(blocks)
        if rendered.strip():
            status = "ocr" if len(doc.unread) == first_unread else "partial"
            page.coverage.update(status=status, chars_ocr=len(rendered.strip()))
