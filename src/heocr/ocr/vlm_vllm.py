"""The heavy mode's engine: the 32B base with the arm's LoRA adapter merged into a bf16 copy, served with vLLM.

What it does, in order (``VllmReader.load``):

1. Checks the runtime: vLLM installed (``heocr[heavy]``) and one CUDA GPU with at least ``MIN_GPU_GIB`` of memory.
2. Checks the adapter's two files against the arm's SHA-256 pins, and the base: a local directory, or the pinned
   revision downloaded from Hugging Face. Its ``config.json`` and weight index are checked against their pins
   every time, and every weight shard's SHA-256 before a merge.
3. Merges the adapter into the base (``PeftModel.merge_and_unload``, in bf16) in a child process, once: the merged
   copy is kept on disk under a key made of the base revision and the adapter's SHA-256, and reused after that.
   Processor and tokenizer files are copied byte for byte, except the image size, which is set to the reader's.
4. Starts vLLM on the merged copy (greedy, repetition penalty 1.05, at most 8,192 new tokens, stop only at
   ``<|im_end|>``); a failed start is tried once more without CUDA graphs and with a little more memory.

Pages are read in batches. The loop stop is a post-check on each reading's token ids, equal to the light mode's
stopping criterion because greedy decoding is causal: the tokens before the point where the light mode would stop
do not depend on what follows. The first length divisible by ``CHECK_EVERY`` at which ``periodic_tail`` fires
cuts the reading there; then the light mode's own steps follow (``trim_loop``, the end token, decoding, status).
A reading may differ slightly with the make-up of its batch (vLLM's batched kernels), not with the order of pages.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from heocr.models import cache_dir, sha256_of
from heocr.ocr.vlm import (ARMS, CHECK_EVERY, EOS, HEAVY_BASE_MODEL, HEAVY_BASE_REVISION, MAX_PIXELS, PROMPT, VlmConfig,
                           _base_revision, _verified_adapter, periodic_tail, trim_loop)

MIN_GPU_GIB = 78  # an 80 GB A100 or H100 reports 79-80 GiB; the merged 32B alone takes about 62 GiB
MAX_MODEL_LEN = 12288
GPU_MEMORY_UTILIZATION = 0.92
MERGE_FREE_BYTES = 70 * 10**9  # room for one merged bf16 copy (66.7 GB) and its partial files
MARKER = "heocr-merged.json"
# Files copied from the base into the merged copy byte for byte (preprocessor_config.json is rewritten, see merge).
COPIED = ("chat_template.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json",
          "video_preprocessor_config.json")
# Qwen/Qwen3-VL-32B-Instruct at HEAVY_BASE_REVISION: SHA-256 and size of the files the merge reads.
HEAVY_BASE_FILES = {
    "config.json": ("d2dd0c60d01b9e195d9447c52da61c7302d28828524914c044d9c6e1b81d0427", 1474),
    "model.safetensors.index.json": ("06c952c569285870b811989b794b9766493e280fb77fbcb957fc4e5fcf25403a", 97831),
    "preprocessor_config.json": ("27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516", 390),
    "chat_template.json": ("5c72a170d2a4a1a3bc5adad2e689ae28138a9700e5b8c96c0266331e86c0acce", 5499),
    "merges.txt": ("599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3", 1671839),
    "tokenizer.json": ("a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7", 7032403),
    "tokenizer_config.json": ("c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399", 10868),
    "video_preprocessor_config.json": ("7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13", 385),
    "vocab.json": ("ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910", 2776833),
    "model-00001-of-00014.safetensors": ("6b9dfbc930e505402ae9d7e5091a9d7d656cda5f34614f01cfe70bfb0cca27cb", 4932328944),
    "model-00002-of-00014.safetensors": ("d8bb44b4ff303fe76fe9e894022fb3dc71b15a2e716592790fe0e3c3e60478fa", 4875990528),
    "model-00003-of-00014.safetensors": ("54f22e8b3168f8dc962fac0d313607ebf52a12b433d4cf3098a0d82d9f042940", 4875990552),
    "model-00004-of-00014.safetensors": ("ad09c74d3c13ee29b5d0d84548fd8a3424a651564eaccd519946c296e59c557f", 4875990584),
    "model-00005-of-00014.safetensors": ("fc993c8a0e2a5b0570f383e1a95dc3a1281d1b224b6f3ee908f4827941e1dfc2", 4875990584),
    "model-00006-of-00014.safetensors": ("82f05620d1f718a90c362b221d6a184ff1a0f53301d706882d3df49695fa1974", 4875990584),
    "model-00007-of-00014.safetensors": ("fb91da8cb01ff4de3eef0eab1c3e769a734b3a1aafc61734068638a0d6c86934", 4875990584),
    "model-00008-of-00014.safetensors": ("431ca56535c8781944ce3801f5eb61c45531e853ecc5846d936ebaf4761b764f", 4875990584),
    "model-00009-of-00014.safetensors": ("3825e3f4302f4d2f7d76aa7430d2ce0864fde6b9e540a5806bf0d8e38e4d9f47", 4875990584),
    "model-00010-of-00014.safetensors": ("aded5a4d1d5e22dbd8b6f79266b6eb88c840411b09527c53917a1419ace22e2f", 4875990584),
    "model-00011-of-00014.safetensors": ("3820ffe8d8d6477f6fe8d614ef3c87abb264ee39accebf43a1507b970d80946f", 4875990584),
    "model-00012-of-00014.safetensors": ("05ad2d08ce71963121c9b03f1d9ec5d7641052f4b23c6c12b80d71065eb8e98e", 4875990584),
    "model-00013-of-00014.safetensors": ("b64f2289871261fdd1abbd3b78bcd66011b341de3dc8eeb2ed1a473ee7c8d95c", 4875990584),
    "model-00014-of-00014.safetensors": ("e45b6c9998c77ee5a6577f9f47bc76416c1d4d387169e50c4c9d3134ea51b13b", 3270697008),
}
BASE_FILES = {(HEAVY_BASE_MODEL, HEAVY_BASE_REVISION): HEAVY_BASE_FILES}  # per (base, revision) of a vLLM arm
_CHECKED_EVERY_TIME = ("config.json", "model.safetensors.index.json")


class VlmUnavailable(RuntimeError):
    """The heavy mode cannot run here: vLLM is not installed, or there is no suitable GPU."""


def _quiet_vllm() -> None:
    """vLLM sends usage statistics unless told not to; heocr makes no calls the user did not ask for."""
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")


def _gpu_memory() -> tuple[str, int] | None:
    """The first visible GPU's name and memory in bytes, from ``nvidia-smi``; None when it cannot say.

    Asked outside this process so that CUDA is not started here: vLLM then starts its engine process by forking, and a
    caller's script is not run a second time in that process (with CUDA started, vLLM switches to spawning it)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    command = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
    if visible:
        command[1:1] = ["-i", visible]
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=60, check=True).stdout
        name, mib = out.strip().splitlines()[0].rsplit(",", 1)
        return name.strip(), int(mib.strip()) * 2**20
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def check_runtime() -> None:
    """Refuse, with a message saying what is missing, when vLLM or a suitable GPU is not here.

    It does not start CUDA in this process (``torch.cuda.is_available`` and ``device_count`` do not), unless
    ``nvidia-smi`` cannot be run; then the GPU's memory is read through torch."""
    if importlib.util.find_spec("vllm") is None or importlib.util.find_spec("torch") is None:
        raise VlmUnavailable("the heavy VLM mode needs vLLM: install heocr[heavy] on a machine with an 80 GB CUDA GPU "
                             "(or use the light mode, --vlm-mode light)")
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise VlmUnavailable(f"the heavy VLM mode needs a CUDA GPU with at least {MIN_GPU_GIB} GiB of memory "
                             "(an 80 GB A100 or H100); no CUDA GPU was found")
    gpu = _gpu_memory()
    if gpu is None:
        props = torch.cuda.get_device_properties(0)
        gpu = props.name, props.total_memory
    name, memory = gpu
    if memory < MIN_GPU_GIB * 2**30:
        raise VlmUnavailable(f"the heavy VLM mode needs a CUDA GPU with at least {MIN_GPU_GIB} GiB of memory "
                             f"(an 80 GB A100 or H100); {name} has {memory / 2**30:.0f} GiB")


def loop_cut(tokens, eos: int, finish_reason: str | None) -> tuple[list[int], bool]:
    """The light mode's loop stop, applied after the fact: the tokens it would have produced, and whether it stopped.

    vLLM may leave out the end token it stopped on; it is put back, as the light mode keeps it."""
    tokens = list(tokens)
    if finish_reason == "stop" and (not tokens or tokens[-1] != eos):
        tokens.append(eos)
    for k in range(CHECK_EVERY, len(tokens) + 1, CHECK_EVERY):
        if periodic_tail(tokens[:k]) > 0:
            return tokens[:k], True
    return tokens, False


def finish(tokens, stopped: bool, eos: int, max_new_tokens: int, decode) -> tuple[str, str]:
    """(status, text) from a reading's tokens, by the light mode's rules (``VlmReader.generate``)."""
    complete = bool(tokens) and tokens[-1] == eos and len(tokens) < max_new_tokens
    if stopped:
        tokens = trim_loop(tokens)
    if complete:
        tokens = tokens[:-1]
    text = decode(tokens)
    if stopped:
        return "loop_stopped", text
    if not complete:
        return "truncated", text
    if not text.strip() or "<incomplete/>" in text:
        return "incomplete", text
    return "ok", text


def _base_files(arm) -> dict:
    return BASE_FILES[(arm.base_model, arm.base_revision)]


def _hf_base(arm) -> Path:
    """The pinned base revision from Hugging Face (into its cache), only when the caller gave its hf:// reference."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import HfHubHTTPError

    try:
        return Path(snapshot_download(arm.base_model, revision=arm.base_revision, allow_patterns=sorted(_base_files(arm)),
                                      headers={"user-agent": "research-crawler/1.0"}))
    except HfHubHTTPError as exc:
        raise OSError("Hub base download failed") from exc


def _check_files(base: Path, arm, *, full: bool) -> None:
    """Every pinned base file by size; by SHA-256 the config and weight index, or all files when ``full``."""
    for name, (sha, size) in _base_files(arm).items():
        path = base / name
        if (not path.is_file() or path.stat().st_size != size
                or ((full or name in _CHECKED_EVERY_TIME) and sha256_of(path) != sha)):
            raise ValueError(f"VLM base is not {arm.base_model} at revision {arm.base_revision} ({name})")


def resolve_base(config: VlmConfig) -> Path:
    """The base directory, checked: its config and weight index by SHA-256, and its other files by size."""
    arm = ARMS[config.arm]
    base = _hf_base(arm) if str(config.base).startswith("hf://") else Path(config.base).expanduser()
    revision = _base_revision(base.resolve())
    if revision is not None and revision != arm.base_revision:
        raise ValueError(f"VLM base must be {arm.base_model} at revision {arm.base_revision}")
    _check_files(base, arm, full=False)
    return base


def merged_key(config: VlmConfig) -> str:
    arm = ARMS[config.arm]
    return f"{config.arm}-{arm.base_revision}-{arm.adapter_sha256}-px{MAX_PIXELS}"


def merged_root(config: VlmConfig) -> Path:
    return Path(config.merged_dir).expanduser() if config.merged_dir is not None else cache_dir() / "vlm-merged"


def _marker(config: VlmConfig) -> dict:
    arm = ARMS[config.arm]
    return {"arm": config.arm, "base_model": arm.base_model, "base_revision": arm.base_revision,
            "adapter_sha256": arm.adapter_sha256, "adapter_config_sha256": arm.adapter_config_sha256,
            "max_pixels": MAX_PIXELS, "dtype": "bfloat16"}


def _cached(path: Path, config: VlmConfig) -> bool:
    try:
        marker = json.loads((path / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(marker, dict) or {k: marker.get(k) for k in _marker(config)} != _marker(config):
        return False
    sizes = marker.get("weights")
    return isinstance(sizes, dict) and bool(sizes) and all(
        (path / name).is_file() and (path / name).stat().st_size == size for name, size in sizes.items())


def merged_model(base: Path, adapter: Path, config: VlmConfig) -> Path:
    """The merged bf16 copy for this base revision and adapter: reused when it is on disk, otherwise made once."""
    root = merged_root(config)
    target = root / merged_key(config)
    if _cached(target, config):
        return target
    _check_files(base, ARMS[config.arm], full=True)  # every weight shard, once per merge
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < MERGE_FREE_BYTES:
        raise OSError(f"merging the heavy VLM model needs about {MERGE_FREE_BYTES // 10**9} GB free where merged models "
                      "are kept (merged_dir, --vlm-merged-dir)")
    partial = root / f"{target.name}.partial-{os.getpid()}"
    shutil.rmtree(partial, ignore_errors=True)
    try:
        subprocess.run([sys.executable, "-m", "heocr.ocr.vlm_merge", str(base), str(adapter), str(partial),
                        "--max-pixels", str(MAX_PIXELS)], check=True, stdout=subprocess.DEVNULL)
        weights = {p.name: p.stat().st_size for p in sorted(partial.glob("*.safetensors"))}
        if not weights:
            raise OSError("the VLM merge wrote no weights")
        (partial / MARKER).write_text(json.dumps({**_marker(config), "weights": weights}, indent=1) + "\n",
                                      encoding="utf-8")
        shutil.rmtree(target, ignore_errors=True)
        os.replace(partial, target)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"the VLM merge failed (exit {exc.returncode})") from exc
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    return target


class VllmReader:
    """Checks, merges once and starts vLLM, then reads page images in batches."""

    def __init__(self, config: VlmConfig):
        self.config, self.arm = config, ARMS[config.arm]
        self.llm = None

    def load(self, doc) -> None:
        check_runtime()
        adapter = _verified_adapter(self.config)
        base = resolve_base(self.config)
        merged = merged_model(base, adapter, self.config)
        _quiet_vllm()
        import torch
        import transformers
        import vllm

        processor = transformers.AutoProcessor.from_pretrained(merged, local_files_only=True, trust_remote_code=False)
        size = processor.image_processor.size
        if (size.get("longest_edge"), size.get("shortest_edge")) != (MAX_PIXELS, 56 * 56):
            raise ValueError("the merged VLM model's image size is not the reader's")
        self.tokenizer = processor.tokenizer
        self.eos = self.tokenizer.convert_tokens_to_ids(EOS)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        self.prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        self.llm = self._engine(vllm, merged)
        self.params = vllm.SamplingParams(temperature=0.0, max_tokens=self.config.max_new_tokens,
                                          repetition_penalty=self.arm.repetition_penalty, stop_token_ids=[self.eos],
                                          skip_special_tokens=True, detokenize=False)
        doc.options["vlm"].update(device="cuda", base_revision_checked=True)
        doc.components.update(vllm=vllm.__version__, torch=str(torch.__version__), transformers=transformers.__version__)

    def _engine(self, vllm, merged: Path):
        options = dict(model=str(merged), dtype="bfloat16", max_model_len=MAX_MODEL_LEN, max_num_seqs=self.config.batch,
                       limit_mm_per_prompt={"image": 1, "video": 0}, seed=0, generation_config="vllm",
                       trust_remote_code=False, tensor_parallel_size=1)
        try:
            return vllm.LLM(**options, gpu_memory_utilization=GPU_MEMORY_UTILIZATION, enforce_eager=False)
        except (RuntimeError, ValueError):  # once more without CUDA graphs, as the DEV runs allowed
            return vllm.LLM(**options, gpu_memory_utilization=0.95, enforce_eager=True)

    def read(self, images) -> list[tuple[str, str]]:
        """One greedy reading per image, in order: (status, text), with the statuses of the light mode."""
        requests = [{"prompt": self.prompt, "multi_modal_data": {"image": image}} for image in images]
        outputs = self.llm.generate(requests, self.params, use_tqdm=False)
        results = []
        for output in outputs:
            completion = output.outputs[0]
            tokens, stopped = loop_cut(completion.token_ids, self.eos, completion.finish_reason)
            results.append(finish(tokens, stopped, self.eos, self.config.max_new_tokens, self._decode))
        return results

    def _decode(self, tokens) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
