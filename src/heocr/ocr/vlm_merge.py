"""Merge a heavy-mode LoRA adapter into a bf16 copy of its base, for vLLM (run by ``heocr.ocr.vlm_vllm``).

It runs in its own process so that the GPU memory of the merge is free again before vLLM starts. The base loads as
the light mode loads its base (``Qwen3VLForConditionalGeneration``, bf16, local files only), then
``PeftModel.merge_and_unload()`` adds each LoRA product to its weight in bf16, and the merged weights are saved.
Processor and tokenizer files are copied byte for byte from the base, except ``preprocessor_config.json``, whose
``size`` is set to the reader's image size ({"longest_edge": max_pixels, "shortest_edge": 3136}), so that vLLM's
processor resizes pages as the light mode does. It prints only counts, seconds and the SHA-256 of small files.

Usage: python -m heocr.ocr.vlm_merge BASE ADAPTER OUT [--max-pixels N]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

from heocr.models import sha256_of

COPIED = ("chat_template.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json",
          "video_preprocessor_config.json")


def merge(base: Path, adapter: Path, out: Path, max_pixels: int) -> dict:
    import peft
    import torch
    import transformers

    started = time.monotonic()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = transformers.Qwen3VLForConditionalGeneration.from_pretrained(
        base, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.bfloat16,
        attn_implementation="sdpa").to(device)
    model = peft.PeftModel.from_pretrained(model, adapter, local_files_only=True)
    lora = sum(1 for name, _ in model.named_modules() if name.endswith(".lora_A"))
    merged = model.merge_and_unload()
    if any("lora_" in name for name, _ in merged.named_parameters()):
        raise RuntimeError("LoRA weights left after the merge")
    out.mkdir(parents=True, exist_ok=False)
    merged.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
    for name in COPIED:
        shutil.copyfile(base / name, out / name)
    options = json.loads((base / "preprocessor_config.json").read_text(encoding="utf-8"))
    options["size"] = {"longest_edge": max_pixels, "shortest_edge": 56 * 56}
    (out / "preprocessor_config.json").write_text(json.dumps(options, indent=2) + "\n", encoding="utf-8")
    return {"lora_modules_merged": lora, "seconds": round(time.monotonic() - started, 1),
            "dtype": str(next(merged.parameters()).dtype),
            "files": {p.name: sha256_of(p) for p in sorted(out.iterdir()) if not p.name.endswith(".safetensors")}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m heocr.ocr.vlm_merge", description=__doc__.splitlines()[0])
    parser.add_argument("base", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--max-pixels", type=int, required=True)
    args = parser.parse_args(argv)
    report = merge(args.base, args.adapter, args.out, args.max_pixels)
    print(json.dumps(report, indent=1), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
