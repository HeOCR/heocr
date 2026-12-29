#!/usr/bin/env python3
"""Export the pinned Dicta inference checkpoint for HeOCR's local pointing prior."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

REVISION = "4dfc20b94565d7868e1c8c00bf039d38c071a062"
SOURCE = f"https://huggingface.co/dicta-il/dictabert-large-char-menaked/tree/{REVISION}"
DIGESTS = {
    "model.safetensors": "c2927643c61f408c7d5ff1652b605b322ed896fa07ded344bd508a02b76bf50e",
    "config.json": "296542de4279f3c252a9566bc78b5182162c5677bfdc26a50cfbb230c7d9f5f0",
    "tokenizer.json": "8e62e3b46c924e14fc32c749ef8944c311411ce9c4dc01c5b606953a169140ba",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def export(source, output, *, int8=False):
    import numpy as np
    import onnx
    from heocr._onnx import runtime

    ort = runtime()
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from safetensors.torch import load_file
    from transformers import BertConfig, BertModel

    for name, expected in DIGESTS.items():
        if digest(source / name) != expected:
            raise ValueError(f"Dicta SHA-256 mismatch for {name}")
    definition = json.loads((source / "config.json").read_text())
    config = BertConfig.from_dict(definition, attn_implementation="eager")

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bert = BertModel(config, add_pooling_layer=False)
            self.nikud = torch.nn.Linear(config.hidden_size, len(definition["nikud_classes"]))
            self.shin = torch.nn.Linear(config.hidden_size, len(definition["shin_classes"]))

        def forward(self, input_ids, attention_mask):
            hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            return self.nikud(hidden), self.shin(hidden)

    model = Encoder().eval()
    weights = load_file(str(source / "model.safetensors"), device="cpu")
    for head in ("nikud", "shin"):
        for name in ("weight", "bias"):
            weights[f"{head}.{name}"] = weights.pop(f"menaked.{head}_cls.{name}")
    model.load_state_dict(weights, strict=True)
    del weights
    torch.set_num_threads(4)
    names = ["input_ids", "attention_mask", "nikud", "shin"]
    dynamic_axes = {name: {0: "batch", 1: "characters"} for name in names}
    example_ids = torch.tensor([[1, 12, 25, 34, 42, 57, 2, 3]], dtype=torch.long)
    example_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.long)
    with TemporaryDirectory(prefix=".nakdan-export-", dir=output.parent) as directory:
        fp32 = Path(directory) / "fp32.onnx"
        quantized = Path(directory) / "int8.onnx"
        with torch.inference_mode():
            expected = [value.numpy() for value in model(example_ids, example_mask)]
            torch.onnx.export(model, (example_ids, example_mask),
                              fp32, input_names=names[:2], output_names=names[2:],
                              dynamo=False, opset_version=17, dynamic_axes=dynamic_axes)
        del model
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(fp32), sess_options=options, providers=["CPUExecutionProvider"])
        outputs = session.run(names[2:], {"input_ids": example_ids.numpy(), "attention_mask": example_mask.numpy()})
        for actual, target in zip(outputs, expected, strict=True):
            np.testing.assert_allclose(actual, target, rtol=1e-3, atol=1e-3)
        del session
        if int8:
            quantize_dynamic(fp32, quantized, op_types_to_quantize=["MatMul", "Gemm"],
                             per_channel=True, weight_type=QuantType.QInt8)
        graph = onnx.load(quantized if int8 else fp32)
        onnx.helper.set_model_props(graph, {
            "heocr.nakdan.schema": "heocr.nakdan.v1",
            "heocr.nakdan.source": SOURCE,
            "heocr.nakdan.attribution": "DICTA, The Israel Center for Text Analysis, DictaBERT-large-char-menaked",
            "heocr.nakdan.license": "https://creativecommons.org/licenses/by/4.0/",
            "heocr.nakdan.changes": ("Exported to ONNX and dynamically quantized to int8" if int8 else "Exported to ONNX"),
            "heocr.nakdan.tokenizer": (source / "tokenizer.json").read_text(),
            "heocr.nakdan.nikud": json.dumps(definition["nikud_classes"]),
            "heocr.nakdan.shin": json.dumps(definition["shin_classes"]),
        })
        onnx.checker.check_model(graph)
        final = Path(directory) / "pointing-prior.onnx"
        onnx.save(graph, final)
        os.link(final, output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="folder with the three pinned Dicta files")
    parser.add_argument("output", type=Path, nargs="?", help="new output .onnx file")
    parser.add_argument("--install", action="store_true", help="install the verified FP32 export for automatic pointed OCR")
    parser.add_argument("--int8", action="store_true", help="export experimental dynamic int8 weights")
    args = parser.parse_args()
    if args.install:
        if args.output is not None or args.int8:
            parser.error("--install requires the default FP32 export and no output path")
        from heocr.models import cache_dir
        from heocr.ocr.nakdan import EXPORT_NAME, EXPORT_SHA256

        cache = cache_dir()
        cache.mkdir(parents=True, exist_ok=True)
        target = cache / EXPORT_NAME
        if target.exists():
            parser.error("a pointing prior is already installed at this path")
        with TemporaryDirectory(dir=cache) as directory:
            staged = Path(directory) / EXPORT_NAME
            export(args.source, staged)
            if digest(staged) != EXPORT_SHA256:
                parser.error("export differs from the pinned build, check the export environment in the guide")
            os.link(staged, target)
        print(f"{EXPORT_SHA256}  {target.name}")
        return
    if args.output is None:
        parser.error("provide an output path or --install")
    if args.output.exists():
        parser.error("choose a new output path")
    export(args.source, args.output, int8=args.int8)
    print(f"{digest(args.output)}  {args.output.name}")


if __name__ == "__main__":
    main()
