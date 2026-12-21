# Third-party licences of the heocr installation

heocr is Apache-2.0. **Its wheel's Python code is pure Python and bundles no third-party code. It holds HeOCR's own small model (below) and, in the release wheel, two third-party-licensed model files, listed in "Model files inside the wheel".** It depends on six packages, which bring their own compiled libraries. Decision 0020 keeps the default install free of copyleft. This file records how that was checked, so the claim is checked rather than assumed.

- **Audited:** 2026-11-17, with heocr 0.0.1.
- **Versions:** the versions pip resolved then, Pillow 13.0.0 and pypdfium2 5.15.2. heocr accepts `Pillow>=10` and `pypdfium2>=5.14`.
- **Wheels inspected:** macOS arm64, manylinux x86_64 and Windows amd64.
- **Licence texts:** taken from each wheel's own licence files (`*.dist-info/licenses/`).
- **In CI:** `scripts/package_smoke.py` checks every runtime dependency's declared licence against an allow-list on every CI run.

## Runtime dependencies

| Package | Licence | What it bundles |
|---|---|---|
| **[ZXing-C++](https://github.com/zxing-cpp/zxing-cpp)** 2.3 | Apache-2.0 | Native barcode decoder for protecting coded pages |
| **defusedxml** 0.7.1 | PSF-2.0 | Nothing (pure Python) |
| **Pillow** 13.0.0 | MIT-CMU (HPND) | Image libraries, listed below. They are shared libraries on macOS and Linux, and linked into the extension module on Windows |
| **pypdfium2** 5.15.2 | Apache-2.0 or BSD-3-Clause; the binary under its dependencies' licences | **PDFium** (`libpdfium.dylib` / `.so` / `pdfium.dll`), with the libraries listed below built in |

Added for the photo reader, and audited on 2026-12-02 (numpy 2.5.5 and onnxruntime 1.32.0; manylinux x86_64 and Windows amd64 wheels, licence files inside them):

| Package | Licence | What it bundles |
|---|---|---|
| **numpy** | BSD-3-Clause (parts 0BSD, MIT, Zlib, CC0-1.0) | OpenBLAS (BSD-3-Clause) with LAPACK (BSD), and GCC runtime code under GPL-3.0 **with the GCC Runtime Library Exception**, which allows use in programs under any terms |
| **onnxruntime** | MIT | Libraries listed in its `ThirdPartyNotices.txt`: permissive ones, and Eigen, whose MPL-2.0 covers changes to Eigen's own files only. Its dependencies are flatbuffers (Apache-2.0), packaging (Apache-2.0 or BSD-2-Clause) and protobuf (BSD-3-Clause) |

## HeOCR's own model in the package

`orient-v1.onnx` (255 KB) tells whether a line of text stands or is upside down. HeOCR trained it from scratch; it is Apache-2.0 like heocr. Its training data, with their licences and credits, are named in `heocr/models_data/NOTICE.orient-v1`.

## Libraries inside pypdfium2's PDFium

These are from the wheel's `BUILD_LICENSES`.

| Library | Licence |
|---|---|
| PDFium | BSD-3-Clause |
| Abseil, Highway | Apache-2.0 |
| AGG 2.3 (anti-aliasing) | AGG licence (permissive, BSD-style) |
| Dragonbox | Apache-2.0 with LLVM exception, or Boost |
| fast_float | MIT, Apache-2.0 or Boost |
| FreeType | The FreeType Project License (FTL), chosen over its GPLv2 alternative; its acknowledgement is below |
| HarfBuzz | MIT ("Old MIT") |
| ICU | Unicode License v3 |
| Little CMS | MIT |
| libjpeg-turbo | IJG, BSD-3-Clause and zlib |
| OpenJPEG | BSD-2-Clause |
| libpng | PNG Reference Library License v2 |
| libtiff | libtiff licence (BSD-style) |
| simdutf | Apache-2.0 or MIT |
| zlib | zlib |
| Brotli | MIT |
| libyuv | BSD-3-Clause |
| LLVM libc pieces | Apache-2.0 with LLVM exception |

## Libraries inside Pillow

These are from the wheel's `LICENSE` and its bundled libraries.

| Library | Licence |
|---|---|
| libjpeg-turbo | IJG, BSD-3-Clause and zlib |
| libtiff | libtiff licence (BSD-style) |
| libwebp (with libsharpyuv, webpdemux, webpmux) | BSD-3-Clause |
| OpenJPEG | BSD-2-Clause |
| libpng | PNG Reference Library License v2 |
| zlib-ng / zlib | zlib |
| FreeType | FTL, chosen over GPLv2 |
| HarfBuzz | MIT |
| Little CMS | MIT |
| libavif | BSD-2-Clause |
| Brotli | MIT |
| liblzma (XZ Utils) | Public domain (0BSD). XZ's GPL and LGPL files are tools and build scripts that, as its notice says, do not end up in the binaries |
| Zstandard (Linux wheels) | BSD-3-Clause, chosen over GPLv2 |
| libxcb, libXau (macOS and Linux wheels) | MIT (X11) |

## Copyleft terms seen, and why none apply

- **Dual licences.** FreeType and Zstandard are dual-licensed: their permissive licences (FTL, BSD-3-Clause) apply. Nothing requires the GPLv2 alternative.
- **XZ Utils.** It names GPL and LGPL files that are not in the shipped library.
- **Libraries Pillow can load, but doesn't ship.** Some optional libraries are LGPL, such as FriBiDi for complex text layout. Pillow loads them at run time only when the user installs them; its wheels do not ship them, and heocr does not use them.

## Acknowledgements the licences ask for

The FreeType Project License asks for this line in the documentation of software that uses it. FreeType comes inside PDFium (pypdfium2) and inside Pillow:

> Portions of this software are copyright © 2025 The FreeType Project (www.freetype.org). All rights reserved.

## External programs (not installed by pip)

heocr runs these when they are installed. It never bundles them. See NOTICE.

| Program | Licence | Used for |
|---|---|---|
| Tesseract OCR | Apache-2.0 | OCR (optional) |
| LibreOffice | MPL-2.0 | DOC, RTF, ODT, ODS, XLS, ODP and PPT conversion (optional) |

## Model files inside the wheel

The release wheel holds three more model files by others or with parts by others besides HeOCR's own `orient-v1.onnx` above, which every install has. They are fetched at pinned revisions and checked by size and sha256 when the wheel is built; the repository does not hold them, so an install from GitHub has none of them. Each has its licence and notice next to it in `heocr/models_data/`. These facts are from the models' own Hugging Face pages; where a page gives no copyright line, none is written here.

| File | By | Licence | Source |
|---|---|---|---|
| `heocr_modern_measured.traineddata` (default recognizer) | HeOCR, a fine-tune of Rivok Labs' `heb_rivok`, itself derived from the Tesseract `tessdata_best` Hebrew model | Apache-2.0; its notice credits the training data licences | [HeOCR/heocr-modern-measured](https://huggingface.co/HeOCR/heocr-modern-measured) at revision `4641f621ca4a212c5acf1d007f72b716bc2ca10f`; [LICENSE](src/heocr/models_data/LICENSE.heocr_modern_measured), [NOTICE](src/heocr/models_data/NOTICE.heocr_modern_measured) |
| `ppocrv5_mobile_det.onnx` (photo text detector) | PP-OCRv5_mobile_det, by the PaddleOCR team (PaddlePaddle), in PaddlePaddle's own ONNX release, unchanged | Apache-2.0 | [PaddlePaddle/PP-OCRv5_mobile_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx) at revision `e6f4fa85f00e168c862bc462aebca69eef9b3d3d`; [LICENSE](src/heocr/models_data/LICENSE.ppocrv5_mobile_det), [NOTICE](src/heocr/models_data/NOTICE.ppocrv5_mobile_det) |
| `uvdoc_flat_int8.onnx` (flattener of photographed sheets) | UVDoc, by Tanguy Magne and others; written as ONNX and packed as int8 by HeOCR | MIT | [HeOCR/heocr-uvdoc-int8](https://huggingface.co/HeOCR/heocr-uvdoc-int8) at revision `38c989780fa2738c9797c0b43f47287e4bd7638d`, made from [tanguymagne/UVDoc](https://github.com/tanguymagne/UVDoc) at commit `4c9b82b537057aff2526e6dd118a847cdd072e82`; [LICENSE](src/heocr/models_data/LICENSE.uvdoc_flat_int8), [NOTICE](src/heocr/models_data/NOTICE.uvdoc_flat_int8) |

## Optional OCR models

The opt-in capture and specialist routers can use Rivok Labs' Rivok Full and
Lite v2.0 int8, licensed under Apache-2.0 and downloaded explicitly. Their
[component model card](src/heocr/models_data/MODEL_CARD.heb_rivok.md) records
the weight pin and upstream attribution. The distribution preserves the
upstream [LICENSE](src/heocr/models_data/LICENSE.heb_rivok) and
[NOTICE](src/heocr/models_data/NOTICE.heb_rivok).

## Optional non-commercial handwriting reader

`heocr --hw-nc` (or `extract(..., handwriting_nc=True)`) reads handwriting with
`heocr-reader-handwriting-nc` instead of HeOCR's own Apache-2.0 reader. Nothing
uses it unless asked, and it is never in the wheel: the user downloads it with
`heocr --download-model heocr-reader-handwriting-nc`. Its five model files are an
unchanged copy of the ONNX bundle of **Mishkefet-v1** by Itay Inbar
([itayinbar/Mishkefet-v1](https://huggingface.co/itayinbar/Mishkefet-v1) at
revision `16380452d62839f369c36f17312c94d5d1af1768`). They are mirrored at
[HeOCR/heocr-reader-handwriting-nc](https://huggingface.co/HeOCR/heocr-reader-handwriting-nc)
at revision `a8439bc6a9ab392b0fd89a84385c5cc62c753aa4` and checked by sha256.
They are licensed **CC BY-NC-SA 4.0: non-commercial use only**; heocr's
Apache-2.0 licence does not extend to them.

The code that reads them, `heocr/ocr/handwriting_nc.py`, is the line-reading part
of Mishkefet's reference reader
([itayinbarr/mishkefet-app](https://github.com/itayinbarr/mishkefet-app),
`tools/model/reference.py`, commit `95884b6`). That code is under the MIT License,
Copyright (c) 2026 Itay Inbar, and its licence text is in that file.

**NC v1.3 (draft, not yet published).** The next version of this optional
reader is in HeOCR's own reader format and is read by
`heocr/ocr/handwriting_reader.py`. It continues HeOCR's Apache handwriting
reader and contains no Mishkefet-v1 weights or language models. It is
CC BY-NC-SA 4.0, non-commercial use only, because its training lines include
BiblIA (CC BY-NC-SA 4.0) and the HHD dataset (non-commercial research only).
Its [model card](src/heocr/models_data/MODEL_CARD.heocr_reader_handwriting_nc_v1.3.md)
and [NOTICE](src/heocr/models_data/NOTICE.heocr_reader_handwriting_nc_v1.3)
list every source. Until it is published, `--hw-nc` downloads v1.2.

## When to redo this audit

Redo it whenever a dependency is added, or a minimum version raised, and before each release (D5f). A new runtime dependency must also pass the allow-list in `scripts/package_smoke.py`.

## Optional Dicta pointing prior

DICTA, The Israel Center for Text Analysis, publishes
[DictaBERT-large-char-menaked and its tokenizer](https://huggingface.co/dicta-il/dictabert-large-char-menaked/tree/4dfc20b94565d7868e1c8c00bf039d38c071a062)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). HeOCR's export
script converts the checkpoint to ONNX and can optionally quantize its weights
to int8. The export carries the attribution, source, licence and changes in its
metadata. The optional runtime uses [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers/blob/main/LICENSE),
licensed under Apache-2.0, for the tokenizer file. HeOCR uses stock Transformers
to construct the export from safetensors and its own inference code to consume it.


## Optional code detection for guarded handwriting

The `handwriting-guard` extra uses [ZXing-C++](https://github.com/zxing-cpp/zxing-cpp)
through its `zxing-cpp` Python bindings (Apache-2.0). Detection runs locally.

## Baseline post-processing for the ONNX segmenter

`src/heocr/handwriting_blla.py` follows the baseline vectorisation and polygon code of
[Kraken](https://github.com/mittagessen/kraken) 7.2 (`kraken/lib/segmentation.py`, Copyright 2019 Benjamin Kiessling,
Apache-2.0): ridge filter, outline tracing, seam carving. The skeleton thinning table, the line drawing, the
Douglas-Peucker arithmetic and the flood-fill order are taken from [scikit-image](https://scikit-image.org) 0.26
(BSD-3-Clause, Copyright the scikit-image contributors), and the Sobel filter and affine matrix reproduce its
definitions, so that the results agree with Kraken's. It needs only NumPy (the `handwriting-lite` extra); the
file header names the origins.
