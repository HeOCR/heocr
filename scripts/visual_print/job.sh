#!/usr/bin/env bash
set -euo pipefail
cd /heocr
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 PYTHONDONTWRITEBYTECODE=1
src=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
gpu_python=python3
for candidate in python3 /opt/venv/bin/python /venv/bin/python /opt/conda/bin/python; do
    if "$candidate" -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null; then
        gpu_python=$candidate
        break
    fi
done
"$gpu_python" -c 'import torch; assert torch.cuda.is_available()'
deps=/heocr/visual-deps
"$gpu_python" -m pip install -q --target "$deps" 'numpy==1.26.4' 'onnx==1.17.0' \
    'onnxruntime==1.21.0' 'Pillow==11.3.0' 'defusedxml==0.7.1'
syngen=0d19defda988c691284fde40d52fac85c3da7404
mkdir -p /heocr/syngen
curl --fail --location --retry 2 --silent --show-error \
    "https://codeload.github.com/HeOCR/hocrsyngen/tar.gz/$syngen" | \
    tar xz --strip-components=1 -C /heocr/syngen
fonts=/heocr/syngen/src/hocrsyngen/data/synthetic/fonts
mkdir -p /heocr/keep
workers=3
shared_bytes=$(df --block-size=1 --output=avail /dev/shm | tail -1)
if ((shared_bytes < 268435456)); then
    workers=0
fi
PYTHONPATH="$src/src:$deps" "$gpu_python" "$src/scripts/visual_print/train.py" /heocr/in/crops.npz /heocr/keep \
    --fonts "$fonts" --device cuda --workers "$workers"
tar cf /heocr/out/output.tar -C /heocr keep
