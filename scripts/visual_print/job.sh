#!/usr/bin/env bash
set -euo pipefail
cd /heocr
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 PYTHONDONTWRITEBYTECODE=1
python -m pip install -q 'onnx==1.17.0' 'onnxruntime==1.21.0'
mkdir -p /heocr/keep
PYTHONPATH=/heocr/in/src python /heocr/in/train.py /heocr/in/crops.npz /heocr/keep --device cuda
sha256sum /heocr/in/crops.npz | cut -d' ' -f1 > /heocr/keep/input-sha256.txt
tar cf /heocr/out/output.tar -C /heocr keep
