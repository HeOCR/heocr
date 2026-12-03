#!/usr/bin/env bash
set -euo pipefail
cd /heocr
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export DEBIAN_FRONTEND=noninteractive
base=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
code="$base/scripts/visual_print"
if ! python3 -m pip --version >/dev/null 2>&1; then
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends python3-pip
fi
python3 -m pip install -q --target /heocr/evidence-deps 'numpy==2.3.1' 'scipy==1.15.3' \
    'onnxruntime==1.29.0' 'Pillow==11.3.0' 'pypdfium2==5.7.1' 'defusedxml==0.7.1'
export PYTHONPATH="$base/src:/heocr/evidence-deps"
mkdir -p /heocr/keep
jobs=${HEOCR_JOBS:-16}
half=$(cat /heocr/in/half.txt)
sha=$(sha256sum /heocr/in/print-kind-v1.onnx | cut -d ' ' -f1)
python3 "$code/evidence_inputs.py" /heocr/in /heocr/study /heocr/roster.jsonl --jobs "$jobs"
args=(--half "$half" --sha256 "$sha" --jobs "$jobs")
if [[ $half == A ]]; then
    syngen=0d19defda988c691284fde40d52fac85c3da7404
    mkdir -p /heocr/fonts-source
    curl --fail --location --retry 2 --silent --show-error \
      "https://codeload.github.com/HeOCR/hocrsyngen/tar.gz/$syngen" | tar xz --strip-components=1 -C /heocr/fonts-source
    args+=(--fonts /heocr/fonts-source/src/hocrsyngen/data/synthetic/fonts)
else
    args+=(--frozen /heocr/in/frozen.json)
fi
python3 "$code/evidence_study.py" /heocr/roster.jsonl /heocr/in/print-kind-v1.onnx \
    /heocr/keep/scores.json "${args[@]}"
