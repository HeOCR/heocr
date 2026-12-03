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
model=/heocr/in/print-kind-v1.onnx
sha=$(sha256sum "$model" | cut -d ' ' -f1)

score_half() {
    local input=$1
    local half=$2
    local frozen=${3:-}
    local args=(--half "$half" --sha256 "$sha" --jobs "$jobs")
    if [[ $half == A ]]; then
        local syngen=0d19defda988c691284fde40d52fac85c3da7404
        mkdir -p /heocr/fonts-source
        curl --fail --location --retry 2 --silent --show-error \
          "https://codeload.github.com/HeOCR/hocrsyngen/tar.gz/$syngen" | tar xz --strip-components=1 -C /heocr/fonts-source
        args+=(--fonts /heocr/fonts-source/src/hocrsyngen/data/synthetic/fonts)
    else
        test -s "$frozen"
        args+=(--frozen "$frozen")
    fi
    python3 "$code/evidence_inputs.py" "$input" "/heocr/study-$half" "/heocr/roster-$half.jsonl" --jobs "$jobs"
    python3 "$code/evidence_study.py" "/heocr/roster-$half.jsonl" "$model" \
        "/heocr/keep/scores-$half.json" "${args[@]}"
}

if [[ -d /heocr/in/A && -d /heocr/in/B ]]; then
    score_half /heocr/in/A A
    python3 "$code/evidence_policy.py" /heocr/keep/scores-A.json /heocr/keep/summary-A.json \
        --select --freeze /heocr/keep/frozen.json
    score_half /heocr/in/B B /heocr/keep/frozen.json
    python3 "$code/evidence_policy.py" /heocr/keep/scores-B.json /heocr/keep/summary-B.json \
        --frozen /heocr/keep/frozen.json
else
    score_half /heocr/in "$(cat /heocr/in/half.txt)" /heocr/in/frozen.json
fi
