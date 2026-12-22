#!/bin/bash
# Per-letter mark head arm (heocr-markhead, 2026-12-22): features from a frozen pointed reader, alignment, head training, export.
# usage: bash in/job.sh BASE_TARGET [trainer args...]   (BASE_TARGET: a fetched .onnx, or OUTPUT.tar:member)
set -uo pipefail
cd /heocr; BASE=$1; shift
mkdir -p work keep out
say(){ local l="[markhead $(date -u +%H:%M:%SZ)] $*"; echo "$l" >> keep/progress.log; echo "$l" > /proc/1/fd/1 2>/dev/null || true; }
finish(){ say "finish rc=$1"; rm -f out/output.tar; tar cf out/output.tar -C keep . ; exit 0; }
say "start"
{ nvidia-smi; echo "nproc $(nproc)"; free -g; python3 -V; } > keep/setup.log 2>&1
python3 -m venv --system-site-packages work/venv >> keep/setup.log 2>&1 || finish 11
PY=/heocr/work/venv/bin/python
for i in 1 2 3; do $PY -m pip --disable-pip-version-check -q install pillow==13.0.0 numpy==2.5.4 python-bidi==0.6.10 onnx==1.18.0 onnxruntime==1.22.1 >> keep/setup.log 2>&1 && break; sleep 15; done
$PY -B -c 'import torch, PIL, numpy, bidi, onnx, onnxruntime; assert torch.cuda.is_available(); print("torch", torch.__version__, "PIL", PIL.__version__, "numpy", numpy.__version__, "onnx", onnx.__version__, "ort", onnxruntime.__version__)' >> keep/setup.log 2>&1 || { say "setup failed"; finish 12; }
say "setup ok: $(tail -1 keep/setup.log)"
$PY -B -u in/fetch.py in >> keep/fetch.log 2>&1 || { say "fetch failed"; tail -3 keep/fetch.log; finish 13; }
say "inputs verified: $(grep -c verified keep/fetch.log) objects"
tar xf in/extras-markhead.tar -C in && rm -f in/extras-markhead.tar
if [[ "$BASE" == *:* ]]; then tar xf "in/${BASE%%:*}" -C work "${BASE#*:}" && BASEPATH="work/${BASE#*:}"; else BASEPATH="in/$BASE"; fi
[[ -s "$BASEPATH" ]] || { say "no base model $BASE"; finish 14; }
(cd in && sha256sum * > /heocr/keep/inputs.sha256 2>/dev/null; sha256sum /heocr/$BASEPATH >> /heocr/keep/inputs.sha256)
say "training on base $BASEPATH"
$PY -B -u in/train.py --in in --keep keep --work work --base "$BASEPATH" "$@" > keep/train.log 2>&1 &
TP=$!
n=0; while kill -0 $TP 2>/dev/null; do sleep 30; n=$((n+1)); (( n % 10 == 0 )) && say "$(grep -vE 'Warning|^ |onnxruntime' keep/train.log | tail -1 | cut -c1-180)"; done
wait $TP; rc=$?
say "trainer exit $rc: $(grep '^.\{9\}completed' keep/train.log | cut -c1-300)"
(cd keep && sha256sum *.npz *.onnx > markhead-SHA256SUMS 2>/dev/null)
finish $rc
