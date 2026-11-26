#!/bin/bash
# Lance le benchmark RTF / RAM / taille de chaque candidat via official/measure_frugality.py (issue #5).
#   bash scripts/bench/run_all.sh [LIMIT] [candidat ...]
# Rapports JSON dans runs/bench/ (ignoré par git). Audio : scripts/bench/make_bench_audio.py.
set -u
cd "$(dirname "$0")/../.."
source .venv/bin/activate
LIMIT=${1:-300}; shift || true
OUT=runs/bench; mkdir -p "$OUT"

declare -A MODEL FRONT
MODEL[omni300m]=models/omni300m-int8-sherpa/model.int8.onnx;                           FRONT[omni300m]=raw
MODEL[xlsr300m]=models/xlsr300m-int8/model.int8.onnx;                                  FRONT[xlsr300m]=raw
MODEL[w2vbert-L6]=models/w2vbert-L6-int8/model.int8.onnx;                              FRONT[w2vbert-L6]=w2vbert
MODEL[w2vbert-L12]=models/w2vbert-L12-int8/model.int8.onnx;                            FRONT[w2vbert-L12]=w2vbert
MODEL[zipformer-s]=models/sherpa-onnx-zipformer-ctc-small-zh-int8-2025-07-16/model.int8.onnx; FRONT[zipformer-s]=fbank80
MODEL[fastconf110m]=models/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8/model.int8.onnx; FRONT[fastconf110m]=fbank80

NAMES=("$@"); [ ${#NAMES[@]} -eq 0 ] && NAMES=(omni300m xlsr300m w2vbert-L6 w2vbert-L12 zipformer-s fastconf110m)
for n in "${NAMES[@]}"; do
  m=${MODEL[$n]}; [ -f "$m" ] || { echo "== $n : $m absent, ignoré"; continue; }
  for set in bench bench_long; do
    lim=$([ $set = bench ] && echo "--limit $LIMIT" || echo "")
    echo "== $n / $set"
    python official/measure_frugality.py --weights "$m" $lim --csv data/$set/bench.csv --report "$OUT/$n.$set.json" \
      --command "python scripts/bench/bench_infer.py --model $m --frontend ${FRONT[$n]} --stats $OUT/$n.$set.stats.json --csv {csv} --root {root} --output {output}" \
      2>&1 | grep -vE 'WARNING: network|onnxruntime:'
  done
done
