#!/bin/bash
# Contrôles éliminatoires du système livré (#19, #21), sans droits root :
#   1. hors ligne : infer.py tourne réseau coupé (`unshare -rn` : espace de noms réseau sans interface)
#   2. déterminisme : deux runs donnent un fichier de sortie identique octet pour octet
#   3. frugalité : official/measure_frugality.py (taille, RTF 1 cœur, RAM)
#
#   bash scripts/check_offline.sh [CONFIG=system/config.json] [CSV=data/Test.csv] [LIMIT=50]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=${1:-system/config.json}; CSV=${2:-data/Test.csv}; LIMIT=${3:-50}
source .venv/bin/activate
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
head -n $((LIMIT + 1)) "$CSV" > "$TMP/in.csv"
SYSDIR=$(dirname "$CONFIG")

run() { unshare -rn env OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
          python infer.py --config "$CONFIG" --csv "$TMP/in.csv" --root data --output "$1" --format submission 2>/dev/null; }

echo "1. hors ligne…"
unshare -rn sh -c 'python3 -c "import urllib.request as u; u.urlopen(\"https://huggingface.co\", timeout=3)" 2>/dev/null' \
  && { echo "   ✗ le réseau n'est pas coupé"; exit 1; } || true
run "$TMP/a.csv" && echo "   ✓ $(($(wc -l < "$TMP/a.csv") - 1)) transcriptions, réseau coupé"

echo "2. déterminisme…"
run "$TMP/b.csv"
if cmp -s "$TMP/a.csv" "$TMP/b.csv"; then echo "   ✓ sorties identiques ($(md5sum < "$TMP/a.csv" | cut -c1-12))"
else echo "   ✗ sorties différentes"; diff "$TMP/a.csv" "$TMP/b.csv" | head; exit 1; fi

echo "3. frugalité…"
python official/measure_frugality.py --weights "$SYSDIR" --csv "$TMP/in.csv" --root data --allow-network \
  --command "unshare -rn python infer.py --config $CONFIG --csv {csv} --root {root} --output {output}" 2>&1 \
  | grep -vE 'onnxruntime:|WARNING: network|^network'
