#!/usr/bin/env bash
# A/B de l'issue #9 : mêmes réglages pour toutes les variantes, seule la donnée change.
#   bash scripts/run_ab9.sh [variantes…]        (défaut : A_fiable B_incertain C_incertain_masque)
# Réglages surchargeables par variables d'env : STEPS, BATCH_SECONDS, FREEZE, OPTIM, SEED, AUTHOR.
# Défauts calés sur un GPU de 6 Go (RTX 3050, mesuré) : 300M entier, AdamW 8 bits, 80 s d'audio par batch
# → 3,7 Go de pic, ≈ 3,1 s/step, soit ≈ 2,6 h par variante pour 3 000 steps. Demande `pip install bitsandbytes`.
# Sur un T4 (16 Go) : OPTIM=adamw BATCH_SECONDS=160 possible.
set -euo pipefail
cd "$(dirname "$0")/.."
VARIANTS=("${@:-A_fiable B_incertain C_incertain_masque}")
STEPS=${STEPS:-3000} BATCH_SECONDS=${BATCH_SECONDS:-80} FREEZE=${FREEZE:-0} OPTIM=${OPTIM:-adamw8bit}
SEED=${SEED:-42} AUTHOR=${AUTHOR:-darel}
for v in ${VARIANTS[@]}; do
  echo "=== $v ==="
  PYTHONPATH=src python scripts/train_ctc.py --train "data/manifests/ab9/$v.jsonl" --name "ab9-$v-s$SEED" \
    --steps "$STEPS" --batch-seconds "$BATCH_SECONDS" --freeze-layers "$FREEZE" --optim "$OPTIM" --seed "$SEED" \
    --log --author "$AUTHOR" --notes "issue #9"
done
