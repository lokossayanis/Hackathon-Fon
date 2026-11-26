#!/bin/bash
# Passe le système livré sur un nouveau professeur Kaggle (#19) : téléchargement, export int8, vérification des poids
# du rescorage, assemblage de system/, contrôles hors ligne / déterminisme / frugalité.
#
#   bash scripts/export/update_teacher.sh lokossayanis/fongbe-omni300m-aug omni300m_aug [CSV_VAL]
#
# Le notebook doit être partagé avec le compte Kaggle local (`~/.kaggle/access_token`). Sa sortie doit contenir le
# checkpoint HF (`model.safetensors` + config) et, pour vérifier les poids, `val_logprobs.npz`. Tout reste hors git :
# models/<nom>/ (checkpoint), runs/export_<nom>/ (ONNX), system/ (livrable). L'élève est pris dans
# data/student/onnx/eleve_zipformer_int8 et ses log-probs de validation dans data/student/logprobs.
# Les poids du rescorage restent 1 / 0,5 sauf si WEIGHTS="1 0.3" est donné.
set -euo pipefail
cd "$(dirname "$0")/../.."
KERNEL=$1; NAME=$2; CSV=${3:-}
WEIGHTS=${WEIGHTS:-"1 0.5"}
STUDENT=data/student/onnx/eleve_zipformer_int8
L=data/lm_final
source .venv/bin/activate

echo "1. téléchargement de $KERNEL → models/$NAME"
mkdir -p "models/$NAME"
[ -n "$(find "models/$NAME" -name model.safetensors -print -quit)" ] || kaggle kernels output "$KERNEL" -p "models/$NAME"
CKPT=$(dirname "$(find "models/$NAME" -name model.safetensors | head -1)")
VAL=$(find "models/$NAME" -name val_logprobs.npz | head -1)
echo "   checkpoint : $CKPT ; log-probs de validation : ${VAL:-absentes}"

echo "2. export int8 → runs/export_$NAME"
[ -f "runs/export_$NAME/model.int8.onnx" ] || \
  python scripts/export/export_omni.py --checkpoint "$CKPT" --vocab configs/vocab.json --out "runs/export_$NAME"
python -c "import json; r = json.load(open('runs/export_$NAME/export_report.json')); print('   parité gloutonne int8 :', r['greedy_identical_int8'], '; taille', r['size_int8_mb'], 'Mo')"

if [ -n "$VAL" ]; then
  echo "3. poids du rescorage sur la validation (LM du train seul)"
  PYTHONPATH=src python scripts/decode/tune_rescore.py --teacher "$VAL" --name "$NAME" \
    --student data/student/logprobs/val_general.npz data/student/logprobs/val_bible.npz --wsyl 0 --wlen 0 | tail -3
else
  echo "3. pas de val_logprobs.npz : poids du rescorage non vérifiés"
fi

echo "4. assemblage de system/ (poids du rescorage : $WEIGHTS)"
python scripts/export/build_system.py --model-dir "runs/export_$NAME" --out system \
  --lm-general $L/models/general.words.4gram.bin --unigrams-general $L/general.unigrams.txt \
  --lm-bible $L/models/bible.words.4gram.bin --unigrams-bible $L/bible.unigrams.txt --router configs/router.json \
  --alpha 0.7 --beta 2 --alpha-bible 1.1 --beta-bible 3 --beam 64 \
  --student-dir $STUDENT --rescore-weights $WEIGHTS --prune-history both

if [ -n "$CSV" ]; then
  echo "5. contrôles sur $CSV"
  bash scripts/check_offline.sh system/config.json "$CSV" 300
fi
