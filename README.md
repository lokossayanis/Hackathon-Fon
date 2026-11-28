# Hackathon Fon — ASR tonal frugal pour le fongbe

Notre repo d'équipe pour le challenge Zindi **Frugal Tonal ASR for Fongbe** : transcrire du fongbe avec tous ses tons,
sur 1 thread CPU (≤ 1 000 Mo, RTF ≤ 1, ≤ 2 Go de RAM).

> ⚠️ **Repo privé, données confidentielles.** Ne jamais committer les CSV, l'audio ou les poids, et ne jamais rendre
> ce repo public. Tout ce qui est dans `data/` est ignoré par git.

- Fiche d'info du challenge : [docs/HACKATHON.md](docs/HACKATHON.md)
- Plan d'attaque et questions d'équipe : [doc partagé](https://claude.ai/artifact/SKtJvgFdjyC1pU3weSE4Tb)

## Structure

```
data/            CSV + audio du concours (ignoré par git, à télécharger soi-même)
docs/            documentation d'équipe
official/        fichiers des organisateurs, NON modifiés (syllabify, score, measure_frugality, notebook…)
src/fongbe_asr/  notre code (métrique locale, puis données, modèles, inférence)
scripts/         scripts en ligne de commande (stats, préparation, soumission…)
tests/           tests
notebooks/       explorations
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest   # socle : données, métrique, évaluation, inférence CPU
pip install -r requirements-train.txt    # en plus pour entraîner en local sur GPU (torch, transformers)
python -m pytest tests     # si ROS est installé : env -u PYTHONPATH python -m pytest tests
```

### Données

1. Placer les CSV du concours (téléchargés sur Zindi) dans `data/`.
2. Télécharger l'audio depuis le bucket public des organisateurs (<https://storage.googleapis.com/fongbe/>).
   Le script vérifie le MD5 de chaque archive, l'extrait dans `data/audio/...` puis la supprime ; il reprend là où il
   s'est arrêté si on le relance.

```bash
python scripts/download_audio.py --parts test               # 2,5 Go — suffit en local
python scripts/download_audio.py --parts test reliable      # 15 Go — premiers entraînements
python scripts/download_audio.py --parts all                # 42,4 Go — tout (≈ 45 Go libres nécessaires)
```

| Partie | Archives | Taille |
|---|---|---|
| `test` | 2 | 2,5 Go |
| `reliable` | 6 | 12,3 Go |
| `religious` | 3 | 4,6 Go |
| `uncertain` | 11 | 22,9 Go |

En local, on ne prend que ce dont on a besoin ; l'entraînement lourd se fait sur Kaggle.

### Kaggle

Les entraînements se lancent depuis le terminal avec l'outil `kaggle` (`pip install kaggle six`, token dans
`~/.kaggle/access_token`). Deux datasets **privés** servent d'entrée : `lokossayanis/fongbe-csv` (les CSV) et
`lokossayanis/fongbe-code` (copie de `src/`, `scripts/`, `official/` — à republier après chaque changement de code :
`kaggle datasets version -p <dossier> -m "..." --dir-mode zip`).

```bash
kaggle kernels push -p notebooks/kaggle_baseline        # baseline w2v-BERT (#6), GPU par défaut (T4)
kaggle kernels status lokossayanis/fongbe-baseline-w2vbert
kaggle kernels output lokossayanis/fongbe-baseline-w2vbert -p outputs/baseline
```

- Ne pas passer `--accelerator NvidiaTeslaT4` : c'est « T4 x2 », file d'attente très longue. Le GPU par défaut est un T4.
- Maximum 2 sessions GPU en même temps par compte ; ~30 h de GPU par semaine.
- Tester d'abord une version courte (100 steps) avant un long run.
- [`notebooks/kaggle_setup.ipynb`](notebooks/kaggle_setup.ipynb) : variante interactive (clone du repo via un secret
  `GITHUB_TOKEN`) pour explorer à la main.

## Manifestes et validation

```bash
PYTHONPATH=src python scripts/prepare_data.py [--check-audio]       # → data/manifests/*.jsonl + stats.json
PYTHONPATH=src python scripts/evaluate.py --predictions preds.csv [--log --name … --author … --model … --data … --seed …]
```

| Split | Contenu | Taille |
|---|---|---|
| `train` | fiable hors validation + Bible hors JDG, ≤ 25 s | 63 007 extraits, 137,8 h, 599 voix |
| `train_uncertain` | incertain ≤ 25 s (usage à décider par expérience) | 69 187 extraits, 196,0 h |
| `val_general` | `recommended_validation = 1` (voix jamais vues) | 2 396 extraits, 5,2 h, 14 voix |
| `val_bible` | livre des Juges (JDG) entier, retiré du train | 1 194 extraits, 2,8 h |
| `test` | Test.csv | 9 407 extraits |

Entraînement local (ou Kaggle) sur n'importe quel manifeste, avec la recette Omnilingual de #7 :

```bash
PYTHONPATH=src python scripts/train_ctc.py --train data/manifests/train.jsonl --name mon-essai --steps 3000 \
    [--batch-seconds 160 --freeze-layers 8 --optim adamw8bit] [--log --author …]   # → runs/mon-essai/
python scripts/download_audio.py --parts reliable --only data/manifests/mon_manifeste.jsonl  # audio de ce manifeste seul
```

A/B des données incertaines (#9) : [`experiments/ab9_incertain.md`](experiments/ab9_incertain.md).

Les prédictions à évaluer : CSV `id, transcription`, texte **brut tonalisé** (avant syllabify). Le chiffre de référence
est `val_mix` (68 % général + 32 % Bible, comme le test). Chaque expérience est loggée dans
[`experiments/results.csv`](experiments/README.md).

## Décodage avec LM (#10, #20)

Corpus, LM KenLM et réglage : [docs/LM.md](docs/LM.md) et [docs/REGLAGE_DECODAGE.md](docs/REGLAGE_DECODAGE.md).
Les log-probabilités CTC du modèle fine-tuné (validation + test) sortent du notebook
[`notebooks/kaggle_logits/`](notebooks/kaggle_logits/) (`val_logprobs.npz`, `test_logprobs.npz`, `fongbe_vocab.json`,
blank = 0) et se passent à `scripts/decode/tune_decoding.py`.

## Commandes utiles

```bash
python official/syllabify.py                  # auto-test de syllabify
python official/test_score.py                 # doit afficher 12/12
PYTHONPATH=src python -m pytest -q tests      # nos tests
python scripts/data_stats.py                  # stats des données
PYTHONPATH=src python -m fongbe_asr.metric --reference ref.csv --submission hyp.csv   # WER pondéré local
python official/syllabify.py preds.csv submission.csv                                 # fichier à soumettre
PYTHONPATH=src python -m fongbe_asr.tone_analysis --reference ref.csv --submission hyp.csv \
    --group-by recommended_validation                                                # confusion des tons, tons vs segments
PYTHONPATH=src python scripts/units_report.py --with-religious                        # 3 schémas d'unités CTC comparés
PYTHONPATH=src python scripts/tone_conventions.py                                     # Bible / incertain vs fiable
python official/measure_frugality.py --weights model/ \
    --command "python infer.py --csv {csv} --root {root} --output {output}" \
    --csv data/Train_reliable.csv --limit 300                                        # contrôle de frugalité
```

## Conventions d'équipe

- Une branche par issue, PR vers `main`, revue par un coéquipier.
- Chaque expérience note : config, seed, score de validation (voix `recommended_validation`), RTF.
- Toute ressource externe (modèle, texte) est ajoutée au [registre des licences](docs/LICENCES.md) avant usage.
