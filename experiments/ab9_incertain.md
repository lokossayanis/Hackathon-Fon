# A/B #9 : les 198 h aux tons incertains aident-elles ou polluent-elles ?

## Protocole

- **Modèle** : Omnilingual CTC-300M (`hf-audio/omniasr-ctc-300m-v2`), même recette que #7 (tête réduite recopiée
  depuis le pré-entraînement), `scripts/train_ctc.py`. Mêmes réglages et **même nombre de steps** pour toutes les
  variantes (budget de calcul égal) ; seed 42.
- **Données** (`scripts/make_ab_uncertain.py`, seed 42) : un tirage fiable A de 20 h, un tirage incertain U de 20 h
  stratifié par protocole. Les variantes partagent exactement A et U :

| Variante | Données | Question |
|---|---|---|
| `A_fiable` | A | référence |
| `B_incertain` | A + U | l'incertain aide-t-il, tons compris ? |
| `C_incertain_masque` | A + U, cible sans tons | aide-t-il les segments si on jette ses tons ? |
| `B_p1` / `B_p2` / `B_p3` (option) | A + 20 h d'un seul protocole | quel protocole a des tons utilisables ? |

- **Mesures** (`scripts/evaluate.py`, sur `val_general` et `val_bible`) : SER sans tons (segments) et TER
  conditionnel (tons) **séparément**, plus le WER pondéré et `val_mix`.

## Lecture

| Comparaison | Si mieux | Si pire |
|---|---|---|
| B vs A, SER sans tons | l'incertain aide les segments | — |
| B vs A, TER | ses tons sont utilisables tels quels | ses tons polluent → #13 (ré-étiquetage) ou #14 (tête sans tons) |
| C vs A, SER sans tons | apport segmental pur | — |
| B vs C, TER | ses tons valent mieux que rien | les masquer est préférable |

Attention : en tête unique, une cible sans tons apprend aussi au modèle à **omettre** des tons. Un TER pire en C est
attendu ; c'est le gain en SER qui compte, et c'est l'argument pour la tête auxiliaire de #14.

## Commandes

```bash
PYTHONPATH=src python scripts/prepare_data.py
PYTHONPATH=src python scripts/make_ab_uncertain.py --hours 20 --seed 42 [--per-protocol]
python scripts/download_audio.py --parts reliable religious uncertain \
    --only data/manifests/ab9/*.jsonl data/manifests/val_general.jsonl data/manifests/val_bible.jsonl
pip install bitsandbytes                      # AdamW 8 bits, pour tenir sur 6 Go
bash scripts/run_ab9.sh                       # STEPS=3000 BATCH_SECONDS=80 OPTIM=adamw8bit par défaut
```

## Mémoire et vitesse mesurées (RTX 3050 Laptop 6 Go, 300M, audio synthétique de 10 s, bf16)

| Optimiseur | Couches gelées | Audio / batch | s / step | Pic GPU |
|---|---|---|---|---|
| AdamW | 0 | 40 s | OOM | — |
| AdamW | 12 / 24 | 80 s | 2,62 | 4,39 Go |
| AdamW | 18 / 24 | 80 s | 2,54 | 3,78 Go |
| AdamW 8 bits | 0 | 40 s | 2,52 | 3,25 Go |
| **AdamW 8 bits** | **0** | **80 s** | **3,14** | **3,74 Go** |
| AdamW 8 bits | 0 | 160 s | OOM | — |

Retenu : AdamW 8 bits, rien de gelé, 80 s par batch, soit ≈ 2,6 h par variante pour 3 000 steps (≈ 8 h pour A, B, C).
C'est la recette de #7 (tout le modèle est entraîné), avec un batch plus petit (80 s contre ≈ 110 s).

## Résultats

À remplir (une ligne par variante dans `experiments/results.csv`, noms `ab9-*`).

| Variante | SER sans tons (gén.) | TER (gén.) | WER val_general | WER val_bible | val_mix |
|---|---|---|---|---|---|
| A_fiable | | | | | |
| B_incertain | | | | | |
| C_incertain_masque | | | | | |

**Décision pour le professeur** : à remplir.
