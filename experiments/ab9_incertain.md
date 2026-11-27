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

Une ligne par variante dans `experiments/results.csv` (noms `ab9-*`). Glouton, en % ; TER = TER conditionnel du général.

| Variante | Steps | SER sans tons (gén.) | TER (gén.) | WER val_general | WER val_bible | val_mix |
|---|---|---|---|---|---|---|
| A_fiable | 3 000 | 16,05 | 9,02 | 22,95 | 24,35 | 23,40 |
| B_incertain | 3 000 | 17,45 | 10,05 | 25,33 | 24,18 | 24,96 |
| C_incertain_masque | 3 000 | 17,64 | 14,08 | 28,90 | 26,32 | 28,07 |
| **A_fiable** | 6 000 | **14,38** | **7,96** | **20,37** | 23,68 | **21,43** |
| B_incertain | 6 000 | 15,58 | 8,64 | 22,54 | 23,15 | 22,74 |
| D : 2 têtes, λ = 0,3 (#14) | 6 000 | 15,30 | 9,27 | 22,48 | 23,74 | 22,88 |
| E : tons ré-étiquetés (#13) | 6 000 | 15,61 | 8,47 | 22,16 | **22,81** | 22,37 |
| E-20 : ré-étiquetés, incertain à 20 % | 6 000 | 14,69 | 8,21 | 20,85 | 23,32 | 21,65 |
| D-20 : 2 têtes, incertain à 20 % | 6 000 | 14,58 | 8,49 | 21,06 | 23,73 | 21,92 |

À 6 000 steps, B a vu le fiable autant de fois que A à 3 000 steps. Les comparaisons à calcul égal sont les lignes à 6 000 steps.

**Décision** :
- Aucune variante avec incertain ne bat le fiable seul en local.
- Le ré-étiquetage (#13) est la meilleure façon d'utiliser l'incertain : meilleur WER Bible, et E-20 bat D-20.
- À pleine échelle sur Kaggle (copie du run 2 + incertain ré-étiqueté à 20 %, `omni300m-relabel2-12k`), le glouton val_mix fait 11,26 % contre 11,34 %, sous le seuil fixé d'avance (−0,2 point).
- **L'incertain est abandonné**, et la tête auxiliaire sans tons (#14) aussi. Le professeur reste entraîné sur fiable + Bible.
