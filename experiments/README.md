# Suivi des expériences

[`results.csv`](results.csv) est le tableau de suivi partagé : **une ligne par expérience**, ajoutée par
`scripts/evaluate.py --log` (jamais à la main, pour que les chiffres soient comparables).

```bash
PYTHONPATH=src python scripts/evaluate.py --predictions preds.csv --log \
    --name omni300m-ctc-v1 --author raoul --model omniASR-CTC-300M --data reliable+bible --seed 42 \
    --rtf 0.35 --size-mb 330 --zindi 0.112 --notes "int8, greedy"
```

| Colonne | Sens |
|---|---|
| `val_general_wer` | WER syllabique pondéré (métrique Zindi reproduite) sur les 14 voix de validation |
| `val_bible_wer` | idem sur le livre retiré (JDG) |
| `val_mix_wer` | estimation du test : 68 % général + 32 % Bible — **c'est le chiffre qui décide** |
| `val_general_corpus_wer` | WER standard non pondéré (en attendant la réponse du forum) |
| `TER_conditional` | part des syllabes bien reconnues dont le ton est faux |
| `SER_without_tones` | erreur syllabique si on ignore les tons (qualité « segmentale ») |
| `rtf`, `size_mb` | mesurés avec `official/measure_frugality.py`, 1 thread |
| `zindi_public` | score public si la version a été soumise |

Règles : seed fixée et notée, mêmes manifestes pour tous (`scripts/prepare_data.py`, livre JDG), le nom de
l'expérience renvoie à une branche ou un commit.
