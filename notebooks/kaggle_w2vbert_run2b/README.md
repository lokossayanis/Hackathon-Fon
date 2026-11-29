# Run 2b du w2v-BERT (#61) : à lancer sur le compte Kaggle de Darel

Simulation de l'auto-apprentissage sur le test : même recette que le run 2a (#63), avec en plus les
pseudo-transcriptions de val_general. Seule différence de code avec `kaggle_w2vbert_run2a` : `USE_PSEUDO = True`.

## Avant de lancer (une fois)

1. **Yanis** partage avec le compte Kaggle de Darel, en lecture (bouton « Share » sur chaque page) :
   - les datasets privés `lokossayanis/fongbe-csv`, `lokossayanis/fongbe-code`, `lokossayanis/fongbe-extra` ;
   - le notebook `lokossayanis/fongbe-w2vbert-aug` (sa sortie `model/` est le point de départ).
2. **Darel** remplace `KAGGLE_USER_DAREL` par son nom d'utilisateur Kaggle dans `kernel-metadata.json`.

## Lancer

```bash
kaggle kernels push -p notebooks/kaggle_w2vbert_run2b
```

Ou bien dans l'interface Kaggle : importer `w2vbert_run2b.ipynb`, ajouter les 3 datasets et la sortie de
`fongbe-w2vbert-aug` en Input, accélérateur **GPU T4** (un seul GPU est utilisé, T4 x2 convient), Internet activé
(téléchargement de l'audio). Pas besoin de secret Hugging Face.

Durée : ≈ 8,4 h (6 000 steps, arrêt propre de l'entraînement à 7,9 h ; il faut ≥ 9 h de quota GPU). Vérifier au bout de 20 minutes dans le log :
- `exclusions #57 : 153 extraits retirés` ;
- `pseudo-transcriptions : 1676 extraits x 3` ;
- le contrôle de départ doit redonner le run 1 : environ **13,92 %** sur val_general.

## Après

Envoyer à Yanis (hors git) : `val_report.json`, `val_report_start.json`, `train_log.csv`, `run_info.json`,
`val_logprobs.npz`, `test_logprobs.npz`. Le modèle (`model/`, 2,4 Go) reste sur Kaggle tant que la simulation n'est
pas tranchée.

Rien de ce run ne va dans git : les pseudo-transcriptions et les log-probs sont des données du concours.
