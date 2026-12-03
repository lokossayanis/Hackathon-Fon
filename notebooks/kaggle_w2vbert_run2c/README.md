# Run 2c du w2v-BERT (#61, pari A) : à lancer sur le compte Kaggle de Darel

Auto-apprentissage sur l'audio du test : même recette que le run 2b, mais les pseudo-transcriptions viennent du **test**
(route générale) au lieu de val_general. **Rien de ce run ne part sur Zindi ni dans le système livré sans l'accord écrit
des organisateurs** (question posée sur le chat Zindi le 2/12).

Différences de code avec `kaggle_w2vbert_run2b` :
- `pseudo_test_general.csv` (dataset privé `fongbe-extra`) au lieu de `pseudo_val_general.csv` ;
- `PSEUDO_REPEAT = 1` : 70 % du général du test, une seule fois (≈ 10 h d'audio) ;
- la validation n'entre plus dans l'entraînement : le rapport de validation devient une mesure honnête.

## Lancer

Mêmes prérequis que le run 2b (accès aux 3 datasets et à `fongbe-w2vbert-aug`, secret `HF_TOKEN`), puis :

1. `git pull`, remplacer `KAGGLE_USER_DAREL` dans `kernel-metadata.json` ;
2. `kaggle kernels push -p notebooks/kaggle_w2vbert_run2c` ;
3. dans l'éditeur Kaggle : Add-ons → Secrets → activer `HF_TOKEN`, puis « Save Version » → « Save & Run All ».

Durée : ≈ 8,5 h, il faut ≥ 9 h de quota GPU. Vérifier au bout de 20 à 30 minutes dans le log :
- `exclusions #57 : 153 extraits retirés` ;
- `pseudo-transcriptions du test : N extraits x 1` (N ≈ 4 500) ;
- le contrôle de départ autour de **13,92 %** sur val_general.

## Après

Partager le notebook avec Yanis. Il lui faut `val_report.json`, `run_info.json`, `val_logprobs.npz` et
`test_logprobs.npz`, qui ne vont jamais dans git.
