# 300M adapté aux voix du test (#61, pari A) : à lancer sur le compte Kaggle de Darel

Pendant du run 2c (w2v-BERT) pour l'autre encodeur du système. Part du **300M du système** (moyenne des runs 1 et 2,
`avg12`) et continue l'entraînement avec les pseudo-transcriptions du test (route générale, 70 % les plus sûres), avec
la recette du run 2 du 300M. **Rien de ce run ne part sur Zindi ni dans le système livré sans l'accord écrit des
organisateurs. À lancer seulement quand l'accord est arrivé**, au plus tard le 11/12 au matin.

## Prérequis

- Accès en lecture aux datasets privés `lokossayanis/fongbe-csv`, `fongbe-code`, `fongbe-extra` et
  **`fongbe-omni300m-avg12`** (nouveau : les poids du 300M du système, partagés par Yanis).
- Le secret `HF_TOKEN` (audio du concours), comme pour le 2b et le 2c.

## Lancer

1. `git pull`, remplacer `KAGGLE_USER_DAREL` dans `kernel-metadata.json` ;
2. `kaggle kernels push -p notebooks/kaggle_omni300m_pariA` ;
3. dans l'éditeur : Add-ons → Secrets → activer `HF_TOKEN`, accélérateur GPU T4, puis « Save Version » → « Save & Run All ».

Durée : ≈ 7 h (entraînement arrêté à 6 h). Il faut ≥ 8 h de quota GPU. Vérifier au bout de 30 à 40 minutes dans le log :
- `exclusions #57 : … extraits retirés` ;
- `pseudo-transcriptions du test : ~4 500 extraits x 1` ;
- le contrôle de départ (`val_report_start`) : environ **11,25 %** sur val_mix en glouton (le 300M avg12).

## Après

Partager le notebook avec Yanis : il lui faut `val_logprobs.npz`, `test_logprobs.npz`, `val_report.json` et
`run_info.json`, qui ne vont jamais dans git.
