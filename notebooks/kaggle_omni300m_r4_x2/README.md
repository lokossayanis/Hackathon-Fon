# 300M, pari A 4ᵉ tour, variante x2 (#61)

Départ : `lokossayanis/fongbe-omni300m-r3`. Pseudo-transcriptions `pseudo_test_r5.csv` (dataset `fongbe-extra`), produites par
la combinaison 300M 3ᵉ tour + w2v-BERT 3ᵉ tour + LM finaux ; général 85 % + Bible 95 %. Seed 53, pseudo-transcriptions répétées 2 fois (x2), même recette que le 3ᵉ tour.

Lancer : `kaggle kernels push -p notebooks/kaggle_omni300m_r4_x2`, puis dans l'éditeur Secrets → `HF_TOKEN`, accélérateur GPU,
Save & Run All.
Contrôles : ≈ 8 290 pseudo-transcriptions ; départ val_mix ≈ 10,82 % en glouton ; fin ≤ 11,1 %.
Avant de pousser : remplacer `KAGGLE_USER` par ton nom d'utilisateur Kaggle dans `kernel-metadata.json`. Le contrôle affiche "x 2" pour les pseudo-transcriptions.
