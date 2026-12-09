# w2v-BERT, pari A 4ᵉ tour (#61) : compte Kaggle de Yanis

Départ : `lokossayanis/fongbe-w2vbert-r3`. Pseudo-transcriptions `pseudo_test_r5.csv` (dataset `fongbe-extra`), produites par
la combinaison 300M 3ᵉ tour + w2v-BERT 3ᵉ tour + LM finaux ; général 85 % + Bible 95 %. Seed 51, même recette que le 3ᵉ tour.

Lancer : `kaggle kernels push -p notebooks/kaggle_w2vbert_r4`, puis dans l'éditeur Secrets → `HF_TOKEN`, accélérateur GPU,
Save & Run All.
Contrôles : ≈ 8 290 pseudo-transcriptions ; départ val_general ≈ 12,96 % en glouton ; fin ≤ 13,2 %.
