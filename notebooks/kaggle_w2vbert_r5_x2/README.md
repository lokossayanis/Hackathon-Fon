# w2v-BERT, pari A 5ᵉ tour, variante x2 (#61)

Départ : `lokossayanis/fongbe-w2vbert-r4` (glouton val_general 12,71 %). Pseudo-transcriptions `pseudo_test_r6.csv` (dataset `fongbe-extra`),
produites par la combinaison 300M 3ᵉ tour x2 (Darel) + w2v-BERT 4ᵉ tour + LM finaux, qui fait 0,071941 sur Zindi ; général 85 % + Bible 95 %.
Seed 55, pseudo-transcriptions répétées 2 fois (x2).

Lancer : remplacer `KAGGLE_USER` par ton nom d'utilisateur Kaggle dans `kernel-metadata.json`, puis `kaggle kernels push -p notebooks/kaggle_w2vbert_r5_x2`, puis dans l'éditeur Secrets → `HF_TOKEN`,
accélérateur GPU, Save & Run All. Si le statut reste QUEUED, annuler et relancer depuis l'éditeur.
Contrôles : ≈ 8 290 pseudo-transcriptions « x 2 » ; départ val_general ≈ 12,71 % en glouton ; fin ≤ 12,95 %.
