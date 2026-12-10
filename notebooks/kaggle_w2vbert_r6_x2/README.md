# w2v-BERT, pari A 6ᵉ tour, variante x2 (#61)

Départ : `jeanvictorbrun/fongbe-w2vbert-r5-x2` (5ᵉ tour x2 de Victor, glouton val_general 12,71 %, val_mix 9,87 %).
Pseudo-transcriptions `pseudo_test_r7.csv` (dataset `fongbe-extra`), produites par la combinaison 300M 3ᵉ tour x2 (Darel) +
w2v-BERT 5ᵉ tour x2 (Victor) + LM finaux, qui fait 0,071011 sur Zindi ; général 85 % + Bible 95 %. Pseudo-transcriptions répétées 2 fois (x2).

**Seed :** 58 par défaut (Victor). Charly : SEED = 59. Darel : SEED = 60. Ne changer que la seed.

Lancer : remplacer `KAGGLE_USER` par ton nom d'utilisateur Kaggle dans `kernel-metadata.json`, puis `kaggle kernels push -p notebooks/kaggle_w2vbert_r6_x2`,
puis dans l'éditeur Secrets → `HF_TOKEN`, accélérateur GPU T4 x2, Save & Run All. Si le statut reste QUEUED, annuler et relancer depuis l'éditeur.
Contrôles : ≈ 8 290 pseudo-transcriptions « x 2 » ; 153 ou 154 exclusions ; départ val_general ≈ 12,71 % en glouton ; fin ≤ 12,95 %.
