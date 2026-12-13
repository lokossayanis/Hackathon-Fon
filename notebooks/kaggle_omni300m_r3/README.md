# 300M, pari A 3ᵉ tour (#61) : compte Kaggle de Yanis

Départ : `lokossayanis/fongbe-omni300m-r2`. Pseudo-transcriptions `pseudo_test_r4.csv` (300M r2 + w2v r2 + LM finaux,
0,073616 sur Zindi), général 85 % + Bible 95 %. Seed 48, 9 000 steps. Variante x2 (pseudo répétées 2 fois, seed 49) :
`notebooks/kaggle_omni300m_r3_x2/`.

Lancer : `kaggle kernels push`, puis dans l'éditeur Secrets → `HF_TOKEN`, accélérateur GPU, Save & Run All.
Contrôles : ≈ 8 290 pseudo-transcriptions ; départ val_mix ≈ 10,95 % ; fin ≤ 11,2 %.
