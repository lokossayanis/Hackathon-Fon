# Omnilingual CTC-300M, pari A 5ᵉ tour, variante x2, lignée x2 de Darel (#61)

Départ : `dareldahzoundji/fongbe-omni300m-r4-x2` (glouton val_mix 10,74 %). Pseudo-transcriptions `pseudo_test_r6.csv` (dataset `fongbe-extra`),
produites par la combinaison 300M 3ᵉ tour x2 + w2v-BERT 4ᵉ tour + LM finaux, qui fait 0,071941 sur Zindi ; général 85 % + Bible 95 %.
Seed 56, pseudo-transcriptions répétées 2 fois (x2).

Lancer (id déjà au nom de `dareldahzoundji`) :
`kaggle kernels push -p notebooks/kaggle_omni300m_r5_x2`, et dans l'éditeur Secrets → `HF_TOKEN`, accélérateur GPU, Save & Run All.
Contrôles : ≈ 8 290 pseudo-transcriptions « x 2 » ; départ val_mix ≈ 10,74 % en glouton ; fin ≤ 11,0 %.
