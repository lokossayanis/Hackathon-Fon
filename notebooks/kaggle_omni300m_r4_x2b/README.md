# 300M, pari A 4ᵉ tour x2, lignée x2 de Darel (#61)

Départ : `dareldahzoundji/fongbe-omni300m-r3-x2` (3ᵉ tour x2 de Darel : combinaison avec le w2v-BERT 3ᵉ tour = 0,072240 sur
Zindi, meilleur score). Pseudo-transcriptions `pseudo_test_r5.csv` (dataset `fongbe-extra`) répétées 2 fois, seed 54,
9 000 steps (≈ 4 h 30 + 1 h). Compte Kaggle de Darel.

Lancer : `kaggle kernels push -p notebooks/kaggle_omni300m_r4_x2b`, puis dans l'éditeur Secrets → `HF_TOKEN`, accélérateur GPU,
Save & Run All.
Contrôles : ≈ 8 290 pseudo-transcriptions "x 2" ; exclusions #57 : 154 ; départ val_mix ≈ 10,80 % en glouton ; fin ≤ 11,1 %.
