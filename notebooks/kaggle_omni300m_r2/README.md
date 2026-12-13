# 300M, pari A 2ᵉ tour (#61) : compte Kaggle de Yanis

Continuation du 300M pari A de Darel (`dareldahzoundji/fongbe-omni300m-pariA`, partagé avec lokossayanis) avec les
pseudo-transcriptions du 3ᵉ tour (`pseudo_test_r3.csv`, dataset `fongbe-extra`), produites par la combinaison
300M pari A + w2v-BERT 2ᵉ tour + LM finaux (0,074174 sur Zindi). Général 85 % + Bible 95 %, seed 47, 9 000 steps.

## Lancer

1. `kaggle kernels push -p notebooks/kaggle_omni300m_r2` ;
2. dans l'éditeur : Add-ons → Secrets → activer `HF_TOKEN`, accélérateur GPU (T4), puis « Save Version » →
   « Save & Run All ».

Durée : ≈ 5,5 h (≈ 4,3 h d'entraînement + téléchargement et évaluations).

## Contrôles dans le log

- exclusions #57 : 153 ou 154 extraits retirés ;
- pseudo-transcriptions du test : ≈ 8 300 extraits ;
- départ (`val_report_start.json`) : val_mix ≈ 11,16 % en glouton ;
- fin : val_mix ≤ 11,4 %.
