# Réglage du décodage beam search + LM (#20)

Log-probs : Omnilingual CTC-300M fine-tuné 18k steps (#7), modèle **fp32 GPU** (notebook Kaggle
`fongbe-omni300m-logits`). LM : nos 4-grammes mots KenLM binaires (#10), appris sur le train seul (voix de validation
et livre JDG exclus). Métrique : `weighted_wer` (WER syllabique pondéré, métrique Zindi). Validation complète :
2 396 extraits `val_general`, 1 194 `val_bible`.

```
PYTHONPATH=src python scripts/decode/tune_decoding.py --logprobs data/logits/val_logprobs.npz \
    --alphas 0.3 0.5 0.7 0.9 1.1 1.3 --betas 0 1 2 3 4 --beams 32 64 --cross --name kaggle_fp32_full
```

## Résultats

| Décodage | val_general | val_bible | val_mix |
|---|---|---|---|
| Glouton | 15,95 % | 4,79 % | 12,36 % |
| Beam + LM général partout | 12,74 % | 4,53 % | 10,10 % |
| **Beam + LM général / LM Bible routé** | **12,74 %** | **3,77 %** | **9,86 %** |

- Réglage retenu : **LM général alpha 0,7, beta 2** ; **LM Bible alpha 1,1, beta 3** ; **beam 64**.
- Sur la Bible, le LM Bible fait **−17 % relatif** par rapport au LM général (3,77 % contre 4,53 %).
- L'optimum est plat : les 5 meilleurs réglages de chaque split sont à moins de 0,1 point. Beam 64 gagne 0,14 point
  sur val_general par rapport à beam 32, et rien sur la Bible.
- Le glouton reproduit à l'identique `val_report.json` du notebook (15,95 % / 4,79 %) : mêmes log-probs, même métrique.

## Limites et suite

- val_bible ne contient qu'un livre (JDG), absent du LM : si les versets du test viennent de livres présents dans le
  train, le LM Bible devrait apporter davantage, sans qu'on puisse le mesurer ici.
- Pour le test, réapprendre les LM sur train + validation (plus de texte, mêmes réglages).
- Ces chiffres viennent du modèle fp32 : à remesurer avec les log-probs du système livré int8 CPU
  (`infer.py --dump-logits`), puis vérifier que le réglage tient.
