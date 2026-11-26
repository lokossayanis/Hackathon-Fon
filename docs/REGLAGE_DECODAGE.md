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

## Système livré int8 CPU

Export : `export_omni.py --checkpoint models/omni300m_ft/model` → `model.int8.onnx` 355 Mo, décodage glouton identique à
PyTorch sur 8 extraits de contrôle. Comparaison sur 1 500 extraits de validation tirés au hasard (1 000 général, 500
Bible, 3,4 h), log-probs de `infer.py --dump-logits` contre celles du notebook, mêmes LM et réglages :

| Log-probs | val_general glouton | val_general LM | val_bible LM | val_mix LM |
|---|---|---|---|---|
| fp32 GPU (notebook) | 16,81 % | 13,43 % | 3,57 % | 10,26 % |
| **int8 CPU (système livré)** | 16,87 % | 13,45 % | 3,53 % | **10,26 %** |

La quantification int8 ne coûte rien de mesurable. RTF de l'encodeur 0,43 à 0,45 avec 4 processus simultanés sur la
machine (0,36 seul). Système assemblé (`build_system.py`, LM `--final`, routeur) : **361,7 Mo**.

## Limites et suite

- val_bible ne contient qu'un livre (JDG), absent du LM : si les versets du test viennent de livres présents dans le
  train, le LM Bible devrait apporter davantage, sans qu'on puisse le mesurer ici.
- LM de soumission : train + validation (`build_corpus.py --final`), mêmes réglages.
