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

## Rescorage N-best avec l'élève (#19)

Le beam + LM du professeur propose un N-best ; chaque hypothèse est rescorée par LM + Σ w · log P_CTC sous le
professeur et sous l'élève Zipformer de Raoul (#15, `fongbe_asr.rescore`). `infer.py` remet les colonnes de l'élève
(ordre de son `tokens.txt`) dans l'ordre du vocabulaire du professeur. Validation complète, log-probs fp32 du
professeur, LM appris sur le train seul :

| Décodage | val_general | val_bible | val_mix |
|---|---|---|---|
| Sans rescorage (`decode`, système précédent) | 12,74 % | 3,78 % | 9,86 % |
| 16-best `prune_history=false`, poids 0,5 / 0,5 | 12,59 % | 3,78 % | 9,76 % |
| 16-best `prune_history=true`, poids 0,5 / 0,5 | 12,68 % | 3,77 % | 9,82 % |
| Union des deux N-best (`both`), poids 0,5 / 0,5 | 12,50 % | 3,78 % | 9,69 % |
| **Union (`both`), poids 1 / 0,5** | **12,46 %** | **3,69 %** | **9,64 %** |
| idem, élève **int8** de `infer.py` | 12,46 % | 3,69 % | **9,64 %** |

- `prune_history=true` (ce que fait `decode()`) donne un N-best court (7,4 hypothèses en moyenne sur le général, 2 sur
  la Bible) ; `false` donne un top-1 moins bon. Réunir les deux (proposé par Yanis) gagne sur les deux tableaux.
- Le rescorage avec le professeur seul n'apporte rien (10,26 % → 10,27 % sur 1 500 extraits) : le gain vient de l'élève.
- L'élève int8 exporté (`model.int8.onnx`, 25,6 Mo) donne le même score que ses log-probs fp32 ; argmax identique sur
  99,2 % des trames.

Système livré (`build_system.py --student-dir … --rescore-weights 1 0.5 --prune-history both`, LM `--final`),
`scripts/check_offline.sh` sur 296 extraits de validation (38,6 min) : hors ligne ✓, déterministe ✓,
**387,3 Mo, RTF 0,228** (professeur 0,196, élève 0,019, décodage + rescorage 0,012), **RAM 0,87 Go**.

### Réglage des poids du rescorage : pas de gain (#20)

`scripts/decode/tune_rescore.py` met en cache l'union des N-best et, par hypothèse, le score LM mots, log P_CTC
professeur et élève, un LM de syllabes KenLM 4-grammes (train seul) et le nombre de syllabes, puis règle
`w_prof`, `w_élève`, `w_syl`, `w_len` **par split**. Le gain est mesuré par validation croisée en 2 moitiés (réglé sur
une moitié, mesuré sur l'autre).

| N-best / beam | Réglage | val_general | val_bible | val_mix |
|---|---|---|---|---|
| 16 / 64 | poids actuels 1 / 0,5 | 12,46 % | 3,70 % | 9,64 % |
| 16 / 64 | meilleur sur toute la validation (optimiste) | 12,39 % | 3,56 % | 9,56 % |
| 16 / 64 | **validation croisée** | 12,48 % | 3,63 % | **9,63 %** |
| 32 / 128 | **validation croisée** | 12,47 % | 3,65 % | **9,63 %** |
| 16 / 64 | oracle (meilleure hypothèse du N-best) | 9,24 % | 2,25 % | 6,99 % |

- Le réglage fin des poids, le LM syllabes, le bonus de longueur et un N-best plus large ne gagnent rien de mesurable
  (0,01 point) : les poids choisis changent d'une moitié à l'autre, l'optimum est plat. On garde 1 / 0,5.
- L'oracle reste loin (6,6 à 7 %) : la bonne hypothèse est souvent dans le N-best, mais ces scores ne savent pas la
  trouver. Le gain viendra des modèles acoustiques (professeur #34, élève distillé #15, modèle final #12), pas du
  réglage du rescorage.
- **MBR** (hypothèse de risque minimal : distance en syllabes tonales, pondérée par la probabilité a posteriori des
  hypothèses, température réglée par split) : 9,64 % → **9,61 %** en validation croisée (T = 1 général, T = 5 Bible),
  rien avec un 32-best. Gain à la limite du bruit : non intégré, à retester avec le professeur #34.
- Après chaque nouveau professeur ou élève, relancer `tune_rescore.py` pour vérifier les poids (Yanis utilise 0,3 pour
  l'élève avec le professeur #34).

## Système livré avec le professeur #34 (augmentation)

`bash scripts/export/update_teacher.sh lokossayanis/fongbe-omni300m-aug omni300m_aug <CSV de validation>` : export
int8 355,2 Mo (décodage glouton identique sur 5 des 8 extraits de contrôle), élève et LM inchangés.

| Mesure | val_general | val_bible | val_mix |
|---|---|---|---|
| Validation complète, log-probs fp32, rescorage 1 / 0,5 | 12,15 % | 3,30 % | **9,30 %** |
| idem, poids réglés par split (validation croisée) | 12,18 % | 3,25 % | 9,31 % |
| 1 500 extraits, chaîne fp32 (professeur + élève) | 12,59 % | 3,09 % | 9,54 % |
| **1 500 extraits, chaîne int8 de `infer.py`** | 12,57 % | 3,05 % | **9,51 %** |

- L'int8 ne coûte rien (argmax du professeur identique au fp32 sur 99,2 % des trames). Les poids 1 / 0,5 restent bons.
- `check_offline.sh` sur 296 extraits de validation : hors ligne ✓, déterministe ✓, **387,3 Mo, RTF 0,228, RAM 0,87 Go**.
- Hypothèses proposées aussi par l'élève (`tune_rescore.py --student-beams`) : l'oracle passe de 6,60 % à 5,61 %, mais
  le choix ne suit pas (validation croisée 9,32 % contre 9,31 %). Non retenu.

## Système livré avec la moyenne des poids #34 et l'élève avg41-60

Professeur : moyenne uniforme des runs 1 et 2 du #34 (`model.safetensors` sha256 `e064dd29…`), exporté par
`export_omni.py` : int8 355,2 Mo, décodage glouton identique sur 6 des 8 extraits de contrôle. Élève : Zipformer
avg41-60 int8 (#15). LM reconstruits à l'identique (`build_corpus.py` puis `build_lm.py --orders 4`, KenLM `4cb443e`).
Poids du rescorage revérifiés avec `tune_rescore.py` : on garde 1 / 0,5.

| Mesure | val_general | val_bible | val_mix |
|---|---|---|---|
| Validation complète, log-probs fp32, rescorage 1 / 0,5 | 11,92 % | 3,22 % | **9,12 %** |
| idem, poids réglés par split (validation croisée) | 11,96 % | 3,18 % | 9,14 % |
| 1 500 extraits, chaîne fp32 (professeur + élève) | 12,42 % | 3,05 % | 9,41 % |
| **1 500 extraits, chaîne int8 de `infer.py`** | 12,54 % | 3,03 % | **9,48 %** |

- Gain de l'élève avg41-60 : 9,22 % → 9,12 % en fp32 (ancien élève, poids 0,7 / 0,3 de `submission_from_logprobs.py`).
- L'int8 coûte 0,07 point sur les 1 500 extraits (1 306 transcriptions identiques sur 1 500) ; l'export précédent en
  gagnait 0,03 : c'est l'ordre du bruit. Estimation pour la chaîne livrée sur toute la validation : ≈ 9,2 %.
- `check_offline.sh` sur 296 extraits de validation : hors ligne ✓, déterministe ✓, **387,3 Mo, RTF 0,216, RAM 0,875 Go**.
- Attention aux conventions de poids : `submission_from_logprobs.py --student-weight w` donne (1 − w) au professeur et
  w à l'élève ; `infer.py` (`decoder.rescore.weights`) et `tune_rescore.py` prennent deux poids indépendants. Le
  « 0,3 » de Yanis correspond à 0,7 / 0,3 ; le système livré utilise 1 / 0,5.
- Sur ce laptop (15 Go), l'export ONNX du 300M dépasse 4 Go de RAM : le lancer avec au moins 6,5 Go libres.

## Système livré à deux encodeurs (#19, 3/12)

`system/` = 300M avg12 int8 (convolution de positions en fp16) + w2v-BERT int8 sur la route générale + élève CR-CTC
int8 sur la route Bible, LM finaux (`data/lm_final`), routeur. Assemblé par :

```
python scripts/export/build_system.py --model-dir runs/system_val_avg12 --out system \
  --lm-general data/lm_final/models/general.words.4gram.bin --unigrams-general data/lm_final/general.unigrams.txt \
  --lm-bible data/lm_final/models/bible.words.4gram.bin --unigrams-bible data/lm_final/bible.unigrams.txt \
  --router configs/router.json --alpha 0.7 --beta 2 --alpha-bible 1.1 --beta-bible 3 --beam 64 \
  --student-dir runs/student-crctc/onnx --rescore-weights 1 0.5 --prune-history both \
  --w2vbert-dir runs/export_w2vbert --general-weights 0.75 0.75 --fp16-conv encode_positions
```

Seuls les LM et l'élève diffèrent du système mesuré sur la validation (`runs/system_val_2enc`, LM du train seul :
val_mix 8,77 % de bout en bout ; avec l'élève CR-CTC sur la route Bible : 8,76 %).

- `check_offline.sh system/config.json data/Test.csv 300` : hors ligne ✓, déterministe ✓, **982,9 Mo, RTF 0,378,
  RAM 1,36 Go** ; pire cas (20 extraits les plus longs du test, 15-16 s) : RAM 1,30 Go.
- Test complet (9 407 extraits, 5 processus d'un thread en parallèle) : RTF 0,45 par processus, 31 % des extraits
  routés Bible. Soumission hors git, transmise à Yanis.
- `check_offline.sh` doit être lancé depuis un shell : `unshare -rn` échoue dans une unité `systemd-run --user`.

## Limites et suite

- val_bible ne contient qu'un livre (JDG), absent du LM : si les versets du test viennent de livres présents dans le
  train, le LM Bible devrait apporter davantage, sans qu'on puisse le mesurer ici.
- LM de soumission : train + validation (`build_corpus.py --final`), mêmes réglages.
- Oracle 16-best : 7,15 % sur val_mix, contre 9,64 % après rescorage : il reste de la marge dans le choix de
  l'hypothèse (poids par split, LM syllabes dans le score).
