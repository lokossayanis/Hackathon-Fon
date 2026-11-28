# Benchmark RTF 1 thread des modèles candidats (issue #5)

Mesures faites avec `official/measure_frugality.py` (1 cœur imposé par affinité, variables `*_NUM_THREADS=1`), chargement
du modèle compris. Inférence : [`scripts/bench/bench_infer.py`](../scripts/bench/bench_infer.py) (ONNX Runtime 1.32,
intra = inter = 1, arena off, sans torch, découpage > 25 s, CTC glouton). Reproduction :
`bash scripts/bench/run_all.sh 300`.

**Machine** : Intel Core i7-1255U (portable, cœur 0 = cœur P), **AVX-VNNI oui**, AVX-512 non, 15 Go de RAM.
**Audio** : 300 extraits synthétiques (38,3 min, médiane 6,8 s, max 27,8 s), durées calquées sur `Train_reliable`
([`make_bench_audio.py`](../scripts/bench/make_bench_audio.py)) ; « long » = 3 extraits de 25, 60 et 104 s.
Le contenu n'influe pas sur le coût d'un encodeur CTC.

## Résultats (int8 dynamique, MatMul seulement, convolutions en fp32)

| Modèle | Poids | Taille | RTF (300) | RTF (long) | Pic RAM | Verdict |
|---|---|---|---|---|---|---|
| Omnilingual CTC-300M | export sherpa-onnx (réels) | 365 Mo | **0,333** | 0,429 | 0,96 Go | ✅ conforme |
| XLS-R 300M | archi HF, poids aléatoires | 354 Mo | **0,198** | 0,275 | 1,20 Go | ✅ conforme |
| w2v-BERT 2.0, 6 couches / 24 | archi HF, poids aléatoires | 203 Mo | 0,119 | 0,234 | **2,11 Go** | ❌ RAM |
| w2v-BERT 2.0, 12 couches / 24 | archi HF, poids aléatoires | 405 Mo | 0,237 | 0,465 | **2,61 Go** | ❌ RAM |
| w2v-BERT 2.0 complet (24) | *extrapolé* | ≈ 810 Mo | ≈ 0,47 | ≈ 0,93 | ≈ 3,6 Go | ❌ RAM, RTF limite |
| Zipformer small CTC | sherpa-onnx (réels) | 63 Mo | **0,025** | 0,043 | 0,45 Go | ✅ conforme |
| FastConformer 110M CTC | sherpa-onnx Parakeet (réels) | 132 Mo | **0,030** | 0,038 | 0,45 Go | ✅ conforme |
| Omnilingual CTC-1B | sherpa-onnx | 1 032 Mo (int8) | — | — | — | ❌ tel quel ; voir « Omnilingual 1B » ci-dessous |

Projection sur le test complet (21,8 h) : Omnilingual-300M ≈ 7,3 h, XLS-R ≈ 4,3 h, FastConformer ≈ 0,7 h.

## Omnilingual 1B : faisable avec des réglages, sans marge (#7, 27/11)

`scripts/bench/bench_omni_scaling.py` : architecture `hf-audio/omniasr-ctc-1b-v2` (48 couches de 1 280) à poids
aléatoires, exportée avec 8 et 16 couches puis extrapolée à 48 (taille, RTF et RAM sont affines en nombre de couches).
Mêmes réglages d'ONNX Runtime qu'`infer.py`, 1 cœur. Contrôle : le 300M ainsi mesuré redonne la RTF (0,20 à 0,25) et la
taille (354 Mo) du système livré, et 0,95 Go de RAM pour le vrai professeur #34 sur un morceau de 25 s.

| 1B, 48 couches (extrapolé) | Taille | RTF | RAM (morceau 25 s) | RAM (morceau 15 s) |
|---|---|---|---|---|
| int8 (MatMul) | 1 016 Mo ❌ | 0,58 | 2,47 Go ❌ | — |
| int8 + convolution de positions en int8 | 976 Mo | 0,54 | 2,44 Go ❌ | — |
| **idem + `session.disable_prepacking`** | **976 Mo** | 0,65 (20 s) / **0,57** (15 s) | 1,56 Go | **1,36 Go** |
| int4 par blocs (MatMulNBits), pour comparaison | 661 Mo | **1,07** ❌ | — | — |

- **L'int4 est deux fois plus lent que l'int8** sur ce processeur : il ne sert qu'à gagner quelques Mo sur 1 ou 2 couches.
- La convolution de positions (13 M paramètres, en fp32 sinon) se quantifie sans coût de RAM ; les convolutions du
  front-end, si on les quantifie aussi, ralentissent beaucoup (RTF × 1,7 sur 8 couches).
- ONNX Runtime garde par défaut une copie pré-emballée des poids int8 : `disable_prepacking` retire environ
  0,7 × la taille des poids de la RAM (300M : 1,17 → 0,92 Go), pour 8 % de vitesse en moins.
- **Système complet estimé** (professeur 1B + élève + LM + routeur), morceaux de 15 s : RTF ≈ 0,6, RAM ≈ 1,6 Go,
  **taille ≈ 1 008 Mo : 8 Mo de trop**. Il faut retirer l'élève (≈ 982 Mo) ou passer 2 couches en int4 (≈ 993 Mo).
- À vérifier sur le vrai modèle fine-tuné : parité int8, et RAM/RTF avec `measure_frugality` (marges faibles).

## Ce qu'on en retient

1. **Omnilingual CTC-300M passe** (RTF 0,33, 365 Mo, < 1 Go de RAM) et l'export ONNX existe déjà (sherpa-onnx,
   Apache-2.0) : le risque « pas d'export documenté » de l'issue est levé. Marge restante pour le LM : ≈ 630 Mo.
2. **Il est 1,7× plus lent que XLS-R** à architecture comparable. Pistes : tête de 9 812 tokens (à remplacer par notre
   vocabulaire au fine-tuning), fusions d'attention absentes de l'export sherpa. À re-mesurer sur notre propre export
   fine-tuné.
3. **w2v-BERT 2.0 (baseline officielle) ne tient pas les 2 Go** dans l'implémentation HF : l'encodage de position
   `relative_key` matérialise un tenseur (T, T, d) par couche (T = 1 250 trames pour 25 s). Même à 6 couches on dépasse.
   Il faudrait réécrire ce calcul (distances bornées à [-64, 8] → 73 embeddings, calculables en (T, 73)) ou découper
   beaucoup plus court, et la RTF des extraits longs reste limite. **Déconseillé comme modèle livré** ; il peut rester
   professeur (l'entraînement est libre).
4. **Zipformer / FastConformer ~100M sont 10× sous le budget** : candidats naturels pour l'élève distillé (#15), avec
   beaucoup de marge pour un beam large et un LM.
5. Les extraits longs coûtent plus cher (attention quadratique) : garder le découpage ≤ 25 s.

## Limites de la mesure

- **Marge de sécurité** : la machine des organisateurs peut ne pas avoir VNNI ; l'int8 y serait jusqu'à ~2× plus lent.
  Avec ce facteur, Omnilingual-300M monterait vers 0,67 (au-dessus de la cible 0,6) et XLS-R vers 0,4.
- Décodage glouton seulement : le coût du beam search + LM (#10) s'ajoute.
- Portable : sensible à la chauffe et aux autres processus (sessions VS Code ouvertes pendant la mesure).
- Les poids aléatoires valent pour la vitesse, la taille et la RAM, pas pour la précision de la quantification.
