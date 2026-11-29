# Plan vers 0,06 (29/11 → 13/12)

**En bref.** On est à **0,0779** sur Zindi (300M + w2v-BERT, #59), et viser 0,06 veut dire −23 %. Les leviers sûrs
(2ᵉ run du w2v-BERT, routage) mènent vers **0,072-0,075** (mis à jour le 29/11 au soir : le pari B a échoué). Pour descendre vers
0,06, il faut en plus **adapter les modèles aux 60 voix du test** par auto-apprentissage sur l'audio du test (pari A).
Ce pari doit être **autorisé par écrit** par les organisateurs, puis **validé par une simulation** sur la validation.
Le reste du plan tient même si A tombe.

## 1. Ce que disent les mesures du 29/11

| Constat | Chiffre | Conséquence |
|---|---|---|
| La combinaison 300M + w2v-BERT gagne sur les voix difficiles | 10 voix de validation sur 14 améliorées, 1 dégradée ; 92 % du gain vient des 10 pires voix | L'erreur restante est surtout une question de **voix jamais entendues** |
| Le gain tient quand on règle les poids sans la voix testée | général 12,00 % → 11,47 % (validation croisée par voix, 14 plis) | Le 0,0779 n'est pas un coup de chance |
| Le choix entre les hypothèses est le maillon faible | la meilleure hypothèse proposée par les deux modèles ferait 6,84 % sur le général, on en choisit une à 11,26 % ; modèles d'accord (34 % des extraits) : 5,4 %, sinon 13,9 % | Mieux combiner peut rapporter sans GPU |
| Le w2v-BERT apprenait encore | perte 0,266 → 0,246 sur les 2 000 derniers steps | Un 2ᵉ run + moyenne des poids (recette qui a rapporté 0,4 point au 300M) |
| Le budget est presque plein | ≈ 975-985 Mo (limite 1 000), RTF estimé ≈ 0,65 | Pas de 3ᵉ gros modèle |
| Aucun meilleur encodeur utilisable | XEUS : CC-BY-NC-SA (interdit) ; OWSM-CTC 1B : trop gros ; Parakeet v3 : langues européennes ; Omnilingual 1B : écarté au #45 | On améliore les deux modèles qu'on a |
| Réentraîner avec la validation (#12) rapporte peu | validation = 5,3 h et 14 voix, contre 138 h et 599 voix dans le train (+4 % d'heures, +2 % de voix) | On abandonne le réentraînement complet ; voir le pari A pour l'usage final |

Le test compte **21,8 h et 60 voix**, la validation 5,3 h et 14 voix : environ 22 minutes par voix dans les deux cas. La
validation est donc une bonne simulation du test pour l'adaptation aux voix.

## 2. Les paris

Chaque pari a son critère, fixé avant de lancer quoi que ce soit.

| Pari | Quoi | Qui | Coût | Critère fixé d'avance | Gain relatif attendu |
|---|---|---|---|---|---|
| **A** | Auto-apprentissage sur l'audio du test : l'ensemble transcrit le test, on garde les extraits sûrs, on réentraîne les deux encodeurs dessus | Yanis (question aux organisateurs, run 2b), puis tout le monde (runs finaux) | simulation 9 h de T4, runs finaux ≈ 15 h | **autorisation écrite** ET simulation : 2b ≤ 2a − 0,5 point en glouton sur le général | 5-15 % |
| **B** | Mieux combiner les modèles : vote syllabe par syllabe entre les modèles (ROVER), reclassement appris des N-best, MBR sur l'union | Yanis (CPU) | 0 GPU | ≥ 0,15 point de val_mix en validation croisée par voix, ≤ +0,05 de RTF | **échoué (29/11)** : −0,02 point au mieux |
| **C** | w2v-BERT : 2ᵉ run (continuation, seed 45, lr 2e-5, 7 000 steps, exclusions #57) + moyenne des poids | Yanis (run 2a), Charly (moyenne + log-probs) | 9 h de T4 | moyenne ≤ 13,6 % en glouton sur le général ET combinaison ≤ 11,2 % sur le général (validation croisée par voix) | 3-5 % |
| **D** | Routage : Bible → 300M + élève, général → 300M + w2v-BERT ; poids du LM réglés pour les hypothèses du w2v-BERT | Yanis (CPU) | 0 GPU | Bible ≤ 3,25 %, général inchangé ou mieux | ≈ 1 % |
| **S** | Système livré à deux encodeurs : export int8 du w2v-BERT, entrées audio en NumPy, routage, `infer.py`, mesures | Raoul (#19) | CPU | ≤ 985 Mo, RTF ≤ 0,8 sur un laptop, RAM ≤ 1,8 Go (marge pour la machine de vérification) | condition de tout le reste |

### A. Auto-apprentissage sur l'audio du test

L'erreur restante vient surtout des voix jamais entendues, et le test en a 60. Apprendre sur l'audio de ces voix, avec
nos propres transcriptions, c'est l'adaptation la plus directe possible. Le pari ne change ni la taille ni la vitesse
du système : seuls les poids changent.

1. **Question aux organisateurs (aujourd'hui).** Le règlement ne dit rien là-dessus, et le top 10 est vérifié. Sans
   réponse écrite favorable, on ne l'applique pas au test. On pose la question en privé à Zindi si c'est possible, sinon
   sur le forum (attention : le forum public donne l'idée aux autres équipes).
2. **Simulation sur la validation (en attendant la réponse).** Nos deux modèles n'ont jamais vu la validation. On la
   transcrit avec l'ensemble (300M + w2v-BERT + LM, 11,3 % sur le général) et on garde environ 70 % des extraits, les
   plus sûrs. On réentraîne ensuite le w2v-BERT depuis le run 1, sur le train + ces pseudo-transcriptions, en les
   répétant 3 fois pour retrouver la proportion du test (≈ 15 h de général). C'est le **run 2b**. On compare au
   **run 2a** (même départ et même seed, sans pseudo-transcriptions). Les vraies transcriptions de validation ne servent
   qu'à la mesure.
3. **Si l'autorisation arrive et que la simulation passe :** on transcrit le test avec le meilleur ensemble, puis on
   fait les runs finaux des deux encodeurs (w2v-BERT ≈ 9 h, 300M ≈ 6 h).

Fichiers de pseudo-transcriptions : données du concours, **jamais dans git**, dataset Kaggle privé seulement.

### B. Mieux combiner (CPU, sans quota)

Sur le général, la meilleure hypothèse disponible ferait 6,84 %, et on en choisit une à 11,26 %.

- **Vote syllabe par syllabe (ROVER) entre les meilleures sorties des 3 modèles** (300M, w2v-BERT, élève), pondéré par
  la confiance CTC de chacun. Ce vote peut fabriquer une phrase qu'aucun modèle n'a proposée telle quelle.
- **Reclassement appris** des hypothèses de l'union : en plus des scores actuels, le rang de l'hypothèse dans chaque
  liste, l'accord avec la meilleure sortie de l'autre modèle et les mots hors vocabulaire.
- **MBR sur l'union** : avec un seul modèle il donnait −0,03 point, mais l'union est beaucoup plus diverse.

Tout est mesuré en validation croisée par voix (14 plis), pour ne pas se régler sur 14 voix.

**Résultat (29/11) : critère non atteint, pari abandonné.**

| Méthode | Général | Bible | val_mix |
|---|---|---|---|
| Score linéaire (référence) | 11,49 % | 3,31 % | 8,86 % |
| MBR sur l'union | 11,49 % | 3,25 % | 8,84 % |
| Consensus syllabe par syllabe | 11,48 % | 3,25 % | 8,84 % |
| Reclassement appris | 11,52 % | 3,21 % | 8,85 % |

Les probabilités tirées des scores sont trop concentrées sur une seule hypothèse : le MBR et le vote retombent sur le
même choix que le score linéaire. Les indices disponibles (rangs, distances entre modèles) ne permettent pas de
reconnaître la bonne hypothèse quand les deux modèles divergent. Seul le routage reste (Bible → 300M + élève,
3,20 %) : val_mix ≈ 8,82 %.

### C. 2ᵉ run du w2v-BERT + moyenne des poids

Même recette que pour le 300M (run 2 −0,3 point, moyenne −0,09 de plus). Le run 2a sert aussi de témoin au pari A.
Moyenne testée : {1, 2a}. Le run 2b a vu l'audio de la validation : une moyenne qui le contient ne se mesure pas honnêtement sur la validation, on ne la retient donc pas.

### S. Système livré (porte d'entrée de tout le reste)

| Si on dépasse… | Parade |
|---|---|
| 2 Go de RAM | Inférence en deux passes : tout le test passe par un modèle, on décharge, puis l'autre |
| 1 000 Mo | On retire l'élève (≈ 941 Mo) ; le vote du pari B se fait alors à 2 modèles |
| RTF 1 | Découpage des extraits longs (> 15 s), w2v-BERT seulement sur le général (routage D) ; en dernier recours, on retire les couches du haut du w2v-BERT |

## 3. Chiffrage honnête

| Scénario | Paris | Zindi attendu |
|---|---|---|
| Sans A | C + D | **0,072-0,075** |
| Avec A (autorisé et validé) | A + C + D | **0,061-0,069**, centre ≈ 0,065 |

Ce sont des estimations à confirmer par les critères. Le public ne compte que 20 à 30 % du test, avec des voix
différentes du privé : ±0,003 de bruit d'une soumission à l'autre.

## 4. Ce qu'on arrête

- **Réentraînement complet avec la validation (#12 tel que prévu)** : +4 % de données pour ≈ 30 h de GPU, et on perdrait
  notre seule mesure.
- **Élève en CR-CTC (#15)** : le CR-CTC a échoué sur le 300M (#58), et l'élève ne sert plus que sur la Bible
  (≈ 0,03 point).
- Incertain (78 voix, dont 2 qui font un quart des extraits), 1B, 3ᵉ gros modèle, réglages de décodage déjà mesurés.

## 5. Calendrier

| Dates | Quoi | Qui |
|---|---|---|
| 29-30/11 | Question aux organisateurs ; pseudo-transcriptions de la validation ; notebooks 2a et 2b ; lancement des deux runs | Yanis (forum, run 2a), Darel (run 2b) |
| 30/11-2/12 | Paris B et D sur la validation | Yanis (CPU) |
| 30/11-3/12 | Export du w2v-BERT, `infer.py` à deux encodeurs, mesures | Raoul |
| 1-2/12 | Moyennes des poids et log-probs ; critères C et A ; soumission Zindi | Charly, Yanis |
| 3/12 | **Décision A** (réponse des organisateurs + simulation) | Équipe |
| 3-6/12 | Si A est validé : transcription du test, runs finaux w2v-BERT et 300M. Sinon : 3ᵉ run du w2v-BERT si C a bien payé | Yanis, Darel, Charly |
| 6-9/12 | Poids finaux dans le système, frugalité mesurée, vote B dans `infer.py` | Raoul, Yanis |
| 10-13/12 | Docker, vérifications, 2 soumissions finales (#22) | Équipe |

## 6. Soumissions finales (#22)

1. **La meilleure** : deux encodeurs + routage + vote B, avec A s'il est autorisé.
2. **Le filet de sécurité** : le système actuel 300M + élève (387 Mo, RTF 0,22), au cas où la machine de vérification
   serait plus lente que nos laptops.

À vérifier dans le règlement : que se passe-t-il si la soumission choisie échoue au contrôle de frugalité ?
