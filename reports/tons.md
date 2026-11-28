# Les tons dans notre système

Partie « tons » du rapport du top 10 (#21). Tous les chiffres viennent de nos validations, et non du test : val_general
(14 voix jamais vues, 5,3 h) et val_bible (livre des Juges, 2,8 h). Sauf mention contraire, il s'agit du décodage
glouton du professeur Omnilingual CTC-300M fine-tuné (run 2 de #34, ou `relabel2`, à 0,08 point de lui).
Issues de référence : #8, #9, #13, #14, #17.

## 1. Comment le système représente les tons

- **Unités de sortie** : caractères Unicode NFD. Chaque ton est un **diacritique combinant**, émis comme un symbole
  CTC à part (́ haut, ̀ bas, ̌ montant, ̂ descendant, ̄ moyen). La tête CTC a 36 sorties : blank, espace, 29 lettres,
  5 tons. Elle est initialisée depuis les lignes correspondantes de la tête pré-entraînée d'Omnilingual, qui
  contient déjà le fon (`fongbe_asr.omni.shrink_ctc_head`).
- Pas de modèle de hauteur (F0) explicite, pas de tête auxiliaire : l'encodeur apprend le ton directement de l'audio.
- Décodage : LM KenLM 4-gram de **mots tonals**, puis rescorage par un élève Zipformer. Un mot fon étant court et
  souvent monosyllabique, un n-gram de mots tonals est proche d'un n-gram de syllabes tonales, l'unité de la métrique.

## 2. Où sont les erreurs

**Part des tons dans l'erreur** (TSER = SER segmental + coût des tons, `fongbe_asr.tone_analysis`) :

| Validation | TSER | dont segments | dont tons | TER conditionnel |
|---|---|---|---|---|
| val_general | 14,7 % | 10,1 | 4,6 (**31 %**) | 5,2 % |
| val_bible | 4,2 % | 2,1 | 2,0 (**49 %**) | 2,1 % |

Sur des voix nouvelles, l'essentiel de l'erreur vient des segments, pas des tons.

**Matrice de confusion des tons** (val_general, rappel par ton de référence) :

| Ton de réf. | Part des syllabes | Rappel | Principale confusion |
|---|---|---|---|
| sans marque | 53 % | 95,8 % | → haut 3,4 % |
| haut | 37 % | 94,1 % | → sans marque 5,2 % |
| montant | 9 % | 92,9 % | → sans marque 4,0 % |
| bas | 1 % | **85,4 %** | → sans marque **9,5 %** |

- Les erreurs de ton sont des tons **oubliés** (45 %) ou **ajoutés** (45 %), rarement des tons confondus entre eux
  (10 %). Le modèle hésite surtout entre « marqué » et « non marqué », pas entre deux tons.
- Le ton bas est le point faible, mais il ne concerne que 1 % des syllabes.
- Sur la Bible (une seule voix, vue à l'entraînement par d'autres livres), tous les rappels dépassent 95 %.

**Effet du décodage** (run 2) : la chaîne LM + rescorage fait passer le TER conditionnel de val_general de 5,29 à
**4,55 %**, et le SER sans tons de 10,06 à 8,17 %. Le LM corrige donc à la fois les tons et les segments.

**Les voix difficiles ne le sont pas à cause des tons** (#8) : les deux voix qui tirent la moyenne (S125, S057,
25 à 27 % de TSER) ont un TER normal (5,7 et 7,1 %). Leur écart vient des segments. S125 a une intonation très plate
(écart-type de F0 de 1,7 demi-ton contre 3 à 7 pour les autres voix), sans que ses tons soient plus mal reconnus.

## 3. Ce que nous avons essayé avec les tons incertains

Le train contient 198 h dont les tons sont marqués « incertains ». Nous les avons testés en A/B local (300M,
20 h de fiable, 6 000 steps, seed 42, `experiments/ab9_incertain.md`) puis à pleine échelle sur Kaggle.

| Variante (local, 6 000 steps) | TER gén. | SER gén. | val_mix |
|---|---|---|---|
| A : fiable seul | **7,96** | **14,38** | **21,43** |
| B : + incertain, tons d'origine | 8,64 | 15,58 | 22,74 |
| E : + incertain, tons ré-étiquetés par le professeur | 8,47 | 15,61 | 22,37 |
| E-20 : idem, incertain tiré à 20 % de l'audio par époque | 8,21 | 14,69 | 21,65 |
| D-20 : deux têtes CTC, la seconde sans tons (#14) | 8,49 | 14,58 | 21,92 |

- **Les tons d'origine de l'incertain polluent** : B est moins bon que A en TER.
- **Ré-étiquetage automatique** (#13, `fongbe_asr.relabel`) : les lettres de l'incertain sont gardées, et le
  professeur choisit seulement le ton de chaque voyelle par un Viterbi CTC. Il change en médiane 16,7 % des tons. Sa
  perte CTC par symbole sur ces cibles passe de 0,54 à 0,33. À données égales, ces tons battent ceux d'origine
  (E contre B).
- **Mais rien ne bat le fiable seul** : à pleine échelle, ajouter l'incertain ré-étiqueté au run 2 améliore le TER
  de 0,13 point mais le val_mix de seulement 0,08 point (11,26 contre 11,34 %), sous le seuil fixé d'avance
  (0,2 point). Nous l'avons abandonné, ainsi que la tête auxiliaire sans tons.
- Le coût de l'incertain passe par les segments et par la place qu'il prend dans les batchs, pas seulement par
  ses tons.

**Conventions de notation** (`scripts/tone_conventions.py`) : la Bible a la même distribution de tons que le fiable
(sans marque 51,6 contre 53,3 %, haut 39,3 contre 36,8 %, montant 8,2 contre 9,0 %, bas 0,9 contre 1,0 %), mais
quelques mots très fréquents y sont notés autrement (`é`/`e`, `mǐ`/`mi`, `vǐ`/`ví`). L'accord lexical avec le fiable
sur les mots fréquents est de 77,7 %, contre 83,6 % de cohérence interne du fiable ; l'incertain est à 75-76 %.

## 4. Pistes non retenues

- **F0 explicite** (#17) : pas essayée. Les encodeurs auto-supervisés encodent déjà le ton (section 5), la F0 n'aurait
  servi qu'à l'élève, qui ne compte que dans le rescorage.
- **Autres unités de sortie** (syllabes tonales, base + chiffre de ton, #8) : outils prêts (`fongbe_asr.units`) mais
  A/B non fait, faute de temps. Nous gardons les caractères NFD.

## 5. Le ton dans l'encodeur (sondage par couche)

`scripts/tone_probe.py`, sur val_general : 23 586 syllabes (sans marque 10 390, haut 6 944, montant 5 636, bas 616 ;
les syllabes sans marque et hautes sont sous-échantillonnées à 30 %).
- **Représentation d'une syllabe** : états cachés de chaque niveau (sortie du front-end = niveau 0, puis les
  24 couches), moyennés sur une fenêtre fixe de 100 ms (5 trames) centrée sur sa voyelle. La voyelle est localisée
  par alignement forcé CTC de la référence. La fenêtre est la même pour tous les tons, pour que la sonde ne puisse
  pas lire la longueur du segment.
- **Sonde** : régression logistique à 4 classes, classes pondérées.
- **Validation** : croisée à 2 plis **par voix** (7 voix pour l'entraînement, 7 autres pour le test).
- **Mesure** : exactitude équilibrée, c'est-à-dire la moyenne des rappels des 4 tons. Le hasard vaut 25 %.

| Niveau | 0 | 3 | 6 | 9 | 12 | 15 | 18 | 21 | 24 |
|---|---|---|---|---|---|---|---|---|---|
| Omnilingual pré-entraîné | 46,6 | 57,2 | 65,9 | 73,4 | 75,0 | 75,5 | **76,2** | 75,5 | 74,3 |
| Notre encodeur fine-tuné | 45,7 | 57,3 | 66,6 | 76,5 | 81,2 | 85,6 | 88,3 | 89,8 | **90,3** |

(Tous les niveaux : `experiments/tone_probe/tone_probe.md` ; rappels par ton : `tone_probe.json`. Encodeur fine-tuné = `relabel2`, alignement sur ses log-probs.)

- **Le ton est déjà linéairement lisible dans l'encodeur pré-entraîné** : 76 % d'exactitude équilibrée sur des voix
  jamais vues. Le pic se situe aux couches 12-18, puis on observe un léger recul vers la sortie. Omnilingual a vu
  du fon tonal pendant son entraînement supervisé, ce qui est cohérent avec ce résultat. C'est aussi ce qui
  justifie de ne pas ajouter de F0 explicite.
- **Le fine-tuning ne touche presque pas aux couches basses** (niveaux 0 à 6 identiques à 1 point près). Il
  concentre et renforce le ton dans les couches hautes, où l'exactitude monte de façon régulière jusqu'à **90 %**
  à la dernière couche, celle que lit la tête CTC.
- À la dernière couche, les rappels sont équilibrés : sans marque 90,4 %, haut 91,6 %, montant 92,1 %, bas 87,3 %.
  Le ton bas reste le moins bien séparé, comme dans les erreurs du décodage (section 2).
- **Limites** :
  - l'alignement vient du modèle fine-tuné ;
  - la sonde est linéaire ;
  - le ton bas ne compte que 616 syllabes ;
  - une fenêtre de 100 ms contient aussi du contexte (consonne, syllabes voisines). La sonde mesure donc une
    information de ton disponible localement, pas une représentation « pure » du ton.

**Encodeur isolé livré** : `scripts/export/export_encoder.py` exporte l'encodeur du système (`OmniASRAudioModel`,
sans la tête CTC) au format Hugging Face, avec un README d'utilisation et les sommes SHA-256. Les 25 états cachés de
l'encodeur rechargé seul sont identiques à ceux du modèle complet (parité vérifiée sur des extraits réels, écart
nul en float32).
