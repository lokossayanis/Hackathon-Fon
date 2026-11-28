# Après le plateau du 300M : où chercher les points restants (29/11)

**En bref.** Le 300M plafonne parce qu'on a épuisé ses leviers faciles, pas parce qu'il manque de taille. Le 1B l'a
montré (17,3 % contre 12,4 % à budget comparable, #45), et ni plus de steps, ni l'incertain, ni le décodage ne
rapportent encore. Ce qui a marché jusqu'ici, c'est la **régularisation** (augmentation #34 : −0,7 point en
glouton), puis les **modèles différents combinés** (élève en rescorage, moyenne des poids). On mise donc sur trois
paris à critère fixé d'avance : **CR-CTC** (régularisation plus forte, prouvée sur le mandarin à 150 h), un **2ᵉ
encodeur w2v-BERT 2.0** (meilleur que notre 300M sur le général à budget égal) et un **élève CR-CTC**.

## 1. Où sont les erreurs (meilleure chaîne, val_mix 9,12 %)

Analyse de `chain_avg12/val_preds.csv` sur `val_general` (12,1 %, 68 % du score) ; la Bible est déjà à 3,2 %.

| Type d'erreur (part du WER pondéré) | Points |
|---|---|
| Syllabe fausse (segment) | 4,0 |
| Bon segment, mauvais ton | 3,8 |
| Syllabe manquante | 2,3 |
| Syllabe en trop | 2,0 |

- L'erreur est **diffuse** : les 10 % d'extraits les pires ne font que 33 % de l'erreur. Il n'y a pas de poche
  facile à corriger.
- **Écart énorme entre voix** : de 3,9 % (JML_S531) à 22,8 % (JML_S057) et 20,6 % (JML_S125, la voix la plus
  pondérée). Le test a 60 voix jamais vues : c'est la **robustesse aux voix** qui compte.
- Les numéros de téléphone en français (« zéro six quarante… ») pèsent environ 0,7 point au maximum, avec des
  références incohérentes (tantôt écrits, tantôt omis) : ce n'est pas un levier.
- Une partie des insertions et suppressions vient de références incomplètes (phrases répétées, numéros omis). C'est
  irréductible, et le test a sans doute les mêmes.

## 2. Ce qui est déjà épuisé (mesuré, ne pas refaire)

| Piste | Résultat | Source |
|---|---|---|
| Plus gros modèle (1B, 3 000 steps) | 17,3 % glouton contre 12,4 % | #45 |
| Continuer le 300M (run 2) | −0,3 point pour 12 000 steps | #34 |
| Incertain (198 h), ré-étiquetage, tête sans tons | −0,08 point au mieux, abandonné | #9, #13, #14 |
| Texte de l'incertain dans le LM | pire (13,20 % contre 12,68 % sur le général) | #10 |
| Réglage du décodage, LM syllabes, longueur, N-best plus large | ±0,01 point | #20, #42 |
| MBR | −0,03 point, à la limite du bruit | #20 |
| 3 professeurs 300M en rescorage | −0,04 point | #42 |
| Distillation trame à trame vers l'élève | dégrade l'élève | #15 |

« Augmenter les caractéristiques » du 300M (taille, steps) ne paie donc plus. Ce qui reste, c'est mieux
régulariser et combiner des modèles qui se trompent différemment.

## 3. Les trois paris retenus

### A. CR-CTC sur le 300M (#58) : régulariser plus fort

CR-CTC (Yao et al., ICLR 2025, [arXiv 2410.05101](https://arxiv.org/abs/2410.05101)) passe chaque extrait deux fois
avec deux SpecAugment différents et ajoute une KL symétrique entre les deux distributions CTC par trame (cible
détachée, α = 0,2), avec un masquage temporel plus fort.

Gains publiés (Zipformer appris de zéro) :

| Corpus | CTC | CR-CTC | Gain relatif |
|---|---|---|---|
| LibriSpeech test-other, M | 6,02 % | 4,61 % | −23 % |
| **Aishell-1 test (mandarin, tonal, ≈ 150 h), S** | 5,26 % | 4,12 % | −22 % |
| Aishell-1 test, M | 4,80 % | 4,02 % | −16 % |
| GigaSpeech test, L | 11,16 % | 10,56 % | −5 % |

L'article montre aussi que le masquage plus fort, seul, dégrade le CTC : c'est la cohérence entre les deux vues
qui apporte le gain. Il n'existe **pas de résultat publié en fine-tuning d'un encodeur pré-entraîné** : c'est le
risque du pari. Mais c'est le prolongement direct de ce qui nous a le plus rapporté (l'augmentation).

- **Essai contrôlé** (`notebooks/kaggle_omni_crctc`) : même départ que le run 2 (run 1 du #34, glouton 11,64 %),
  même lr, même calcul (6 000 steps à 2 passes = 12 000 steps du run 2). Seule la perte change.
- **Critère** : glouton val_mix ≤ 11,04 % (au moins 0,3 point de mieux que le run 2). ≈ 5,5 h de T4.

### B. w2v-BERT 2.0 comme 2ᵉ encodeur (#59) : la piste qu'on avait sous-estimée

La baseline w2v-BERT (MIT) faisait **15,14 %** en glouton sur `val_general` après 7 000 steps sur le fiable seul,
sans augmentation. Le premier 300M faisait **15,95 %** après 18 000 steps avec la Bible. Sur le général, w2v-BERT
apprenait donc mieux. On l'avait écarté sur un argument de vitesse (estimée) et parce qu'Omnilingual a vu du fon.

- **Vitesse mesurée le 29/11** (int8 ONNX, 1 thread, ce laptop) : RTF **0,43** sur 7 s, 0,53 sur 15 s, 0,77 sur
  30 s (attention quadratique : découper les longs extraits). Le 300M fait 0,20. Taille : **586 Mo**.
- Usage 1 : **modèle principal** à la place du 300M s'il est meilleur seul (≈ 620 Mo avec élève et LM, RTF ≈ 0,5).
- Usage 2 : **partenaire de rescorage** du 300M (union des N-best + score CTC des deux modèles, déjà codé dans
  `fongbe_asr.rescore`). C'est la combinaison la plus diverse possible (Conformer pré-entraîné sur 4,5 M h contre
  wav2vec2 Omnilingual) : là où 3 professeurs 300M identiques n'ont rien donné, deux encodeurs différents ont une
  vraie chance. Coût : 941 Mo à deux (sous la limite de 1 000 Mo, sans l'élève), RTF ≈ 0,65 sur ce laptop. C'est
  serré, donc réservé à la 2ᵉ soumission finale (#22) si la machine de vérification le permet.
- **Essai** (`notebooks/kaggle_w2vbert_aug`) : reprise de la baseline, fiable + Bible, vitesse + SpecAugment,
  7 500 steps (≈ 9 h de T4). Tête CTC réordonnée sur notre vocabulaire de 36 symboles : les log-probs sortent
  directement au format de la chaîne de décodage.
- **Critère** : glouton val_general ≤ 14,3 % (0,3 point de mieux que le meilleur 300M, 14,62 %).

### C. Élève Zipformer en CR-CTC (#15, Raoul) : le cas exact de l'article

L'élève Zipformer-S (22 M, appris de zéro) fait 15,3 % en glouton sur le général, presque le niveau du professeur
(14,6 %). C'est **exactement** le cadre où CR-CTC est prouvé (Zipformer-S, ≈ 150 h, langue tonale : −22 % sur
Aishell-1). Un élève à 13-14 % deviendrait aussi bon que le professeur, et leur combinaison en rescorage gagnerait
davantage. Coût : aucun quota Kaggle (laptop), même temps de calcul que l'élève actuel (moitié du batch, moitié des
epochs, deux passes). Implémentation : environ 30 lignes dans `scripts/train_student.py` (`--cr-ctc`).

## 4. Ce qu'on peut en attendre

Estimation honnête, à confirmer par les critères : CR-CTC et w2v-BERT valent chacun 0,2 à 0,6 point de val_mix
s'ils passent leur critère, l'élève CR-CTC 0,1 à 0,3 point de plus en rescorage. Ensemble, on vise **8,3 à 8,7 %**
(Zindi ≈ 0,076 à 0,080), contre 9,1 % aujourd'hui. Le 1ᵉʳ public (0,0624) n'est pas forcément frugal : le
leaderboard public ne vérifie ni le RTF ni la taille, seul le top 10 final l'est.

## 5. À ne pas faire

- Pseudo-étiqueter le test pour s'entraîner dessus : rien dans le règlement ne l'autorise explicitement, et le top
  10 est vérifié. Pas sans réponse écrite des organisateurs.
- Relancer le 1B, l'incertain ou des réglages de décodage : déjà mesurés (tableau 2).

## 6. Calendrier

| Dates | Quoi |
|---|---|
| 29/11-1/12 | #58 CR-CTC 300M (5,5 h) et #59 w2v-BERT (9 h) sur Kaggle en parallèle ; élève CR-CTC en local (#15) |
| 2-5/12 | Chaîne complète (LM, rescorage) sur les gagnants, combinaison 300M + w2v-BERT, RTF mesuré |
| 6-10/12 | Modèles finaux avec les voix de validation (#12), avec la recette gagnante |
| 11-13/12 | Systèmes `infer.py`, frugalité, Docker, 2 soumissions finales (#22) |
