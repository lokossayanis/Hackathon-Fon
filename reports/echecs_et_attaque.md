# Où le système échoue, et ce qui peut encore rapporter (4/12)

**En bref.** On est à **0,077812** sur Zindi (système livré : 0,078186), le 1ᵉʳ est à 0,061. L'analyse des échecs montre
que l'erreur restante est d'abord une affaire de **voix jamais entendues**, pas de tons, d'enregistrement ou de décodage.
Cette semaine, toutes les attaques « légales » (sans toucher à l'audio du test) ont échoué à leur critère fixé d'avance,
dont l'adaptation extrait par extrait au moment de l'inférence. **Le seul levier mesuré qui reste est le pari A**
(s'adapter aux voix du test), qui dépend de l'accord écrit des organisateurs. Recommandation : préparer dès maintenant
le pari A complet sur les **deux** encodeurs (le w2v-BERT est fait : run 2c), pour pouvoir le soumettre le jour même où
l'accord arrive. Sans accord, on est sur un plateau autour de 0,078, et 0,061 n'est pas atteignable avec nos leviers.

## 1. Où sont les échecs

Système de référence : 300M + w2v-BERT (run 1), union des N-best + LM, poids 0,75/0,75. **11,26 % sur val_general**
(2 396 extraits, 14 voix). Scripts hors git : `outputs/analyse/`.

### Les voix d'abord

| Voix | Extraits | Erreur | Meilleure hypothèse disponible (oracle) |
|---|---|---|---|
| JML_S057 | 86 | **24,6 %** | 16,0 % |
| JML_S125 | 341 | **18,4 %** | 12,8 % |
| JML_S416 | 282 | **14,3 %** | 7,9 % |
| … 9 voix | | 6,2 – 12,4 % | |
| JML_S531 | 314 | **3,3 %** | 1,3 % |

- Un facteur 7 entre voix, **avec des enregistrements comparables**. Niveau, bruit, saturation et bande passante
  n'expliquent presque rien : corrélation de rang avec l'erreur de chaque extrait inférieure à 0,19.
- Un seul indice acoustique : la part d'énergie sous 150 Hz. L'erreur passe de 8 % à 14 % quand elle monte, et le
  général du test en a un peu plus que la validation (médiane −16,4 dB contre −19,8 dB). C'est probablement un effet de
  voix et de micro, pas une cause qu'un filtre corrigerait.
- **Conclusion : le modèle est calé sur les voix du train (598 voix) et ne s'ajuste pas aux voix nouvelles.** Le test a
  60 voix nouvelles, et le classement privé (70-80 % du test) porte sur d'autres voix que le public.

### Les types d'erreur (en syllabes)

| Type | Syllabes | Part |
|---|---|---|
| Mauvais ton, bonne syllabe | 2 445 | 25 % |
| Mauvaise syllabe | 2 093 | 21 % |
| Syllabe manquante | 1 505 | 15 % |
| Syllabe en trop | 1 333 | 14 % |

- **Tons** : surtout la confusion sans marque ↔ haut (922 et 913 cas), puis montant ↔ sans marque. C'est déjà documenté
  dans `reports/tons.md`, et les essais sur les tons n'ont rien donné.
- **Débit** : les locuteurs lents (moins de 2,7 syllabes/s) ont **6 % d'insertions**, les rapides (plus de
  4,2 syllabes/s) 3,7 % de suppressions. Les deux extrêmes coûtent 3 à 4 points de plus que le milieu.
- **Le w2v-BERT manque de trames sur la parole rapide**, mais c'est rare : 78 extraits ont plus de 0,7 symbole par trame
  (25 trames/s), avec 6,5 % de suppressions.

### Deux erreurs qui viennent des conventions de transcription, pas du modèle

1. **Nombres dits en français** (numéros de téléphone, heures). Si le texte d'origine les écrit en chiffres, la
   normalisation officielle les efface de la référence. S'il les écrit en lettres, ils restent. Le modèle, lui, entend le
   nombre et le transcrit.
   - Ces extraits pèsent **3,9 % de l'erreur du général**.
   - Une règle qui supprime les nombres les corrige quand le texte avait des chiffres (erreur 0,82 → 0,19), mais elle
     abîme autant d'extraits quand le texte avait des lettres. Gain net : −0,01 point.
   - Dans le train, les deux conventions sont à égalité (661 phrases en chiffres, 615 en lettres). **Irréductible.**
2. **Relectures** : certains locuteurs, surtout S057, relisent leur phrase deux ou trois fois, et la référence ne la
   contient qu'une fois.
   - Une règle « une seule copie des longues répétitions » donne **−0,10 point** sur le général (8 extraits mieux, 8 pire)
     et +0,04 point sur la Bible.
   - Gain petit, réglé sur peu de cas : à valider en validation croisée par voix avant usage.

## 2. Attaques testées cette semaine (toutes avec critère fixé d'avance)

| Attaque | Idée | Critère | Résultat |
|---|---|---|---|
| Run 2a du w2v-BERT (#63) | continuer l'entraînement | gain dans la combinaison | −0,75 point seul, **0** combiné |
| Moyenne des poids run 1 + 2a (#63) | moyenne des poids | ≤ 11,2 % combiné (validation croisée par voix) | **11,58 %** : échec |
| Élève CR-CTC (#15) | meilleur 3ᵉ modèle | ≤ 11,2 % sur le général | 11,34 % : échec (gardé sur la Bible, gratuit) |
| Reclassement appris des N-best (#62) | mieux choisir l'hypothèse | ≤ 11,19 % | 11,23 %, soit 0,03 point de mieux que les poids fixes : échec |
| Règle des nombres | convention de transcription | gain net | −0,01 point : irréductible |
| Règle des relectures | convention de transcription | — | −0,10 point, fragile |
| **Adaptation extrait par extrait (SUTA)** | s'ajuster à chaque voix au moment de l'inférence | ≥ 0,5 point sur 5 voix tenues à part, aucune voix pire de plus de 0,3 | **+0,06 point (pire), S057 +1,0 point** : échec |
| Pari A, simulation sur la validation (run 2b, #61) | s'adapter aux voix cibles avec leurs pseudo-transcriptions | ≥ 0,3 point combiné | **−0,26 point** : le seul gain mesuré, juste sous le seuil |

**Détail de l'adaptation extrait par extrait** (w2v-BERT du système, LayerNorm des 4 dernières couches, perte entropie
+ confusion entre classes, remise à zéro après chaque extrait, glouton, 40 extraits par voix) :
- **Réglage sur S125 :** de 26,46 % sans adaptation à 25,95 % au mieux (5 pas, lr 3e-4).
- **Sur les 5 autres voix :**
  - S416 −0,38 point, S514 −0,28, S123 −0,16 ;
  - mais **S057 +1,02 point** et S531 +0,12 ;
  - en moyenne +0,06 point.
- **Coût :** 3 à 8 fois une passe normale.

Elle aide un peu les voix moyennes et dégrade la pire. On l'abandonne.

## 3. Pourquoi le pari A est le seul levier restant

- Toutes les attaques qui ne voient pas les voix cibles plafonnent, qu'elles changent le modèle, la combinaison ou
  l'inférence.
- La seule qui a fait gagner la combinaison s'adapte **aux voix cibles avec leur audio** : le run 2b, −0,26 point sur le
  général en validation croisée par voix.
- C'est cohérent avec le diagnostic : l'erreur est une affaire de voix.

**Où on en est :**
- **w2v-BERT adapté au test (run 2c, Darel)** : fini, contrôles bons. Il ne dégrade pas les voix qu'il n'a pas vues :
  13,18 % en glouton, comme le 2a, et 11,34 % combiné. Le CSV est prêt, **à ne pas soumettre sans accord** :
  `outputs/combo/submission_pariA_2c.csv` (md5 `60943f56`). Il change 1 598 extraits du général et 1,9 % des syllabes.
- **300M adapté au test** : pas fait. Le 300M est l'autre moitié de la combinaison, et il a 50 trames/s, donc il n'est
  pas limité sur la parole rapide. L'adapter aussi devrait au moins doubler l'effet du 2c seul.

## 4. Recommandation

| | Quoi | Qui | Coût | Condition |
|---|---|---|---|---|
| **1** | **Notebook « 300M + pseudo-transcriptions du test »** : la recette du run 2 du 300M (continuation de la moyenne aug1+aug2), avec `pseudo_test_general.csv` (déjà sur `fongbe-extra`) | Yanis (notebook), Darel (run, environ 13 h de quota restant) | environ 6-8 h de T4 | **Préparer maintenant, lancer dès l'accord écrit**, au plus tard le 11/12 au matin |
| 2 | Si l'accord arrive : soumettre le 2c seul, puis le 2c + 300M adapté | Yanis | 2 soumissions | accord écrit |
| 3 | Règle des relectures en validation croisée par voix | Yanis (CPU) | 1 h | ≥ 0,1 point sur le général, Bible inchangée |
| 4 | Soumissions finales (#22) | Yanis | — | voir ci-dessous |

**À ne plus faire :** autres variantes du w2v-BERT sur le seul train, reclassement ou combinaison, adaptation extrait
par extrait, données incertaines (196 h mais seulement 78 voix, déjà testées sans gain : #9, #13, #14).

## 5. Chiffrage honnête

| Scénario | Zindi attendu |
|---|---|
| Sans accord (plateau actuel) | **≈ 0,078** (0,077812 en fp32, 0,078186 pour le système livré) |
| Accord, w2v-BERT adapté seul (2c) | ≈ 0,076-0,077 : la simulation donne −2 % relatif sur le général |
| Accord, les deux encodeurs adaptés | ≈ 0,074-0,076 |

0,061 demanderait −22 %. Aucun levier mesuré n'en approche. Le classement public ne couvre que 20 à 30 % du test, avec
d'autres voix que le privé : l'écart réel au privé peut être différent, dans un sens comme dans l'autre. Pour les
2 soumissions finales, il faut donc des systèmes **robustes** :
- **sans accord :** le 0,077812 (fp32) et le système livré (0,078186), puisque c'est celui-ci qui serait vérifié ;
- **avec accord :** le meilleur pari A, et le système livré.
