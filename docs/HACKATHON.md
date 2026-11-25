# Fiche d'info — Frugal Tonal ASR for Fongbe (Zindi)

Référence rapide du challenge. Les règles complètes sont sur la page Zindi ; les fichiers des organisateurs sont dans
[`official/`](../official/) (non modifiés).

## Objectif

Transcrire de l'audio fongbe en texte **orthographié et entièrement tonalisé**. Le système complet, de l'audio au texte,
doit tourner **sur un seul thread CPU**. Organisé par le MTDI (Bénin), l'ASIN et l'IIDiA, projet *J'aime Ma Langue*
(financé par la Fondation Gates).

Prix : 2 500 $ / 1 500 $ / 1 000 $ + 5 000 points Zindi. Durée : 2 à 3 semaines.

## Données

| Fichier | Contenu | Extraits | Heures | Locuteurs |
|---|---|---|---|---|
| `Train_reliable.csv` | Tons relus et validés | 50 323 | 106,0 | 612 |
| ↳ dont `recommended_validation = 1` | Voix réservées à la validation (jamais vues, comme le test) | 2 396 | 5,3 | 14 |
| `Train_uncertain.csv` | Tons de qualité incertaine, protocoles p1 / p2 / p3 | 69 425 | 197,9 | 78 |
| `Train_religious.csv` | Bible, un seul lecteur, 9 livres (GEN → 1KI) | 16 275 | 39,9 | 1 |
| `Test.csv` | Audio seul | 9 407 | 21,8 | — |

- Audio : WAV mono 16 kHz 16 bits, 22 archives `audio_*.tar` (~2 Go chacune, 42,4 Go au total) sur le bucket public
  <https://storage.googleapis.com/fongbe/> (test 2,5 Go, fiable 12,3 Go, Bible 4,6 Go, incertain 22,9 Go).
  `python scripts/download_audio.py --parts test reliable` télécharge, vérifie et extrait dans `data/audio/...`.
- Test = **général** (6 382 extraits, 60 voix jamais vues) + **religieux** (3 025 extraits, même lecteur que le train,
  livres retirés : 1-2 Chroniques, 2 Rois, Proverbes, Sophonie, Aggée).
- Colonnes train : `id, audio_path, transcription, speaker_id, duration` + `recommended_validation` / `protocol` /
  `book, chapter`.

### Ce que disent les chiffres (`python scripts/data_stats.py`)

| Ton | Fiable | Incertain | Religieux |
|---|---|---|---|
| Sans marque | 53,3 % | 54,6 % | 51,6 % |
| Haut (´) | 36,8 % | 36,0 % | 39,3 % |
| Montant (ˇ) | 9,0 % | 7,6 % | 8,2 % |
| Bas (`) | 1,0 % | 1,8 % | 0,9 % |

- 3 755 syllabes tonales distinctes au total. Débit : 3,35 syll/s (fiable), 2,9 (incertain), 2,7 (Bible).
- Durées médianes : 7,0 s (fiable), 10,2 s (incertain, max 56 s), 8,7 s (Bible, max 104 s).
- Quasiment aucun texte de validation n'apparaît dans le train (0,08 %).

## Métrique

1. Le texte est normalisé (NFD, minuscules, ponctuation / chiffres / apostrophes d'élision supprimés).
2. `syllabify()` découpe en syllabes et écrit le ton en chiffre : `"Un nɔ́ ɖu nǔ"` → `un nɔ1 ɖu nu3`
   (1 haut, 2 bas, 3 montant, 4 descendant, 5 moyen, rien = sans marque).
3. WER sur ces syllabes. Selon la page Zindi, chaque extrait est pondéré par √(nombre de mots de la référence).

**À clarifier sur le forum :** pondération √ (page Zindi) vs WER standard (README). `official/score.py` donne encore
un autre score composite (0,7 × TSER + 0,3 × TER) qui ne sert qu'au diagnostic. Notre implémentation locale calcule les
deux variantes : `PYTHONPATH=src python -m fongbe_asr.metric --reference ref.csv --submission hyp.csv`.

**Échelle du leaderboard (constatée le 24/11)** : ce n'est pas un pourcentage. Un fichier vide obtient **26,60** et notre
baseline (16,5 % de WER local) **4,286**. Le score se comporte comme un **nombre moyen d'erreurs syllabiques par extrait**
(probablement pondéré par √n) : score ≈ 26,6 × WER. Plus bas = mieux. Conséquence : les extraits longs pèsent plus que
dans un WER normalisé par extrait. Repères : baseline officielle ≈ 5,8 ; objectif 6 % ≈ 1,6.

**Leaderboard public au 25/11** : environ 40 équipes sont entre 0,07 et 0,45, puis il y a un trou, puis le reste à partir
de 1,87 (nous : 2,68, 81ᵉ). 0,07 correspond à environ 0,3 % d'erreurs de syllabes, tons compris, sur des voix jamais
vues : ce n'est pas crédible pour un système conforme. C'est très probablement l'usage du corpus public ci-dessous (voir
Règles clés). Nos vrais concurrents sont le groupe à partir de 1,87 (meilleur : 1,875, soit ≈ 7 % de WER). Question posée
aux organisateurs sur le forum.

**La soumission doit être syllabifiée** : `python official/syllabify.py transcriptions.csv submission.csv`.

Baseline officielle (w2v-BERT 2.0, 18 h, Kaggle T4, 2 h 32) : ≈ 21 % (20,6 % val, 21,8 % public, 21,3 % privé).
Non frugale telle quelle.

## Contraintes de frugalité (éliminatoires pour les prix)

| Limite | Valeur |
|---|---|
| Taille sur disque | ≤ 1 000 Mo pour tous les poids (modèles pré-entraînés et LM inclus), après quantisation |
| Vitesse | RTF ≤ 1 sur tout le test, 1 thread CPU, chargement du modèle compris |
| Mémoire | ≤ 2 Go de pic de RAM |
| Environnement | hors ligne, sans GPU, sans appel réseau |

Vérification : `official/measure_frugality.py` sur une machine x86-64 récente, 1 thread, réseau coupé.
Commande attendue : `python infer.py --csv {csv} --root {root} --output {output}`.

L'entraînement est libre (GPU autorisés).

## Règles clés

- Équipes de 4 max ; aucun ajout de membre dans les 5 derniers jours.
- 5 soumissions / jour, 100 au total ; choisir 2 soumissions pour le classement privé.
- Public ≈ 20-30 % du test, privé ≈ 70-80 %, voix et livres différents entre les deux.
- Modèles pré-entraînés : ouverts à tous, déclarés, comptés dans la taille, **licence autorisant l'usage commercial**
  (exclut par ex. MMS de Meta, CC-BY-NC).
- Texte biblique : **uniquement** celui de `Train_religious.csv`. Aucune autre donnée du corpus J'aime Ma Langue.
- ⛔ **Corpus public `JaimeMaLangue/JML-fon-speech-v1` (Hugging Face, publié le 19/11/2026) : INTERDIT.** C'est un autre
  extrait du corpus J'aime Ma Langue (mêmes codes de voix `JML_S…`), avec des transcriptions tonales validées. Ne pas le
  télécharger, ne pas s'en servir pour entraîner, régler, filtrer ou décoder, même indirectement (LM, pseudo-labels,
  recherche de doublons). Sa licence (CC-BY-SA) n'y change rien : c'est le règlement du concours qui s'applique, et les
  ressources du top 10 sont vérifiées.
- Pas de correction manuelle des transcriptions ; filtrage et pondération automatiques autorisés.
- Pas d'AutoML. Outils open source uniquement, pas de service payant.
- Données **confidentielles** : pas de redistribution, pas de publication sans accord écrit, suppression en fin de
  challenge. Le repo doit rester **privé** ; données et audio hors de git.
- Aucun partage de code hors de l'équipe (sauf sur le forum public Zindi).
- Seeds fixées, résultats reproductibles.

## Livrables si top 10 (48 h pour répondre)

- Code d'inférence + poids, conteneur Docker ou script reproductible
- Liste des ressources externes et de leurs licences
- **Encodeur isolé** (utilisé pour l'analyse des tons dans le papier de synthèse)
- Le score recalculé doit être identique au leaderboard, sinon exclusion

## Liens

- Audio (bucket public) : https://storage.googleapis.com/fongbe/
- Dataset Hugging Face : https://huggingface.co/datasets/JaimeMaLangue/JML-Hackathon-fon-asr-data
- Projet : https://www.jaimemalangue.bj
- Plan d'attaque d'équipe (doc partagé) : https://claude.ai/artifact/SKtJvgFdjyC1pU3weSE4Tb
