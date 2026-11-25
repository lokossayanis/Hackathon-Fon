# LM n-gram KenLM + beam search (issue #10)

## Corpus (`python scripts/lm/build_corpus.py`)

Texte `target` (normalisation de `syllabify.tonal_target`, celle du modèle acoustique), splits de `fongbe_asr.data` :
voix `val_general` et livre `val_bible` (JDG) **exclus**. Aucun texte externe.

| Corpus | Phrases | Mots (distincts) | Syllabes (distinctes) |
|---|---|---|---|
| général (fiable hors validation) | 47 927 | 849 494 (12 009) | 1 214 946 (1 734) |
| Bible (hors JDG) | 15 081 | 248 657 (3 462) | 355 000 (803) |

Recouvrement exact phrase de validation ↔ corpus : 0,2 % (`val_general`), 0 % (`val_bible`). Inventaire : 35 caractères
(espace, 29 lettres, 5 tons combinants) → un CTC caractères a 36 sorties.

## Perplexité (`python scripts/lm/build_lm.py`, binaire trie quantifié 8 bits)

| LM | Taille | ppl `val_general` | ppl `val_bible` |
|---|---|---|---|
| général, mots 3-gram | 2,0 Mo | 47,8 | 300,9 |
| général, mots 4-gram | 4,6 Mo | **42,7** | 288,0 |
| général, syllabes 5-gram | 6,2 Mo | **15,1** | 102,2 |
| général, syllabes 6-gram | 10,3 Mo | 14,8 | 100,7 |
| Bible, mots 4-gram | 1,5 Mo | 312,4 | **65,7** |
| Bible, syllabes 5-gram | 2,2 Mo | 94,6 | **23,4** |

(Perplexités de mots et de syllabes non comparables entre elles : unités différentes.) OOV mots : 0,7 % sur
`val_general` avec le LM général, 2,7 % sur `val_bible` avec le LM Bible.

**À retenir**
- **Taille négligeable** : < 11 Mo pour le plus gros, face aux ≈ 630 Mo de marge laissés par Omnilingual-300M.
- **Mots 4-gram, syllabes 5-gram** : au-delà, le gain est marginal.
- **Le LM Bible divise la perplexité par ~4 sur `val_bible`** (65,7 vs 288 en mots) : argument fort pour le routage
  du lecteur biblique (#16). Inversement, le LM Bible est mauvais sur le général : il faut bien router.

## Coût du beam search (`python scripts/lm/bench_decoder.py`, 1 cœur)

300 phrases de `val_general` (≈ 40 min), sorties CTC **simulées** (50 trames/s, 36 sorties), LM général mots 4-gram :

| Décodeur | Beam | RTF du décodage |
|---|---|---|
| glouton | — | < 0,0001 |
| flashlight-text (lexique) | 8 / 32 / 64 | 0,0006 / 0,0022 / 0,0041 |
| pyctcdecode | 8 / 32 / 64 | 0,0009 / 0,0012 / 0,0012 |

**Le décodage avec LM coûte < 0,5 % du budget RTF**, même en beam 64 : le budget ≤ 0,15 prévu est très large. On pourra
élargir le beam ou décoder avec deux LM (mots + syllabes) sans risque.

Les taux d'erreur de la simulation ne disent rien du gain réel du LM (bruit artificiel). Le gain se mesurera sur les
logits d'un vrai modèle fine-tuné (`val_general`, `val_bible`), avec réglage alpha / beta (#20).

Choix provisoire : **flashlight-text** (lexique, le plus rapide à beam faible, MIT) en principal, pyctcdecode en
comparaison (gère les mots hors lexique). À trancher sur vrais logits.
