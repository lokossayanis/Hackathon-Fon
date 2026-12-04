# Registre des licences et ressources externes (issue #11)

**Règle du concours** : tout modèle pré-entraîné doit être ouvert, déclaré, compté dans les 1 000 Mo et sous une
licence **autorisant l'usage commercial**. Aucun texte externe pour le LM (texte biblique : `Train_religious.csv`
uniquement), aucune autre donnée du corpus J'aime Ma Langue, outils open source uniquement. Livrable obligatoire si
top 10.

**Règle d'équipe** : toute nouvelle ressource est ajoutée ici **avant** usage, avec son statut. En cas de doute sur une
licence : statut ❓ et on ne l'utilise pas tant que ce n'est pas tranché.

Statuts : ✅ autorisé · ❌ interdit · ❓ à vérifier. Licences vérifiées le 2026-11-24 (API Hugging Face `cardData.license`,
PyPI, GitHub).

## Système livré : inventaire (au 2026-12-03)

Tout ce que contient `system/` (`build_system.py`, #19) et ce dont il vient :

| Fichier | Contenu | Origine | Licence |
|---|---|---|---|
| `model.int8.onnx` | Professeur : moyenne des poids de deux fine-tunings Omnilingual CTC-300M avec augmentation (#34, runs 1 et 2), export int8 | Poids de départ [hf-audio/omniasr-ctc-300m-v2](https://huggingface.co/hf-audio/omniasr-ctc-300m-v2), fine-tuning sur les données du concours | Apache-2.0 (modèle de départ) |
| `w2vbert.int8.onnx` | 2ᵉ encodeur (route générale) : w2v-BERT 2.0 fine-tuné avec augmentation (#59), export int8 `export_w2vbert.py` (#19) | Poids de départ [facebook/w2v-bert-2.0](https://huggingface.co/facebook/w2v-bert-2.0), fine-tuning sur les données du concours | MIT (modèle de départ) |
| `student.int8.onnx`, `student_tokens.txt` | Élève Zipformer2 small CTC (#15), entraîné avec CR-CTC, moyenne des epochs 21-30, export int8 (route Bible) | Entraîné **de zéro** sur les données du concours (aucun poids externe) ; code d'architecture icefall | Code Apache-2.0 (icefall) |
| `lm_general.bin`, `lm_bible.bin`, `unigrams_*.txt` | LM KenLM 4-grammes mots (#10, #16) | Texte des CSV du concours uniquement (Bible : `Train_religious.csv`) | Données du concours (CC-BY-SA-4.0 + règlement) |
| `router.json` | Détecteur du lecteur biblique (#16) | Appris sur les données du concours | idem |
| `vocab.json`, `config.json` | Vocabulaire CTC, réglages | Nos fichiers | — |

L'image Docker part de `python:3.12-slim` (digest figé dans `docker/Dockerfile`) : Python sous licence PSF-2.0, paquets
Debian sous leurs licences libres respectives.

## Modèles pré-entraînés

| Ressource | Version / lien | Licence | Commercial | Usage chez nous | Statut |
|---|---|---|---|---|---|
| Omnilingual ASR CTC-300M | [facebook/omniASR-CTC-300M](https://huggingface.co/facebook/omniASR-CTC-300M) | Apache-2.0 | Oui | Candidat principal (#7) | ✅ |
| Omnilingual ASR CTC-300M / 1B, portage Transformers | [hf-audio/omniasr-ctc-300m-v2](https://huggingface.co/hf-audio/omniasr-ctc-300m-v2), [-1b-v2](https://huggingface.co/hf-audio/omniasr-ctc-1b-v2) (`OmniASRForCTC`, transformers ≥ 5.21) | Apache-2.0 | Oui | **Point de départ réel du fine-tuning** (#7, #9) et de l'export ONNX (#19) | ✅ |
| Omnilingual CTC-300M, export ONNX int8 | [csukuangfj/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12](https://huggingface.co/csukuangfj/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12) | Apache-2.0 (fichier LICENSE du dépôt) | Oui | Benchmark RTF (#5) | ✅ |
| Omnilingual ASR CTC-1B | [facebook/omniASR-CTC-1B](https://huggingface.co/facebook/omniASR-CTC-1B) | Apache-2.0 | Oui | Professeur possible (1 032 Mo en int8 : non livrable) | ✅ |
| w2v-BERT 2.0 | [facebook/w2v-bert-2.0](https://huggingface.co/facebook/w2v-bert-2.0) | MIT | Oui | Baseline officielle, professeur (#6), 2ᵉ encodeur (#59) | ✅ |
| w2v-BERT 2.0, export ONNX int8 | [Xenova/w2v-bert-2.0](https://huggingface.co/Xenova/w2v-bert-2.0) (`onnx/model_quantized.onnx`) | Non déclarée sur le dépôt (export du modèle MIT ci-dessus) | ❓ | **Mesure de vitesse seulement** (29/11, #59 : RTF 0,43 sur 7 s, 1 thread). Jamais livré, jamais utilisé pour entraîner : le système exportera nos propres poids avec `export_*.py` | ❓ hors benchmark |
| XLS-R 300M | [facebook/wav2vec2-xls-r-300m](https://huggingface.co/facebook/wav2vec2-xls-r-300m) | Apache-2.0 | Oui | Plan de secours, benchmark (#5) | ✅ |
| Parakeet TDT-CTC 110M (FastConformer) | [nvidia/parakeet-tdt_ctc-110m](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m), export sherpa-onnx int8 | CC-BY-4.0 (attribution obligatoire) | Oui | Benchmark (#5), init. élève possible (#15) | ✅ |
| Zipformer small CTC | [csukuangfj/sherpa-onnx-zipformer-ctc-small-zh-int8-2025-07-16](https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-ctc-small-zh-int8-2025-07-16) | Apache-2.0 | Oui | Benchmark (#5) | ✅ |

### Interdits (licence non commerciale) — ne jamais utiliser, même comme professeur

| Ressource | Licence |
|---|---|
| MMS ([facebook/mms-300m](https://huggingface.co/facebook/mms-300m), [mms-1b-all](https://huggingface.co/facebook/mms-1b-all)) | CC-BY-NC-4.0 |
| SeamlessM4T-v2 ([facebook/seamless-m4t-v2-large](https://huggingface.co/facebook/seamless-m4t-v2-large)) | CC-BY-NC-4.0 |
| mHuBERT-147 ([utter-project/mHuBERT-147](https://huggingface.co/utter-project/mHuBERT-147)) | CC-BY-NC-SA-4.0 |
| AfriHuBERT (dérivé de mHuBERT-147) | hérite du NC ; carte : « cc » seulement |
| SSA-HuBERT ([Orange](https://huggingface.co/Orange)) | CC-BY-NC-4.0 |
| Simba-S (dérivé de SeamlessM4T-v2) | hérite du NC |

## Données et texte

| Ressource | Licence / conditions | Usage | Statut |
|---|---|---|---|
| Données du concours (CSV + audio, bucket `storage.googleapis.com/fongbe`) | CC-BY-SA-4.0 + règlement : confidentielles, pas de redistribution, suppression en fin de concours | Entraînement, validation | ✅ (hors git) |
| Texte biblique de `Train_religious.csv` | idem | LM Bible (#16) | ✅ seul texte biblique autorisé |
| Tout autre texte (autre Bible, web, corpus JML) | interdit par le règlement | — | ❌ |

## Logiciels (versions de `.venv` au 2026-11-24)

| Logiciel | Version | Licence | Usage |
|---|---|---|---|
| ONNX Runtime | 1.32.0 | MIT | Inférence livrée |
| ONNX | 1.23.2 | Apache-2.0 | Export, quantification |
| sherpa-onnx | 2.0.3 | Apache-2.0 | Modèles exportés de référence |
| kaldi-native-fbank | 1.23.3 | Apache-2.0 | Features fbank à l'inférence |
| NumPy | 2.5.5 | BSD-3-Clause | Inférence |
| PyTorch | 2.15.0 (CPU) | BSD-3-Clause (et composants permissifs) | Entraînement, export (pas à l'inférence) |
| torchaudio | 2.11.1 | BSD-2-Clause | Entraînement |
| Transformers | 5.24.0 | Apache-2.0 | Entraînement, export |
| huggingface_hub | 2.4.0 | Apache-2.0 | Téléchargement des poids |
| pandas | 3.1.1 | BSD-3-Clause | Préparation des données |
| soundfile | 0.14.0 | BSD-3-Clause | Lecture audio |
| RapidFuzz | 3.14.6 | MIT | `official/score.py` |
| psutil | 7.2.2 | BSD-3-Clause | Mesures |
| KenLM | commit `4cb443e` (module Python 0.2.0) | LGPL-2.1 (quelques fichiers BSD) | LM n-gram, inférence livrée : usage commercial OK, non modifié (sinon fournir ses sources) |
| pyctcdecode | 0.5.0 | Apache-2.0 | Décodeur beam search, inférence livrée |
| pygtrie | 2.6.2 | Apache-2.0 | Dépendance de pyctcdecode |
| hypothesis | 6.170.17 | MPL-2.0 | Dépendance déclarée de pyctcdecode (non modifiée : usage commercial OK) |
| sortedcontainers | 2.4.0 | Apache-2.0 | Dépendance de hypothesis |
| flatbuffers | 25.12.19 | Apache-2.0 | Dépendance d'ONNX Runtime |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause | Dépendance d'ONNX Runtime |
| protobuf | 7.36.2 | BSD-3-Clause | Dépendance d'ONNX Runtime |
| flashlight-text | — | MIT | Non utilisé (pyctcdecode retenu) |

### Code tiers copié dans le dépôt

| Code | Origine | Licence | Usage |
|---|---|---|---|
| Encodeur Zipformer2 (`src/fongbe_asr/zipformer/`, PR #28) | [k2-fsa/icefall](https://github.com/k2-fsa/icefall), commit `9d3e1ae`, `egs/librispeech/ASR/zipformer/` ; seuls les imports sont modifiés | Apache-2.0 (LICENSE copié dans le dossier) | Entraînement et export de l'élève (#15) |

## À faire avant la soumission finale

- Retirer les lignes des ressources finalement non utilisées dans le système livré (ou les marquer « non livré »).
- Ajouter les attributions exigées (CC-BY-4.0 : Parakeet si utilisé ; CC-BY-SA-4.0 : données).
- ~~Figer les versions exactes dans le Dockerfile (#21)~~ : fait (`requirements-infer.txt` + digest de l'image de base).
- Mettre à jour l'inventaire du système livré si le professeur ou l'élève changent (#12, #34, distillation #15). Fait le
  2026-11-28 pour la moyenne des poids #34 et l'élève avg41-60, puis le 2026-12-03 pour le w2v-BERT (#19) et l'élève CR-CTC.
