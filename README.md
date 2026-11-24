# Hackathon Fon — ASR tonal frugal pour le fongbe

Notre repo d'équipe pour le challenge Zindi **Frugal Tonal ASR for Fongbe** : transcrire du fongbe avec tous ses tons,
sur 1 thread CPU (≤ 1 000 Mo, RTF ≤ 1, ≤ 2 Go de RAM).

> ⚠️ **Repo privé, données confidentielles.** Ne jamais committer les CSV, l'audio ou les poids, et ne jamais rendre
> ce repo public. Tout ce qui est dans `data/` est ignoré par git.

- Fiche d'info du challenge : [docs/HACKATHON.md](docs/HACKATHON.md)
- Plan d'attaque et questions d'équipe : [doc partagé](https://claude.ai/artifact/SKtJvgFdjyC1pU3weSE4Tb)

## Structure

```
data/            CSV + audio du concours (ignoré par git, à télécharger soi-même)
docs/            documentation d'équipe
official/        fichiers des organisateurs, NON modifiés (syllabify, score, measure_frugality, notebook…)
src/fongbe_asr/  notre code (métrique locale, puis données, modèles, inférence)
scripts/         scripts en ligne de commande (stats, préparation, soumission…)
tests/           tests
notebooks/       explorations
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python -m pytest tests     # si ROS est installé : env -u PYTHONPATH python -m pytest tests
```

Données : placer les CSV dans `data/`, télécharger les archives `audio_*.tar` depuis le dataset Hugging Face
(accès à demander), puis :

```bash
cd data && sha256sum -c SHA256SUMS && for f in audio_*.tar; do tar -xf "$f"; done
```

## Commandes utiles

```bash
python official/syllabify.py                  # auto-test de syllabify
python official/test_score.py                 # doit afficher 11/11
python scripts/data_stats.py                  # stats des données
PYTHONPATH=src python -m fongbe_asr.metric --reference ref.csv --submission hyp.csv   # WER pondéré local
python official/syllabify.py preds.csv submission.csv                                 # fichier à soumettre
PYTHONPATH=src python -m fongbe_asr.tone_analysis --reference ref.csv --submission hyp.csv \
    --group-by recommended_validation                                                # confusion des tons, tons vs segments
PYTHONPATH=src python scripts/units_report.py --with-religious                        # 3 schémas d'unités CTC comparés
PYTHONPATH=src python scripts/tone_conventions.py                                     # Bible / incertain vs fiable
python official/measure_frugality.py --weights model/ \
    --command "python infer.py --csv {csv} --root {root} --output {output}" \
    --csv data/Train_reliable.csv --limit 300                                        # contrôle de frugalité
```

## Conventions d'équipe

- Une branche par issue, PR vers `main`, revue par un coéquipier.
- Chaque expérience note : config, seed, score de validation (voix `recommended_validation`), RTF.
- Toute ressource externe (modèle, texte) est ajoutée au registre des licences avant usage.
