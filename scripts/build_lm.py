#!/usr/bin/env python
"""Construit un LM n-gram de mots (Kneser-Ney modifié, ARPA) sur les textes d'entraînement (#10).

    PYTHONPATH=src python scripts/build_lm.py --order 4 --out models/lm/train4.arpa [--uncertain] [--only bible|general]

Le texte vient des manifestes (`target` = texte tonal NFD, celui que le modèle CTC produit). Seul `train.jsonl` est
utilisé (et `train_uncertain.jsonl` avec --uncertain) : jamais les voix de validation ni le livre JDG, pour que la
mesure sur la validation reste honnête. Texte biblique : uniquement Train_religious (règlement).
"""
import argparse
import json
from pathlib import Path

from fongbe_asr.data import read_manifest
from fongbe_asr.ngram_lm import build_arpa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", default="data/manifests")
    ap.add_argument("--order", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--uncertain", action="store_true", help="ajoute le texte de Train_uncertain")
    ap.add_argument("--only", choices=["bible", "general"], help="ne garder qu'une source")
    ap.add_argument("--with-val", action="store_true",
                    help="ajoute le texte de validation (val_general + val_bible) : LM final pour le test uniquement, "
                         "jamais pour mesurer sur la validation")
    a = ap.parse_args()
    M = Path(a.manifests)
    utts = list(read_manifest(M / "train.jsonl"))
    if a.with_val:
        utts += list(read_manifest(M / "val_general.jsonl")) + list(read_manifest(M / "val_bible.jsonl"))
    if a.uncertain:
        utts += list(read_manifest(M / "train_uncertain.jsonl"))
    if a.only == "bible":
        utts = [u for u in utts if u["source"] == "religious"]
    elif a.only == "general":
        utts = [u for u in utts if u["source"] != "religious"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    stats = build_arpa((u["target"].split() for u in utts if u["target"].strip()), a.order, Path(a.out))
    print(json.dumps(stats, indent=1, default=str))


if __name__ == "__main__":
    main()
