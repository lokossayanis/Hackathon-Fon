"""Manifeste `uncertain_clean` à partir du ré-étiquetage du professeur (issue #13).

    PYTHONPATH=src python scripts/make_uncertain_clean.py --relabel uncertain_relabel.csv \\
        --manifest data/manifests/train_uncertain.jsonl --out data/manifests/uncertain_clean.jsonl [--max-ser 0.25]

Règles (automatiques, aucune correction à la main) :
- **segments en désaccord → exclure** : SER segmental entre la transcription libre du professeur et la référence
  incertaine > `--max-ser`, ou aucun chemin CTC possible (cible trop longue pour l'audio) ;
- **segments en accord → tons du professeur** : `target` remplacée par `target_relabel`, l'ancienne gardée dans
  `target_orig` ; `weight` = confiance moyenne des tons choisis (pour une pondération éventuelle).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--relabel", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-ser", type=float, default=0.25)
    a = ap.parse_args()

    with open(a.relabel, encoding="utf-8") as f:
        rel = {r["id"]: r for r in csv.DictReader(f)}
    rows = [json.loads(line) for line in open(a.manifest, encoding="utf-8") if line.strip()]
    kept, why = [], {"absent": 0, "sans_chemin": 0, "segments": 0}
    for r in rows:
        x = rel.get(r["id"])
        if x is None:
            why["absent"] += 1
        elif x["no_path"] == "True":
            why["sans_chemin"] += 1
        elif float(x["ser_free"]) > a.max_ser:
            why["segments"] += 1
        else:
            kept.append({**r, "target_orig": r["target"], "target": x["target_relabel"], "tones_relabeled": True,
                         "weight": round(float(x["conf_mean"]), 4)})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = lambda rs: sum(float(r["duration"]) for r in rs) / 3600  # noqa: E731
    changed = sum(r["target"] != r["target_orig"] for r in kept)
    print(f"gardés : {len(kept)}/{len(rows)} extraits, {h(kept):.1f}/{h(rows):.1f} h, "
          f"{len({r.get('speaker') for r in kept})} voix ; exclus : {why}")
    print(f"tons modifiés par le professeur dans {changed / max(1, len(kept)):.0%} des extraits gardés → {a.out}")


if __name__ == "__main__":
    main()
