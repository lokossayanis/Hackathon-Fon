"""Statistiques des CSV du concours (bibliothèque standard uniquement).

    python scripts/data_stats.py [--data data]
"""
import argparse
import collections
import csv
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "official"))
from syllabify import syllables  # noqa: E402

TONE_NAME = {"": "sans marque", "́": "haut", "̀": "bas", "̌": "montant", "̂": "descendant",
             "̄": "moyen"}


def load(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    d = Path(ap.parse_args().data)
    sets = {n: load(d / f"Train_{n}.csv") for n in ("reliable", "uncertain", "religious")}
    for name, rows in sets.items():
        durs = [float(r["duration"]) for r in rows]
        tones = collections.Counter()
        for r in rows:
            for _, t in syllables(r["transcription"]):
                tones[TONE_NAME.get(t, t)] += 1
        total = sum(tones.values())
        print(f"\n== {name}: {len(rows)} extraits, {sum(durs) / 3600:.1f} h, "
              f"{len({r['speaker_id'] for r in rows})} locuteurs, durée médiane {st.median(durs):.1f} s "
              f"(max {max(durs):.1f} s), {total / sum(durs):.2f} syllabes/s")
        print("   tons :", ", ".join(f"{k} {v / total:.1%}" for k, v in tones.most_common()))
    rel = sets["reliable"]
    val = [r for r in rel if r["recommended_validation"] == "1"]
    print(f"\nValidation recommandée : {len(val)} extraits, "
          f"{sum(float(r['duration']) for r in val) / 3600:.1f} h, {len({r['speaker_id'] for r in val})} voix")


if __name__ == "__main__":
    main()
