"""Compare les 3 schémas d'unités de sortie sur les CSV (issue #8), sans audio.

    PYTHONPATH=src python scripts/units_report.py [--data data] [--with-religious] [--with-uncertain]

Entraînement = `Train_reliable` hors voix de validation (+ Bible / incertain en option) ;
évaluation = voix `recommended_validation = 1`, et les livres bibliques d'un échantillon tenu à part pour la Bible.
Vérifie aussi l'aller-retour `syllabify(decode(encode(t))) == syllabify(t)` sur tout le corpus.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "official"))
from syllabify import syllabify  # noqa: E402

from fongbe_asr.units import SCHEMES, vocab_stats  # noqa: E402


def load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pairs(rows: list[dict]) -> list[tuple[str, float]]:
    return [(r["transcription"], float(r["duration"])) for r in rows]


def report(train: list[tuple[str, float]], evals: dict[str, list[tuple[str, float]]]) -> list[dict]:
    rows = []
    for s in SCHEMES.values():
        bad = sum(syllabify(s.decode(s.encode(t))) != syllabify(t) for t, _ in train)
        for ename, ev in evals.items():
            st = vocab_stats(s, train, ev)
            st.update({"eval": ename, "roundtrip_failures": bad})
            rows.append(st)
    return rows


def print_table(rows: list[dict]) -> None:
    head = ["scheme", "eval", "vocab_size", "singletons", "tokens_per_s", "max_tokens_per_s",
            "eval_oov_token_rate", "eval_utts_with_oov", "roundtrip_failures"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        cells = []
        for k in head:
            v = r[k]
            cells.append(f"{v:.2%}" if k.startswith("eval_") and k != "eval" else
                         f"{v:.1f}" if isinstance(v, float) else str(v))
        print("| " + " | ".join(cells) + " |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--with-religious", action="store_true")
    ap.add_argument("--with-uncertain", action="store_true")
    a = ap.parse_args()
    d = Path(a.data)
    rel = load(d / "Train_reliable.csv")
    train = pairs([r for r in rel if r["recommended_validation"] != "1"])
    evals = {"val_voix": pairs([r for r in rel if r["recommended_validation"] == "1"])}
    bible = load(d / "Train_religious.csv")
    books = sorted({r["book"] for r in bible})
    held = books[-1:]                                   # dernier livre tenu à part, comme le test (livres retirés)
    evals[f"bible_{held[0]}"] = pairs([r for r in bible if r["book"] in held])
    if a.with_religious:
        train += pairs([r for r in bible if r["book"] not in held])
    if a.with_uncertain:
        train += pairs(load(d / "Train_uncertain.csv"))
    print(f"train : {len(train)} extraits, {sum(x for _, x in train) / 3600:.1f} h")
    print_table(report(train, evals))


if __name__ == "__main__":
    main()
