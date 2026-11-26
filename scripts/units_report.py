"""Compare les 3 schémas d'unités de sortie sur les CSV (issue #8), sans audio.

    PYTHONPATH=src python scripts/units_report.py [--data data] [--with-religious] [--with-uncertain] [--val-book JDG]

Entraînement = `Train_reliable` hors voix de validation (+ Bible / incertain en option) ;
évaluation = voix `recommended_validation = 1`, et le livre biblique tenu à part (`--val-book`, JDG comme
`prepare_data.py` / `build_splits`). Vérifie aussi l'aller-retour `syllabify(decode(encode(t))) == syllabify(t)`
sur tout le corpus, et liste les extraits invraisemblables (débit > 30 caractères/s, exclus des débits).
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

from fongbe_asr.data import DEFAULT_VAL_BOOK  # noqa: E402
from fongbe_asr.units import SCHEMES, chars_per_s, implausible, vocab_stats  # noqa: E402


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
    head = ["scheme", "eval", "vocab_size", "singletons", "tokens_per_s", "p99_tokens_per_s", "max_tokens_per_s",
            "implausible_utts", "eval_oov_token_rate", "eval_utts_with_oov", "roundtrip_failures"]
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
    ap.add_argument("--val-book", default=DEFAULT_VAL_BOOK, help="livre biblique tenu à part (comme build_splits)")
    a = ap.parse_args()
    d = Path(a.data)
    rel = load(d / "Train_reliable.csv")
    train_rows = [r for r in rel if r["recommended_validation"] != "1"]
    evals = {"val_voix": pairs([r for r in rel if r["recommended_validation"] == "1"])}
    bible = load(d / "Train_religious.csv")
    books = {r["book"] for r in bible}
    if a.val_book not in books:
        ap.error(f"livre {a.val_book!r} inconnu, choix : {sorted(books)}")
    evals[f"bible_{a.val_book}"] = pairs([r for r in bible if r["book"] == a.val_book])
    if a.with_religious:
        train_rows += [r for r in bible if r["book"] != a.val_book]
    if a.with_uncertain:
        train_rows += load(d / "Train_uncertain.csv")
    train = pairs(train_rows)
    print(f"train : {len(train)} extraits, {sum(x for _, x in train) / 3600:.1f} h")
    print_table(report(train, evals))
    bad = sorted(((chars_per_s(t, x), r["id"], x, t) for r, (t, x) in zip(train_rows, train) if implausible(t, x)),
                 reverse=True)
    if bad:
        print(f"\n{len(bad)} extraits invraisemblables (> 30 caractères/s : découpage ou transcription à vérifier) :")
        for rate, uid, dur, text in bad:
            print(f"  {uid}  {rate:5.1f} car./s  {dur:5.2f} s  {text[:70]}")


if __name__ == "__main__":
    main()
