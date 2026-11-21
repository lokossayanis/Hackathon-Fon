"""Reproduction locale de la métrique du leaderboard Zindi.

D'après la page Zindi : WER calculé sur les syllabes produites par `syllabify()`, chaque extrait étant pondéré par
la racine carrée du nombre de « mots » de sa référence (ici des syllabes, puisque la référence est syllabifiée),
puis  score = somme(erreurs_i * w_i) / somme(w_i)  avec  erreurs_i = distance_i / n_ref_i.

Le README officiel parle d'un WER standard (non pondéré) : les deux sont calculés, en attendant la réponse du forum.

    python -m fongbe_asr.metric --reference ref.csv --submission hyp.csv

Les CSV acceptent `id, transcription` (texte brut, syllabifié ici) ou `ID, Target` (déjà syllabifié si --syllabified).
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "official"))
from syllabify import syllabify  # noqa: E402


def edit_distance(a: list[str], b: list[str]) -> int:
    """Distance de Levenshtein sur des listes de tokens."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def score(pairs: list[tuple[str, str]]) -> dict:
    """pairs = [(référence syllabifiée, hypothèse syllabifiée)]."""
    num_w = den_w = 0.0
    dist_total = ref_total = 0
    for ref, hyp in pairs:
        r, h = ref.split(), hyp.split()
        d = edit_distance(r, h)
        n = len(r)
        dist_total += d
        ref_total += n
        if n == 0:
            continue
        w = math.sqrt(n)
        num_w += w * d / n
        den_w += w
    return {
        "weighted_wer": num_w / den_w if den_w else 0.0,
        "corpus_wer": dist_total / ref_total if ref_total else 0.0,
        "utterances": len(pairs),
    }


def _read(path: str, syllabified: bool) -> dict[str, str]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        out = {}
        for row in csv.DictReader(f):
            if "ID" in row:
                key, text = row["ID"], row.get("Target") or ""
            else:
                key, text = row["id"], row.get("transcription") or ""
            out[key] = text if syllabified else syllabify(text)
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description="WER syllabique pondéré (métrique Zindi reproduite)")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--syllabified", action="store_true", help="les deux fichiers sont déjà passés par syllabify()")
    a = ap.parse_args()
    ref = _read(a.reference, a.syllabified)
    hyp = _read(a.submission, a.syllabified)
    res = score([(ref[k], hyp.get(k, "")) for k in ref])
    missing = sum(k not in hyp for k in ref)
    print(f"weighted WER {res['weighted_wer']:.4f}  corpus WER {res['corpus_wer']:.4f}  "
          f"({res['utterances']} extraits, {missing} manquants)")


if __name__ == "__main__":
    main()
