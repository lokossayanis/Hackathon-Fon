"""La Bible (et l'incertain) marque-t-elle les tons comme le fiable ? (issue #8, aussi utile pour #9 / #13)

    PYTHONPATH=src python scripts/tone_conventions.py [--data data] [--min-count 20] [--top 15]

Pour chaque ensemble (fiable, Bible, incertain par protocole) :
- distribution des tons par syllabe, part des syllabes et des mots marqués ;
- **accord lexical** avec le fiable : pour chaque mot (forme sans tons) fréquent dans les deux ensembles, la part de
  ses occurrences écrites avec la forme tonale dominante du fiable. À comparer à la cohérence interne du fiable
  (même mesure, fiable contre lui-même) : un écart net signale une convention différente, pas seulement du bruit ;
- les mots fréquents dont la forme dominante diffère du fiable.
"""
from __future__ import annotations

import argparse
import collections
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "official"))
from normalize import strip_tones, tonal_target  # noqa: E402
from syllabify import syllables  # noqa: E402

TONE_NAME = {"": "sans", "́": "haut", "̌": "montant", "̀": "bas", "̂": "descendant", "̄": "moyen"}


def load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def profile(texts: list[str]) -> dict:
    tones: collections.Counter = collections.Counter()
    forms: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    words = marked_words = 0
    for t in texts:
        for _, tone in syllables(t):
            tones[TONE_NAME.get(tone, tone)] += 1
        for w in tonal_target(t).split():
            key = strip_tones(w)
            forms[key][w] += 1
            words += 1
            marked_words += w != key
    return {"tones": tones, "forms": forms, "words": words, "marked_words": marked_words}


def agreement(ref: dict, other: dict, min_count: int) -> tuple[float, int, list[tuple]]:
    """Part des occurrences de `other` qui utilisent la forme dominante de `ref`, sur les mots fréquents des deux."""
    hit = tot = 0
    diffs = []
    for key, oc in other["forms"].items():
        rc = ref["forms"].get(key)
        if not rc or sum(rc.values()) < min_count or sum(oc.values()) < min_count:
            continue
        dom = rc.most_common(1)[0][0]
        n = sum(oc.values())
        hit += oc[dom]
        tot += n
        odom = oc.most_common(1)[0][0]
        if odom != dom:
            diffs.append((n, key, dom, rc[dom] / sum(rc.values()), odom, oc[odom] / n))
    diffs.sort(reverse=True)
    return (hit / tot if tot else 0.0), tot, diffs


def self_agreement(p: dict, min_count: int) -> float:
    hit = tot = 0
    for fc in p["forms"].values():
        n = sum(fc.values())
        if n >= min_count:
            hit += fc.most_common(1)[0][1]
            tot += n
    return hit / tot if tot else 0.0


def run(sets: dict[str, list[str]], min_count: int, top: int) -> str:
    profs = {k: profile(v) for k, v in sets.items()}
    ref = profs["fiable"]
    names = sorted({n for p in profs.values() for n in p["tones"]},
                   key=lambda n: list(TONE_NAME.values()).index(n) if n in TONE_NAME.values() else 99)
    out = ["| ensemble | " + " | ".join(names) + " | mots marqués | accord lexical avec fiable | occ. comparées |",
           "|" + "---|" * (len(names) + 4)]
    diffs_by_set = {}
    for k, p in profs.items():
        tot = sum(p["tones"].values()) or 1
        if k == "fiable":
            acc, n = self_agreement(p, min_count), sum(sum(f.values()) for f in p["forms"].values()
                                                     if sum(f.values()) >= min_count)
            acc_s = f"{acc:.1%} (cohérence interne)"
        else:
            acc, n, diffs_by_set[k] = agreement(ref, p, min_count)
            acc_s = f"{acc:.1%}"
        out.append(f"| {k} | " + " | ".join(f"{p['tones'][x] / tot:.1%}" for x in names)
                   + f" | {p['marked_words'] / max(1, p['words']):.1%} | {acc_s} | {n} |")
    for k, diffs in diffs_by_set.items():
        if not diffs:
            continue
        out += ["", f"Mots fréquents écrits autrement dans « {k} » (occ., sans tons : forme fiable → forme {k}) :"]
        out += [f"- {n} × `{key}` : `{d}` ({dp:.0%}) → `{o}` ({op:.0%})" for n, key, d, dp, o, op in diffs[:top]]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    d = Path(a.data)
    sets = {"fiable": [r["transcription"] for r in load(d / "Train_reliable.csv")],
            "bible": [r["transcription"] for r in load(d / "Train_religious.csv")]}
    unc = load(d / "Train_uncertain.csv")
    for proto in sorted({r.get("protocol", "") for r in unc}):
        sets[f"incertain_{proto}"] = [r["transcription"] for r in unc if r.get("protocol", "") == proto]
    print(run(sets, a.min_count, a.top))


if __name__ == "__main__":
    main()
