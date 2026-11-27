"""Analyse des erreurs de tons (issue #8) : d'où viennent les erreurs, tons ou segments ?

Pour un ensemble de paires (référence, hypothèse) en texte brut :

- **décomposition** : TSER (distance sur syllabes base+ton / syllabes de référence, sans plafond) =
  SER segmental (même distance sans les tons) + **coût des tons** (TSER − SER). La différence est toujours ≥ 0 :
  c'est exactement ce que les tons ajoutent au score du leaderboard ;
- **matrice de confusion** ton de référence × ton prédit, sur les syllabes appariées par leur base (même
  alignement que le TER conditionnel de `official/score.py`, les comptes sont identiques) ;
- types d'erreurs de ton : ton oublié (réf. marquée → sans marque), ton ajouté (sans marque → marquée),
  ton confondu (deux tons marqués différents).

    PYTHONPATH=src python -m fongbe_asr.tone_analysis --reference ref.csv --submission hyp.csv \\
        [--group-by recommended_validation] [--syllabified] [--output rapport.json]

`--group-by` prend une colonne du CSV de référence (split, `speaker_id`, `protocol`, `book`…).
`--syllabified` : l'hypothèse est au format de soumission (`nɔ1 ɖu nu3`), reconvertie en texte avant l'analyse.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "official"))
from score import _distance, _equal_pairs, syllables  # noqa: E402

from fongbe_asr.units import desyllabify  # noqa: E402

TONE_NAME = {"́": "haut", "̀": "bas", "̌": "montant", "̂": "descendant", "̄": "moyen"}
MAIN_LABELS = ["sans", "haut", "montant", "bas"]          # ordre d'affichage ; les autres s'ajoutent à la suite
ERROR_NAME = {"tone_missing": "oublié", "tone_added": "ajouté", "tone_confused": "confondu"}


def tone_label(tone: str) -> str:
    """Chaîne de marques triées (comme `score.syllables`) → libellé lisible."""
    return "+".join(TONE_NAME[t] for t in tone) or "sans"


def analyse(pairs: list[tuple[str, str]]) -> dict:
    """pairs = [(référence, hypothèse)] en texte brut. Erreurs cumulées sur l'ensemble."""
    c = collections.Counter()
    confusion: collections.Counter = collections.Counter()
    for ref, hyp in pairs:
        r, h = syllables(ref), syllables(hyp)
        c["ref_syllables"] += len(r)
        c["tonal_distance"] += _distance([b + "|" + t for b, t in r], [b + "|" + t for b, t in h])
        rb, hb = [b for b, _ in r], [b for b, _ in h]
        c["segmental_distance"] += _distance(rb, hb)
        for i, j in _equal_pairs(rb, hb):
            tr, th = r[i][1], h[j][1]
            confusion[(tone_label(tr), tone_label(th))] += 1
            c["matched"] += 1
            if tr != th:
                c["wrong_tone"] += 1
                c["tone_missing" if not th else "tone_added" if not tr else "tone_confused"] += 1
    n = max(1, c["ref_syllables"])
    tser, ser = c["tonal_distance"] / n, c["segmental_distance"] / n
    labels = [x for x in MAIN_LABELS if any(x in k for k in confusion)]
    labels += sorted({x for k in confusion for x in k} - set(labels))
    matrix = {r: {h: confusion[(r, h)] for h in labels} for r in labels}
    per_tone = {}
    for t in labels:
        ref_n = sum(matrix[t].values())
        hyp_n = sum(matrix[r][t] for r in labels)
        per_tone[t] = {"ref": ref_n, "recall": _ratio(matrix[t][t], ref_n), "precision": _ratio(matrix[t][t], hyp_n),
                       "share_of_tone_errors": _ratio(ref_n - matrix[t][t], c["wrong_tone"])}
    wrong = max(1, c["wrong_tone"])
    return {
        "utterances": len(pairs),
        "TSER": tser,
        "SER_segmental": ser,
        "tone_cost": tser - ser,
        "tone_share_of_TSER": _ratio(tser - ser, tser),
        "TER_conditional": _ratio(c["wrong_tone"], c["matched"]),
        "tone_error_types": {k: c[k] / wrong for k in ("tone_missing", "tone_added", "tone_confused")},
        "per_tone": per_tone,
        "confusion": matrix,
        "counts": {k: int(v) for k, v in c.items()},
    }


def _ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


def format_report(rep: dict, title: str = "ensemble") -> str:
    lines = [f"== {title} : {rep['utterances']} extraits, {rep['counts'].get('ref_syllables', 0)} syllabes",
             f"   TSER {rep['TSER']:.4f} = segments {rep['SER_segmental']:.4f} + tons {rep['tone_cost']:.4f} "
             f"(tons = {rep['tone_share_of_TSER']:.1%} du TSER) · TER conditionnel {rep['TER_conditional']:.4f}",
             "   erreurs de ton : " + ", ".join(f"{ERROR_NAME[k]} {v:.1%}"
                                                for k, v in rep["tone_error_types"].items())]
    labels = list(rep["confusion"])
    if labels:
        w = max(10, *(len(x) for x in labels)) + 1
        lines.append("   confusion (ligne = réf., colonne = prédit, % de la ligne) :")
        lines.append("   " + " " * w + "".join(f"{x:>{w}}" for x in labels) + f"{'rappel':>{w}}{'précision':>{w}}")
        for r in labels:
            tot = sum(rep["confusion"][r].values())
            row = "".join(f"{_ratio(rep['confusion'][r][h], tot):>{w}.1%}" for h in labels)
            p = rep["per_tone"][r]
            lines.append(f"   {r:<{w}}{row}{p['recall']:>{w}.1%}{p['precision']:>{w}.1%}")
    return "\n".join(lines)


def _read(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _id_text(row: dict) -> tuple[str, str]:
    if "ID" in row:
        return row["ID"], row.get("Target") or ""
    return row["id"], row.get("transcription") or ""


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyse des erreurs de tons (matrice de confusion, tons vs segments)")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--group-by", help="colonne du CSV de référence pour un rapport par groupe")
    ap.add_argument("--syllabified", action="store_true", help="hypothèse au format de soumission (nɔ1 ɖu nu3)")
    ap.add_argument("--output", help="rapport JSON détaillé")
    a = ap.parse_args()
    refs = _read(a.reference)
    hyp = dict(_id_text(r) for r in _read(a.submission))
    if a.syllabified:
        hyp = {k: desyllabify(v) for k, v in hyp.items()}
    groups: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for row in refs:
        key, text = _id_text(row)
        pair = (text, hyp.get(key, ""))
        groups["ensemble"].append(pair)
        if a.group_by:
            groups[f"{a.group_by}={row.get(a.group_by, '')}"].append(pair)
    missing = sum(_id_text(r)[0] not in hyp for r in refs)
    if missing:
        print(f"attention : {missing} extraits absents de l'hypothèse, comptés comme vides")
    out = {}
    for name, pairs in groups.items():
        out[name] = analyse(pairs)
        print(format_report(out[name], name), end="\n\n")
    if a.output:
        Path(a.output).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
