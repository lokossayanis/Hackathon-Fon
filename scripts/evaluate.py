"""Évalue des prédictions sur val_general / val_bible et les logge dans le tableau de suivi.

    PYTHONPATH=src python scripts/evaluate.py --predictions preds.csv
    PYTHONPATH=src python scripts/evaluate.py --predictions preds.csv --log \\
        --name w2vbert-baseline --author yanis --model w2v-bert-2.0 --data reliable --seed 42 --rtf 0.8

`preds.csv` : colonnes `id, transcription`, texte **brut tonalisé** (avant syllabify), une ligne par extrait de
validation (les deux splits peuvent être dans le même fichier). Un id absent compte comme une transcription vide.

Métriques par split :
  - weighted_wer : métrique Zindi reproduite (WER syllabique pondéré par √n) ; corpus_wer : WER standard
  - score officiel de diagnostic (0,7 TSER + 0,3 TER conditionnel), SER sans tons, TER par ton (official/score.py)
  - val_mix : estimation du test = 68 % général + 32 % Bible (proportions du Test.csv)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "official"))
from fongbe_asr.data import read_manifest  # noqa: E402
from fongbe_asr.metric import score  # noqa: E402
from score import measure  # noqa: E402  (official/score.py)
from syllabify import syllabify  # noqa: E402

SPLITS = ("val_general", "val_bible")
MIX = {"val_general": 6382 / 9407, "val_bible": 3025 / 9407}
LOG_COLUMNS = ["date", "name", "author", "model", "data", "seed", "val_general_wer", "val_bible_wer", "val_mix_wer",
               "val_general_corpus_wer", "TER_conditional", "SER_without_tones", "rtf", "size_mb", "zindi_public",
               "notes"]


def read_predictions(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and "transcription" not in rows[0]:
        sys.exit("Le fichier de prédictions doit avoir les colonnes `id, transcription` (texte brut, non syllabifié).")
    return {r["id"]: r["transcription"] or "" for r in rows}


def evaluate(preds: dict[str, str], manifests: Path) -> dict:
    report = {}
    for split in SPLITS:
        refs = read_manifest(manifests / f"{split}.jsonl")
        pairs = [(u["text"], preds.get(u["id"], "")) for u in refs]
        ours = score([(syllabify(r), syllabify(h)) for r, h in pairs])
        official = measure(pairs)
        report[split] = {
            "weighted_wer": ours["weighted_wer"], "corpus_wer": ours["corpus_wer"],
            "official_score": official["score"], "TSER": official["TSER"],
            "TER_conditional": official["TER_conditional"],
            "SER_without_tones": official["segmental_SER_without_tones"],
            "TER_per_tone": official["TER_per_tone"],
            "utterances": len(refs), "missing": sum(u["id"] not in preds for u in refs),
        }
    report["val_mix_wer"] = sum(MIX[s] * report[s]["weighted_wer"] for s in SPLITS)
    return report


def append_log(path: Path, report: dict, a: argparse.Namespace) -> None:
    g, b = report["val_general"], report["val_bible"]
    n = g["utterances"] + b["utterances"]
    row = {
        "date": dt.date.today().isoformat(), "name": a.name, "author": a.author, "model": a.model, "data": a.data,
        "seed": a.seed, "val_general_wer": f"{g['weighted_wer']:.4f}", "val_bible_wer": f"{b['weighted_wer']:.4f}",
        "val_mix_wer": f"{report['val_mix_wer']:.4f}", "val_general_corpus_wer": f"{g['corpus_wer']:.4f}",
        "TER_conditional": f"{(g['TER_conditional'] * g['utterances'] + b['TER_conditional'] * b['utterances']) / n:.4f}",
        "SER_without_tones": f"{g['SER_without_tones']:.4f}",
        "rtf": a.rtf or "", "size_mb": a.size_mb or "", "zindi_public": a.zindi or "", "notes": a.notes or "",
    }
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--manifests", type=Path, default=ROOT / "data" / "manifests")
    ap.add_argument("--output", type=Path, help="rapport JSON détaillé")
    ap.add_argument("--log", action="store_true", help="ajoute une ligne à experiments/results.csv")
    ap.add_argument("--log-file", type=Path, default=ROOT / "experiments" / "results.csv")
    for opt in ("name", "author", "model", "data", "seed", "rtf", "size-mb", "zindi", "notes"):
        ap.add_argument(f"--{opt}")
    a = ap.parse_args()
    if a.log and not all([a.name, a.author, a.model, a.data, a.seed]):
        ap.error("--log demande --name, --author, --model, --data et --seed")

    report = evaluate(read_predictions(a.predictions), a.manifests)
    for split in SPLITS:
        r = report[split]
        print(f"{split:12s} WER pondéré {r['weighted_wer']:.4f}  corpus {r['corpus_wer']:.4f}  "
              f"TER {r['TER_conditional']:.4f}  SER sans tons {r['SER_without_tones']:.4f}  "
              f"({r['utterances']} extraits, {r['missing']} manquants)")
        print(f"{'':12s} TER par ton : {r['TER_per_tone']}")
    print(f"val_mix (≈ test) WER pondéré {report['val_mix_wer']:.4f}")

    if a.output:
        a.output.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    if a.log:
        append_log(a.log_file, report, a)
        print(f"Loggé dans {a.log_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
