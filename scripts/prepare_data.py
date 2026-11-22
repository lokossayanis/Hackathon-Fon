"""Génère les manifestes JSONL et leurs stats en une commande.

    PYTHONPATH=src python scripts/prepare_data.py                      # data/ → data/manifests/
    PYTHONPATH=src python scripts/prepare_data.py --check-audio        # vérifie aussi chaque WAV présent
    PYTHONPATH=src python scripts/prepare_data.py --val-book RUT --data /kaggle/temp/fongbe

Sorties : data/manifests/{train,train_uncertain,val_general,val_bible,test}.jsonl, stats.json,
et val_general.csv / val_bible.csv (format `id, transcription`) pour évaluer avec scripts/evaluate.py.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fongbe_asr.data import build_splits, check_wav, write_manifest  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"), help="dossier des CSV et de audio/")
    ap.add_argument("--out", type=Path, help="dossier de sortie (défaut : <data>/manifests)")
    ap.add_argument("--val-book", default="JDG", help="livre biblique retiré du train pour val_bible")
    ap.add_argument("--max-train-duration", type=float, default=25.0)
    ap.add_argument("--check-audio", action="store_true", help="vérifie existence et format de chaque WAV")
    a = ap.parse_args()
    out = a.out or a.data / "manifests"

    splits, stats = build_splits(a.data, a.val_book, a.max_train_duration)

    if a.check_audio:
        audio = {}
        for name, items in splits.items():
            problems = collections.Counter()
            for u in items:
                reason = check_wav(a.data / u.audio_path)
                if reason:
                    problems[reason.split(" ")[0]] += 1
            audio[name] = {"ok": len(items) - sum(problems.values()), **problems}
        stats["audio_check"] = audio

    for name, items in splits.items():
        write_manifest(items, out / f"{name}.jsonl")
    for name in ("val_general", "val_bible"):
        with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "transcription"])
            w.writerows((u.id, u.text) for u in splits[name])
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"Manifestes écrits dans {out}  (livre de validation : {a.val_book})")
    for name in splits:
        s = stats[name]
        line = f"  {name:16s} {s['utterances']:6d} extraits  {s['hours']:6.1f} h  {s['speakers']:4d} voix"
        if "audio_check" in stats:
            line += f"  audio : {stats['audio_check'][name]}"
        print(line)
    ex = stats["excluded"]
    print(f"  exclus ({ex['rule']}) : train {ex['train']['utterances']}, "
          f"incertain {ex['train_uncertain']['utterances']} ({ex['train_uncertain']['hours']} h)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
