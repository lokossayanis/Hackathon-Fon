"""Transcrit un CSV `id, audio_path` avec l'élève ONNX (CPU, sans torch) : commande prête pour measure_frugality.py.

    python scripts/infer_student.py --csv data/Test.csv --root data --output submission.csv
    # → ID, Target (syllabifié) : directement soumissible sur Zindi
    python scripts/infer_student.py --csv val.csv --root data --output preds.csv --plain
    # → id, transcription (texte brut tonalisé, pour scripts/evaluate.py)

Mesure de frugalité (1 cœur, mémoire, taille), comme les organisateurs :
    python official/measure_frugality.py --weights runs/student-small/onnx/model.int8.onnx \\
        --weights runs/student-small/onnx/tokens.txt \\
        --command "python scripts/infer_student.py --csv {csv} --root {root} --output {output}" --csv data/Test.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "official"))
from fongbe_asr.infer_onnx import StudentONNX  # noqa: E402

DEFAULT_MODEL = ROOT / "runs" / "student-small" / "onnx" / "model.int8.onnx"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--root", type=Path, help="dossier des audio_path (défaut : celui du CSV)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--plain", action="store_true", help="écrit id, transcription (brut) au lieu de ID, Target")
    a = ap.parse_args()

    root = a.root or a.csv.parent
    with a.csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    asr = StudentONNX(a.model, threads=a.threads)
    if not a.plain:
        from syllabify import syllabify

    t0 = time.perf_counter()
    with a.output.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "transcription"] if a.plain else ["ID", "Target"])
        for i, r in enumerate(rows, 1):
            text = asr.transcribe_file(root / r["audio_path"])
            w.writerow([r["id"], text if a.plain else syllabify(text)])
            if i % 500 == 0:
                print(f"{i}/{len(rows)} ({time.perf_counter() - t0:.0f} s)", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
