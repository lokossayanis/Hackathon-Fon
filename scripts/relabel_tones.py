"""Ré-étiquette les tons de l'incertain par le professeur, segments imposés (issue #13). Voir `fongbe_asr.relabel`.

    PYTHONPATH=src python scripts/relabel_tones.py --model runs/<run>/model \\
        --manifest data/manifests/train_uncertain.jsonl --out runs/relabel/uncertain_relabel.csv
    # calibration sur des tons de référence (val_general, val_bible) : TER du ré-étiquetage contre l'or
    PYTHONPATH=src python scripts/relabel_tones.py --model runs/<run>/model --calibrate \\
        --manifest data/manifests/val_general.jsonl --out runs/relabel/val_general_relabel.csv

Les extraits dont l'audio manque sont sautés (téléchargement partiel). `--resume` saute les id déjà dans `--out`.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from fongbe_asr import omni, relabel  # noqa: E402


def calibration_report(path: Path) -> dict:
    """Sur des références aux tons fiables : erreurs de tons du ré-étiquetage (segments imposés) et du glouton libre."""
    from fongbe_asr.tone_analysis import analyse

    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for name, col in [("relabel", "target_relabel"), ("glouton_libre", "free")]:
        rep = analyse([(r["target"], r[col]) for r in rows])
        out[name] = {"TER": rep["TER_conditional"], "SER": rep["SER_segmental"], "types": rep["tone_error_types"],
                     "recall": {t: v["recall"] for t, v in rep["per_tone"].items() if v["ref"] >= 50}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="dossier save_pretrained avec fongbe_vocab.json")
    ap.add_argument("--manifest", type=Path, nargs="+", required=True)
    ap.add_argument("--data", type=Path, default=Path("data"), help="racine des audio_path")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-seconds", type=float, default=240.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--calibrate", action="store_true", help="références fiables : afficher le TER du ré-étiquetage")
    a = ap.parse_args()

    from transformers import AutoProcessor, OmniASRForCTC

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = omni.load_vocab(a.model / "fongbe_vocab.json")
    processor = AutoProcessor.from_pretrained(a.model)
    model = OmniASRForCTC.from_pretrained(a.model).to(device)
    rows = [json.loads(line) for m in a.manifest for line in open(m, encoding="utf-8")]
    rows = [r for r in rows if (a.data / r["audio_path"]).exists()]
    done = set()
    if a.resume and a.out.exists():
        with open(a.out, encoding="utf-8") as f:
            done = {r["id"] for r in csv.DictReader(f)}
        rows = [r for r in rows if r["id"] not in done]
    if a.limit:
        rows = rows[:a.limit]
    hours = sum(float(r["duration"]) for r in rows) / 3600
    print(f"{len(rows)} extraits ({hours:.1f} h) à ré-étiqueter, {len(done)} déjà faits, sur {device}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    new = not (a.resume and a.out.exists())
    start, n = time.time(), 0
    with open(a.out, "w" if new else "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=relabel.COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in relabel.run(model, processor.feature_extractor, rows, a.data, vocab, device, a.batch_seconds):
            w.writerow(r); n += 1
            if n % 500 == 0:
                f.flush()
                print(f"  {n}/{len(rows)}  {(time.time() - start) / 60:.1f} min", flush=True)
    print(f"{n} extraits en {(time.time() - start) / 60:.1f} min → {a.out}")
    if a.calibrate:
        print(json.dumps(calibration_report(a.out), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
