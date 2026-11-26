"""Fine-tune Omnilingual CTC sur un manifeste, transcrit la validation et l'évalue (scripts/evaluate.py).

    PYTHONPATH=src python scripts/train_ctc.py --train data/manifests/ab9/A_fiable.jsonl --name ab9-A \\
        --steps 3000 --batch-seconds 160 --freeze-layers 8 [--log --author darel]

Sorties dans runs/<name>/ : model/, train_log.csv, train_summary.json, val_predictions.csv, val_report.json.
Le vocabulaire vient toujours de data/manifests/train.jsonl (`--vocab-from`) : identique pour toutes les variantes,
même quand la cible est sans tons (variante C de #9).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "official")]

import torch  # noqa: E402

from fongbe_asr import ctc_train, omni  # noqa: E402
from fongbe_asr.data import read_manifest  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, nargs="+", required=True, help="manifeste(s) JSONL d'entraînement")
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "data", help="racine des chemins audio")
    ap.add_argument("--manifests", type=Path, default=ROOT / "data" / "manifests", help="val_general / val_bible")
    ap.add_argument("--vocab-from", type=Path, default=ROOT / "data" / "manifests" / "train.jsonl")
    ap.add_argument("--out", type=Path, help="défaut : runs/<name>")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="pas d'entraînement : évalue runs/<name>/model")
    ap.add_argument("--log", action="store_true", help="logge dans experiments/results.csv (demande --author)")
    ap.add_argument("--author")
    ap.add_argument("--notes", default="")
    for f in dataclasses.fields(ctc_train.TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default)
    a = ap.parse_args()
    if a.log and not a.author:
        ap.error("--log demande --author")
    return a


def main() -> int:
    a = parse_args()
    cfg = ctc_train.TrainConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(ctc_train.TrainConfig)})
    out = a.out or ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctc_train.seed_everything(cfg.seed)

    vocab = omni.build_vocab(u["target"] for u in read_manifest(a.vocab_from))
    omni.save_vocab(vocab, out / "vocab.json")
    if a.eval_only:  # modèle déjà fine-tuné : tête réduite et vocabulaire sauvegardés avec lui
        from transformers import AutoProcessor, OmniASRForCTC

        processor = AutoProcessor.from_pretrained(out / "model")
        model = OmniASRForCTC.from_pretrained(out / "model").to(device)
        vocab = omni.load_vocab(out / "model" / "fongbe_vocab.json")
        print(f"évaluation seule de {out / 'model'} · {device} · vocabulaire {len(vocab)} symboles")
        return evaluate_and_log(a, cfg, model, processor, vocab, device, out)
    rows = [u for p in a.train for u in read_manifest(p)]
    missing = [u["audio_path"] for u in rows if not (a.data / u["audio_path"]).exists()]
    if missing:
        sys.exit(f"{len(missing)} fichiers audio absents (ex. {missing[0]}) : "
                 f"python scripts/download_audio.py --only {' '.join(map(str, a.train))}")
    print(f"train : {len(rows)} extraits, {sum(u['duration'] for u in rows) / 3600:.1f} h · {device} · "
          f"vocabulaire {len(vocab)} symboles")

    model, processor, info = ctc_train.load_model(cfg, vocab, device)
    print("modèle :", info)
    (out / "run_config.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()},
                                                     "model": info}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(ctc_train.train(cfg, model, processor, rows, a.data, out, vocab, device))
    if a.no_eval:
        return 0
    return evaluate_and_log(a, cfg, model, processor, vocab, device, out)


def evaluate_and_log(a, cfg, model, processor, vocab, device, out) -> int:
    from evaluate import SPLITS, append_log, evaluate  # scripts/evaluate.py

    val = [u for s in SPLITS for u in read_manifest(a.manifests / f"{s}.jsonl")]
    if device == "cuda":
        torch.cuda.empty_cache()
    # même audio par batch qu'à l'entraînement : 240 s (le défaut de transcribe) sature un GPU de 6 Go
    preds = ctc_train.transcribe(model, processor, val, a.data, vocab, device, batch_seconds=cfg.batch_seconds,
                                 precision=cfg.precision, num_workers=cfg.num_workers)
    with (out / "val_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "transcription"])
        w.writerows((u["id"], p) for u, p in zip(val, preds))
    report = evaluate({u["id"]: p for u, p in zip(val, preds)}, a.manifests)
    (out / "val_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    for s in SPLITS:
        r = report[s]
        print(f"{s:12s} WER {r['weighted_wer']:.4f}  TER {r['TER_conditional']:.4f}  "
              f"SER sans tons {r['SER_without_tones']:.4f}")
    print(f"val_mix WER {report['val_mix_wer']:.4f}")
    if a.log:
        data = "+".join(p.stem for p in a.train)
        notes = f"steps={cfg.steps} freeze={cfg.freeze_layers} bs={cfg.batch_seconds}s {a.notes}".strip()
        append_log(ROOT / "experiments" / "results.csv", report, argparse.Namespace(
            name=a.name, author=a.author, model=cfg.base_model.split("/")[-1], data=data, seed=cfg.seed,
            rtf=None, size_mb=None, zindi=None, notes=notes))
        print("loggé dans experiments/results.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
