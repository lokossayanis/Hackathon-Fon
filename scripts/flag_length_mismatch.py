"""Repère les extraits dont la transcription ne couvre pas l'audio (phrase répétée dans l'audio, transcrite une
fois : cf. S057 dans #8). Deux signaux, règle fixée sur val_general (#8) avant de l'appliquer au train :
- hypothèse du professeur bien plus longue que la référence (rapport des syllabes > `--long`, 1,4) ;
- débit de la référence trop bas pour l'audio : syllabes / secondes de parole < `--min-rate` (2,5).
Sur val_general, le débit sous 2,5 ne signale que des désaccords (4 sur 4), et il ne dépend pas du modèle.

    PYTHONPATH=src python scripts/flag_length_mismatch.py --model outputs/relabel2/model \
        --manifest data/manifests/ab9/A_fiable.jsonl --out data/manifests/ab9/A_fiable_mismatch.csv \
        [--clean data/manifests/ab9/A_sans_repetitions.jsonl --long 1.4]

`--out` : une ligne par extrait (syllabes de la référence et de l'hypothèse, rapport, hypothèse).
`--clean` : le manifeste sans les extraits signalés (et, si `--short` est donné, sans ceux dont le rapport est
sous `--short`).
Attention : sur le train, le professeur a été entraîné sur ces extraits et a pu apprendre leur transcription. Le
rapport y sous-estime les désaccords (0,11 % signalés sur 20 h de train contre 0,58 % en validation). C'est pour
ça qu'on ajoute le débit, qui ne dépend pas du modèle.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "official")]

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from fongbe_asr import ctc_train, omni  # noqa: E402
from fongbe_asr.data import read_manifest  # noqa: E402
from score import syllables  # noqa: E402


def speech_seconds(path: str) -> float:
    """Secondes de parole : trames de 25 ms (pas de 10 ms) à moins de 20 dB du 95e centile d'énergie."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    fl, hop = int(0.025 * sr), int(0.010 * sr)
    n = 1 + max(0, (len(x) - fl) // hop)
    fr = np.lib.stride_tricks.as_strided(x, (n, fl), (x.strides[0] * hop, x.strides[0]))
    e = 10 * np.log10(fr.var(1) + 1e-12)
    return float((e > np.percentile(e, 95) - 20).mean() * len(x) / sr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="dossier d'un modèle fine-tuné (avec fongbe_vocab.json)")
    ap.add_argument("--manifest", type=Path, nargs="+", required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clean", type=Path, help="manifeste JSONL sans les extraits signalés")
    ap.add_argument("--long", type=float, default=1.4, help="seuil du rapport hypothèse / référence (syllabes)")
    ap.add_argument("--min-rate", type=float, default=2.5, help="seuil bas du débit (syllabes / s de parole)")
    ap.add_argument("--short", type=float, help="seuil bas optionnel (hypothèse bien plus courte)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-seconds", type=float, default=240.0)
    a = ap.parse_args()

    from transformers import AutoProcessor, OmniASRForCTC

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(a.model)
    model = OmniASRForCTC.from_pretrained(a.model).to(device)
    vocab = omni.load_vocab(a.model / "fongbe_vocab.json")
    rows = [u for p in a.manifest for u in read_manifest(p)]
    print(f"{len(rows)} extraits, {sum(u['duration'] for u in rows) / 3600:.1f} h · {device}", flush=True)
    hyps = ctc_train.transcribe(model, processor, rows, a.data, vocab, device, batch_seconds=a.batch_seconds)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.workers) as ex:
        speech = list(ex.map(speech_seconds, [str(a.data / u["audio_path"]) for u in rows], chunksize=32))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    flagged = set()
    with a.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "speaker", "duration", "speech_s", "ref_syl", "hyp_syl", "ratio", "syl_per_speech_s",
                    "flag", "hypothesis"])
        for u, h, sp in zip(rows, hyps, speech):
            r, n = len(syllables(u["target"])), len(syllables(h))
            ratio, rate = n / max(1, r), r / max(sp, 1e-3)
            flag = ("long" if ratio > a.long else "slow" if rate < a.min_rate
                    else "short" if a.short is not None and ratio < a.short else "")
            if flag:
                flagged.add(u["id"])
            w.writerow([u["id"], u.get("speaker", ""), u["duration"], f"{sp:.2f}", r, n, f"{ratio:.3f}",
                        f"{rate:.2f}", flag, h])
    hours = sum(u["duration"] for u in rows if u["id"] in flagged) / 3600
    print(f"signalés : {len(flagged)} extraits ({100 * len(flagged) / len(rows):.2f} %, {hours:.2f} h) → {a.out}")
    if a.clean:
        with a.clean.open("w", encoding="utf-8") as f:
            for u in rows:
                if u["id"] not in flagged:
                    f.write(json.dumps(u, ensure_ascii=False) + "\n")
        print(f"manifeste nettoyé : {len(rows) - len(flagged)} extraits → {a.clean}")


if __name__ == "__main__":
    main()
