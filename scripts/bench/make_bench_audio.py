#!/usr/bin/env python
"""Génère un jeu d'audio synthétique pour mesurer la VITESSE des modèles (issue #5).

Le contenu n'a aucune importance pour le temps de calcul d'un encodeur CTC : seule la durée compte. On tire donc des
durées qui imitent `Train_reliable.csv` (médiane ≈ 7 s) et on écrit du bruit coloré modulé en amplitude, en WAV mono
16 kHz 16 bits, avec un CSV `id,audio_path` compatible avec `official/measure_frugality.py`.

    python scripts/bench/make_bench_audio.py --out data/bench --n 300
    python scripts/bench/make_bench_audio.py --out data/bench_long --durations 25 60 104   # test mémoire
"""
import argparse
import csv
import wave
from pathlib import Path

import numpy as np

SR = 16000


def synth(duration, rng):
    n = int(duration * SR)
    x = rng.standard_normal(n)
    x = np.cumsum(x) * 0.02 + x * 0.3                      # spectre penché vers les graves
    env = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2, 5) * np.arange(n) / SR)  # « syllabes » ~3-4 Hz
    x = x * env
    x -= x.mean()
    x = x / (np.abs(x).max() + 1e-9) * 0.5
    return (x * 32767).astype(np.int16)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--median", type=float, default=7.0, help="durée médiane (s), 7,0 pour le fiable")
    ap.add_argument("--sigma", type=float, default=0.45, help="écart-type du log de la durée")
    ap.add_argument("--min", type=float, default=1.0)
    ap.add_argument("--max", type=float, default=30.0)
    ap.add_argument("--durations", type=float, nargs="*", help="durées imposées (remplace le tirage)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    if a.durations:
        durs = a.durations
    else:
        durs = np.clip(rng.lognormal(np.log(a.median), a.sigma, a.n), a.min, a.max).round(2).tolist()
    out = Path(a.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, d in enumerate(durs):
        rel = f"audio/bench_{i:04d}.wav"
        with wave.open(str(out / rel), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes(synth(d, rng).tobytes())
        rows.append((f"bench_{i:04d}", rel, d))
    with open(out / "bench.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "audio_path", "duration"]); w.writerows(rows)
    total = sum(durs)
    print(f"{len(rows)} fichiers, {total / 60:.1f} min, médiane {np.median(durs):.1f} s, max {max(durs):.1f} s → {out}")


if __name__ == "__main__":
    main()
