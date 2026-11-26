#!/usr/bin/env python
"""Entraîne et évalue le détecteur du lecteur biblique (issue #16).

    PYTHONPATH=src python scripts/router/train_router.py [--per-class 4000] [--max-fpr 0.001]

Positifs : Bible hors livre de validation (JDG). Négatifs : fiable hors voix de validation (+ incertain si présent).
Évaluation sur des voix et un livre JAMAIS vus, comme le test : `val_bible` (positifs) et `val_general` (négatifs).
Le seuil est choisi pour garder le taux de faux positifs sur `val_general` ≤ `--max-fpr` : router une voix
ordinaire vers le LM Bible coûte bien plus cher que rater un extrait biblique (qui garde le LM général).
Sorties : configs/router.json (poids + seuil), runs/router/report.json. Seuls les WAV déjà téléchargés sont utilisés.
"""
import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fongbe_asr.data import build_splits  # noqa: E402
from fongbe_asr.router import Router, features  # noqa: E402


def read(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def featurize(items, data, n, rng, by_speaker=False):
    items = [u for u in items if (data / u.audio_path).exists()]
    if by_speaker and items:                                # étale l'échantillon sur un maximum de voix
        spk = {}
        for u in items:
            spk.setdefault(u.speaker, []).append(u)
        per = max(1, n // len(spk))
        items = [u for us in spk.values() for u in rng.permutation(np.array(us, dtype=object))[:per]]
    if len(items) > n:
        items = list(rng.permutation(np.array(items, dtype=object))[:n])
    t0 = time.perf_counter()
    X = np.stack([features(read(data / u.audio_path)) for u in items]) if items else np.zeros((0, 80), np.float32)
    dur = sum(u.duration for u in items)
    return X, items, (time.perf_counter() - t0) / max(dur, 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--per-class", type=int, default=4000)
    ap.add_argument("--max-fpr", type=float, default=0.001)
    ap.add_argument("--out", type=Path, default=Path("configs/router.json"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    splits, _ = build_splits(a.data, max_train_duration=1e9)
    bible_train = [u for u in splits["train"] if u.source == "religious"]
    neg_train = [u for u in splits["train"] if u.source == "reliable"] + splits["train_uncertain"]

    Xp, ip, rtf = featurize(bible_train, a.data, a.per_class, rng)
    Xn, inn, _ = featurize(neg_train, a.data, a.per_class, rng, by_speaker=True)
    Xvp, ivp, _ = featurize(splits["val_bible"], a.data, 10 ** 9, rng)
    Xvn, ivn, _ = featurize(splits["val_general"], a.data, 10 ** 9, rng)
    sizes = {"train_bible": len(Xp), "train_other": len(Xn), "other_speakers": len({u.speaker for u in inn}),
             "val_bible": len(Xvp), "val_general": len(Xvn)}
    print(sizes)
    if min(len(Xp), len(Xn)) == 0 or min(len(Xvp), len(Xvn)) == 0:
        sys.exit("audio insuffisant : il faut les WAV de train_religious ET train_reliable (validation comprise)")

    X = np.vstack([Xp, Xn]); y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
    router = Router.fit(X, y)
    pv, nv = router.proba(Xvp), router.proba(Xvn)
    # seuil : le plus bas qui garde FPR(val_general) ≤ max_fpr
    k = int(np.floor(a.max_fpr * len(nv)))
    thr = float(np.sort(nv)[::-1][k]) + 1e-6 if k < len(nv) else 0.5
    router.threshold = max(thr, 0.5)
    tpr = float((pv >= router.threshold).mean()); fpr = float((nv >= router.threshold).mean())
    worst = sorted(zip(nv.tolist(), [u.speaker for u in ivn]), reverse=True)[:5]
    rep = {**sizes, "threshold": round(router.threshold, 6), "recall_val_bible": round(tpr, 4),
           "fpr_val_general": round(fpr, 5), "feature_rtf": round(rtf, 5),
           "recall_at_0.5": round(float((pv >= 0.5).mean()), 4), "fpr_at_0.5": round(float((nv >= 0.5).mean()), 5),
           "worst_general": [[round(p, 4), s] for p, s in worst]}
    print(json.dumps(rep, indent=1))
    router.save(a.out)
    Path("runs/router").mkdir(parents=True, exist_ok=True)
    Path("runs/router/report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
