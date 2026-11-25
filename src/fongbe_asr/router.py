"""Détecteur du lecteur biblique (issue #16) : NumPy seul, utilisable dans `infer.py` (pas de torch).

Le test religieux (≈ 32 %) est lu par le même lecteur que `Train_religious.csv`. On le reconnaît à son timbre et à
ses conditions d'enregistrement : log-mel 40 bandes (25 ms / 10 ms), résumé par extrait en moyenne + écart-type
(80 valeurs), puis régression logistique. Coût : quelques ms par extrait.

Les poids (normalisation + w, b + seuil) tiennent dans un JSON : `Router.load(path)`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SR = 16000
N_FFT, WIN, HOP, N_MELS = 512, 400, 160, 40


def _mel_filters(n_mels=N_MELS, n_fft=N_FFT, sr=SR, fmin=20.0, fmax=7600.0):
    mel = lambda f: 1127.0 * np.log1p(f / 700.0)          # noqa: E731
    imel = lambda m: 700.0 * (np.exp(m / 1127.0) - 1.0)    # noqa: E731
    pts = imel(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n_mels, len(bins)), np.float32)
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)), 0, None)
    return fb


_FB = _mel_filters()
_WINDOW = np.hanning(WIN).astype(np.float32)


def features(x: np.ndarray, max_s: float = 20.0) -> np.ndarray:
    """x : forme d'onde float32 [-1, 1] à 16 kHz → vecteur (2 * N_MELS,). Les `max_s` premières secondes suffisent."""
    x = x[: int(max_s * SR)]
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)))
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])             # pré-accentuation
    n = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None] + HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * _WINDOW, N_FFT)) ** 2
    logmel = np.log(spec @ _FB.T + 1e-8)
    energy = logmel.mean(1)
    voiced = logmel[energy > np.percentile(energy, 30)] if n >= 10 else logmel   # écarte les silences
    return np.concatenate([voiced.mean(0), voiced.std(0)]).astype(np.float32)


class Router:
    def __init__(self, mu, sigma, w, b, threshold=0.5):
        self.mu, self.sigma = np.asarray(mu, np.float32), np.asarray(sigma, np.float32)
        self.w, self.b, self.threshold = np.asarray(w, np.float32), float(b), float(threshold)

    def proba(self, feats: np.ndarray) -> np.ndarray:
        z = ((np.atleast_2d(feats) - self.mu) / self.sigma) @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-z))

    def __call__(self, x: np.ndarray) -> str:
        return "bible" if self.proba(features(x))[0] >= self.threshold else "general"

    @classmethod
    def fit(cls, X, y, l2=1e-2, iters=50):
        """Régression logistique L2 par Newton (IRLS) : déterministe, sans dépendance."""
        mu, sigma = X.mean(0), X.std(0) + 1e-6
        Z = np.hstack([(X - mu) / sigma, np.ones((len(X), 1))])
        theta = np.zeros(Z.shape[1])
        reg = l2 * np.eye(Z.shape[1]); reg[-1, -1] = 0
        for _ in range(iters):
            p = 1 / (1 + np.exp(-Z @ theta))
            grad = Z.T @ (p - y) + reg @ theta
            H = (Z * (p * (1 - p))[:, None]).T @ Z + reg
            step = np.linalg.solve(H, grad)
            theta -= step
            if np.abs(step).max() < 1e-6:
                break
        return cls(mu, sigma, theta[:-1], theta[-1])

    def save(self, path):
        Path(path).write_text(json.dumps({"mu": self.mu.tolist(), "sigma": self.sigma.tolist(), "w": self.w.tolist(),
                                          "b": self.b, "threshold": self.threshold}), encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["mu"], d["sigma"], d["w"], d["b"], d.get("threshold", 0.5))
