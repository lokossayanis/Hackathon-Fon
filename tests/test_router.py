"""Tests du détecteur du lecteur biblique (issue #16) : deux « voix » synthétiques de timbres différents."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fongbe_asr.router import SR, Router, features  # noqa: E402


def voice(rng, tilt, seconds=4.0):
    x = rng.standard_normal(int(seconds * SR))
    for _ in range(tilt):                    # filtre passe-bas répété : timbre plus sombre
        x = np.convolve(x, [0.5, 0.5], mode="same")
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * np.arange(len(x)) / SR)
    return (x * env / np.abs(x).max() * 0.5).astype(np.float32)


def test_features_shape_and_short_audio():
    rng = np.random.default_rng(0)
    assert features(voice(rng, 1)).shape == (80,)
    assert features(np.zeros(100, np.float32)).shape == (80,)


def test_fit_separates_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    X = np.stack([features(voice(rng, t)) for t in [1] * 30 + [6] * 30])
    y = np.r_[np.ones(30), np.zeros(30)]
    r = Router.fit(X, y)
    assert ((r.proba(X) >= 0.5) == y).all()
    r.save(tmp_path / "r.json")
    r2 = Router.load(tmp_path / "r.json")
    assert np.allclose(r.proba(X), r2.proba(X), atol=1e-6)
    assert r2(voice(rng, 1)) == "bible" and r2(voice(rng, 6)) == "general"
