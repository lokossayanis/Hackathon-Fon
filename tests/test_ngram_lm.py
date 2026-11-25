import random

import pytest

from fongbe_asr.ngram_lm import build_arpa


def _read(path):
    P, B = {}, {}
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 2:
            g = tuple(p[1].split())
            P[g] = 10 ** float(p[0])
            B[g] = 10 ** float(p[2]) if len(p) > 2 else 1.0
    return P, B


def _prob(P, B, g):
    return P[g] if g in P else B.get(g[:-1], 1.0) * _prob(P, B, g[1:])


@pytest.mark.parametrize("order", [2, 3, 4])
def test_kneser_ney_normalise(tmp_path, order):
    rng = random.Random(0)
    words = [f"w{i}" for i in range(60)]
    weights = [1 / (i + 1) for i in range(60)]
    sents = [rng.choices(words, weights, k=rng.randint(3, 12)) for _ in range(3000)]
    stats = build_arpa(sents, order, tmp_path / "lm.arpa")
    assert all(0 < d < i + 1 for ds in stats["discounts"].values() for i, d in enumerate(ds))
    P, B = _read(tmp_path / "lm.arpa")
    vocab = [g[0] for g in P if len(g) == 1 and g[0] != "<s>"]
    for ctx in [(), ("<s>",), ("w0",), ("w3", "w1"), ("<s>", "w2", "w0"), ("w59",)]:
        ctx = ctx[-(order - 1):] if order > 1 else ()
        assert sum(_prob(P, B, ctx + (w,)) for w in vocab) == pytest.approx(1.0, abs=1e-4)
