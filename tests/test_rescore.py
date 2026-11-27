import itertools

import numpy as np
import pytest

from fongbe_asr.rescore import ctc_logprob, rescore


def _brute(lp, labels):
    T, V = lp.shape

    def collapse(path):
        out, prev = [], -1
        for x in path:
            if x != prev and x != 0:
                out.append(x)
            prev = x
        return out

    total = sum(np.exp(sum(lp[t, p[t]] for t in range(T)))
                for p in itertools.product(range(V), repeat=T) if collapse(p) == list(labels))
    return np.log(total)


@pytest.mark.parametrize("labels", [[1], [1, 2], [1, 1], [2, 1, 2], []])
def test_forward_egale_enumeration(labels):
    rng = np.random.default_rng(0)
    lp = np.log(rng.dirichlet(np.ones(3), 6))
    assert ctc_logprob(lp, labels) == pytest.approx(_brute(lp, labels), abs=1e-4)


def test_rescore_choisit_l_hypothese_preferee_par_les_modeles():
    index = {" ": 1, "a": 2, "b": 3}
    lp = np.full((6, 4), np.log(1e-3))
    for t, k in enumerate([2, 0, 3, 0, 2, 0]):              # le modèle « dit » a b a
        lp[t, k] = np.log(0.997)
    beams = [("a a a", None, None, -1.0, -1.0), ("aba", None, None, -1.0, -1.0)]   # même score LM
    assert rescore(beams, [lp], [1.0], index) == "aba"
