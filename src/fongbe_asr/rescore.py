"""Rescorage N-best CTC multi-modèles (#15, #19) : NumPy seul, utilisable dans `infer.py` (pas de torch).

Les modèles CTC d'architectures différentes ne placent pas leurs pics au même instant : moyenner leurs log-probs trame par
trame détruit le décodage (mesuré : val_mix > 30 %). On rescore plutôt des hypothèses complètes : le professeur + LM
proposent un N-best (pyctcdecode `decode_beams`), et chaque hypothèse reçoit la log-probabilité CTC exacte (algorithme
forward) sous chaque modèle, quel que soit son nombre de trames par seconde.

    score(h) = (score LM + bonus de mots, tel que donné par pyctcdecode) + Σ_m w_m · log P_m(h)

Mesuré sur la validation (professeur Omnilingual 300M + élève Zipformer small, 16-best, w = 0,5 / 0,5) :
val_mix 9,94 % → 9,70 %, Zindi 0,0895 → 0,0876.
"""
from __future__ import annotations

import numpy as np

NEG = -1e30


def ctc_logprob(lp: np.ndarray, labels) -> float:
    """log P(labels | lp) par l'algorithme forward CTC (blank = 0). lp : (T, V) log-probabilités."""
    lp = np.asarray(lp, dtype=np.float32)
    labels = list(labels)
    T, L = lp.shape[0], len(labels)
    if L == 0:
        return float(lp[:, 0].sum())
    ext = np.zeros(2 * L + 1, dtype=np.int64)
    ext[1::2] = labels
    S = len(ext)
    if T < L:
        return NEG
    skip = np.zeros(S, dtype=bool)
    skip[3::2] = ext[3::2] != ext[1:-2:2]      # s-2 → s permis entre deux étiquettes différentes
    a = np.full(S, NEG)
    a[0], a[1] = lp[0, 0], lp[0, ext[1]]
    for t in range(1, T):
        p1 = np.concatenate(([NEG], a[:-1]))
        p2 = np.where(skip, np.concatenate(([NEG, NEG], a[:-2])), NEG)
        m = np.maximum(np.maximum(a, p1), p2)
        a = m + np.log(np.exp(a - m) + np.exp(p1 - m) + np.exp(p2 - m)) + lp[t, ext]
    m = max(a[-1], a[-2])
    return float(m + np.log(np.exp(a[-1] - m) + np.exp(a[-2] - m)))


def rescore(beams, logprobs: list[np.ndarray], weights: list[float], index: dict[str, int], nbest: int = 16,
            extra=None) -> str:
    """beams : sortie de `decoder.decode_beams(...)` du professeur. logprobs / weights : un par modèle.
    index : symbole → indice du vocabulaire CTC (blank = 0). extra : score ajouté à chaque hypothèse de beams[:nbest]
    (ex. LM LSTM, #20), dans le même ordre. Renvoie la meilleure transcription."""
    best, best_score = "", -np.inf
    for k, b in enumerate(beams[:nbest]):
        text = " ".join(b[0].split())
        lm_part = b[-1] - b[-2]                 # combined_score - logit_score : LM + bonus de mots
        ids = [index[c] for c in text if c in index]
        s = lm_part + sum(w * ctc_logprob(lp, ids) for lp, w in zip(logprobs, weights) if w)
        if extra is not None:
            s += float(extra[k])
        if s > best_score:
            best, best_score = text, s
    return best
