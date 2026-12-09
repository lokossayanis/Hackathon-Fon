"""LM LSTM de mots en NumPy (#20) : rescorage des N-best dans `infer.py`, sans torch.

Appris par `scripts/lm/train_lstm_lm.py` sur le même texte que le LM KenLM (`target` : mots tonals en NFD). Sur
val_general, perplexité 25,9 contre 38,6 pour le KenLM 4-gram (mêmes positions, mots du vocabulaire du LSTM).

    log P(phrase) = Σ log P(mot | mots précédents) + log P(</s>)       (log népérien ; mot inconnu → <unk>)

Le rescorage ajoute w · log P(phrase) + bonus · nombre de mots au score de chaque hypothèse (voir `infer.py`,
`decoder.rescore.routes.<route>.lstm`). Poids stockés en fp16 dans un .npz (≈ 15 Mo pour 2 × 512 et 6 126 mots),
calculs en fp32. Déterministe : même liste d'hypothèses → mêmes scores.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<s>", "</s>", "<unk>"]


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))   # = 1 / (1 + exp(-x)), sans dépassement


def save_npz(path, vocab, emb, out_b, layers, dtype=np.float16):
    """vocab : liste de mots (SPECIALS en tête) ; emb : (V, H), liée à la couche de sortie ; out_b : (V,) ;
    layers : [(w_ih (4H, In), w_hh (4H, H), b_ih + b_hh (4H,))], ordre des portes de torch.nn.LSTM (i, f, g, o)."""
    assert list(vocab[:4]) == SPECIALS, "le vocabulaire doit commencer par <pad> <s> </s> <unk>"
    arrays = {"vocab": np.array(vocab), "emb": np.asarray(emb, dtype), "out_b": np.asarray(out_b, dtype),
              "layers": np.array(len(layers))}
    for k, (w_ih, w_hh, b) in enumerate(layers):
        arrays[f"w_ih{k}"] = np.asarray(w_ih, dtype)
        arrays[f"w_hh{k}"] = np.asarray(w_hh, dtype)
        arrays[f"b{k}"] = np.asarray(b, dtype)
    np.savez(path, **arrays)


class LstmLM:
    def __init__(self, path: str | Path):
        z = np.load(path, allow_pickle=False)
        self.vocab = [str(w) for w in z["vocab"]]
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.emb = z["emb"].astype(np.float32)                       # (V, H)
        self.emb_t = np.ascontiguousarray(self.emb.T)                 # (H, V) pour la couche de sortie
        self.out_b = z["out_b"].astype(np.float32)
        self.layers = [(np.ascontiguousarray(z[f"w_ih{k}"].astype(np.float32).T),     # (In, 4H)
                        np.ascontiguousarray(z[f"w_hh{k}"].astype(np.float32).T),     # (H, 4H)
                        z[f"b{k}"].astype(np.float32))
                       for k in range(int(z["layers"]))]
        self.hidden = self.layers[0][1].shape[0]

    def encode(self, text: str) -> list[int]:
        return [BOS] + [self.index.get(w, UNK) for w in text.split()] + [EOS]

    def score(self, texts: list[str]) -> np.ndarray:
        """log P(phrase) pour chaque texte (mots séparés par des espaces) : tableau (len(texts),) float64."""
        if not texts:
            return np.zeros(0)
        seqs = [self.encode(t) for t in texts]
        B, T = len(seqs), max(map(len, seqs))
        x = np.zeros((B, T), np.int64)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = s
        h = [np.zeros((B, self.hidden), np.float32) for _ in self.layers]
        c = [np.zeros((B, self.hidden), np.float32) for _ in self.layers]
        total = np.zeros(B)
        rows = np.arange(B)
        for t in range(T - 1):
            inp = self.emb[x[:, t]]
            for k, (w_ih, w_hh, b) in enumerate(self.layers):
                g = inp @ w_ih + h[k] @ w_hh + b
                i_g, f_g, c_g, o_g = np.split(g, 4, axis=1)
                c[k] = _sigmoid(f_g) * c[k] + _sigmoid(i_g) * np.tanh(c_g)
                h[k] = _sigmoid(o_g) * np.tanh(c[k])
                inp = h[k]
            logits = inp @ self.emb_t + self.out_b
            m = logits.max(1)
            lse = m + np.log(np.exp(logits - m[:, None]).sum(1))
            tgt = x[:, t + 1]
            total += np.where(tgt != PAD, logits[rows, tgt] - lse, 0.0)
        return total
