#!/usr/bin/env python
"""Entraîne le LM LSTM de mots du rescorage (#20) et l'exporte en .npz fp16 pour `infer.py` (`fongbe_asr.lstm_lm`).

    # mesure (texte du train seul, comme data/lm) :
    python scripts/lm/train_lstm_lm.py --text data/lm/general.words.txt --val data/lm/val_general.words.txt \
        --kenlm data/lm/models/general.words.4gram.bin --out runs/lstm_lm/general_train.npz
    # soumission (train + validation, comme data/lm_final) :
    python scripts/lm/train_lstm_lm.py --text data/lm_final/general.words.txt --out runs/lstm_lm/general_final.npz

Recette (9/12, mesurée sur val_general) : 2 couches LSTM de 512, embeddings liés à la sortie, mots vus au moins 2 fois
(6 126 mots), dropout 0,4, AdamW 2e-3 (OneCycle, 10 % de montée), lots de 64 phrases, 12 epochs, graine 0, ≈ 4 min sur
une RTX 4050. Perplexité val_general 25,9 contre 38,6 pour le KenLM 4-gram (mêmes positions : mots connus du LSTM et du
KenLM). Rescorage de l'union des N-best (300M + w2v-BERT) avec 0,4 · LSTM − 1 par mot : val_general 11,22 → ≈ 11,05 %
en validation croisée par voix.

Le script vérifie à la fin que le .npz relu par `LstmLM` (NumPy) donne les mêmes log-probs que le modèle torch.
"""
import argparse
import collections
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fongbe_asr.lstm_lm import SPECIALS, LstmLM, save_npz  # noqa: E402


class WordLSTM(nn.Module):
    def __init__(self, vocab_size, hidden, layers, dropout):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden)
        self.rnn = nn.LSTM(hidden, hidden, layers, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, vocab_size)
        self.out.weight = self.emb.weight

    def forward(self, x):
        h, _ = self.rnn(self.drop(self.emb(x)))
        return self.out(self.drop(h))


def read(path):
    return [l.split() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def batches(data, enc, size, shuffle, device):
    order = list(range(len(data)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), size):
        b = [enc(data[j]) for j in order[i:i + size]]
        x = torch.zeros(len(b), max(map(len, b)), dtype=torch.long)
        for k, s in enumerate(b):
            x[k, :len(s)] = torch.tensor(s)
        yield x.to(device)


@torch.no_grad()
def token_logprobs(model, data, enc, device):
    """log-probs (népériens) de chaque mot puis de </s>, phrase par phrase."""
    model.eval()
    out = []
    for x in batches(data, enc, 256, False, device):
        lp = torch.log_softmax(model(x[:, :-1]).float(), -1).gather(-1, x[:, 1:, None])[..., 0]
        for k in range(x.size(0)):
            out.append(lp[k, :int((x[k] != 0).sum()) - 1].cpu().numpy())
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--text", required=True, help="une phrase par ligne, mots tonals (sortie de build_corpus.py)")
    ap.add_argument("--val", help="texte de validation pour la perplexité")
    ap.add_argument("--kenlm", help="LM KenLM à comparer sur les mêmes positions (avec --val)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = read(a.text)
    counts = collections.Counter(w for s in train for w in s)
    vocab = SPECIALS + sorted(w for w, c in counts.items() if c >= a.min_count)
    index = {w: i for i, w in enumerate(vocab)}
    enc = lambda s: [1] + [index.get(w, 3) for w in s] + [2]  # noqa: E731
    random.shuffle(train)
    model = WordLSTM(len(vocab), a.hidden, a.layers, a.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{len(train)} phrases, {len(vocab)} mots, {n_params / 1e6:.2f} M paramètres, {device}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(train) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for ep in range(a.epochs):
        tot = n = 0.0
        for x in batches(train, enc, a.batch, True, device):
            logits = model(x[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, len(vocab)), x[:, 1:].reshape(-1), ignore_index=0)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item(), n + 1
        print(f"epoch {ep + 1}/{a.epochs} perte {tot / n:.3f} ({time.time() - t0:.0f} s)", flush=True)

    model.eval().cpu()
    sd = {k: v.numpy() for k, v in model.state_dict().items()}
    layers = [(sd[f"rnn.weight_ih_l{k}"], sd[f"rnn.weight_hh_l{k}"], sd[f"rnn.bias_ih_l{k}"] + sd[f"rnn.bias_hh_l{k}"])
              for k in range(a.layers)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_npz(a.out, vocab, sd["emb.weight"], sd["out.bias"], layers)
    report = {"text": a.text, "sentences": len(train), "vocab": len(vocab), "params_m": round(n_params / 1e6, 3),
              "npz_mb": round(a.out.stat().st_size / 1e6, 2), "hidden": a.hidden, "layers": a.layers,
              "min_count": a.min_count, "dropout": a.dropout, "epochs": a.epochs, "lr": a.lr, "seed": a.seed}

    # contrôles sur 64 phrases : 1) le code NumPy redonne torch à poids égaux (fp32) ; 2) effet du stockage en fp16
    check = [" ".join(s) for s in (read(a.val) if a.val else train)[:64]]
    ref = np.array([float(lp.sum()) for lp in token_logprobs(model, [s.split() for s in check], enc, "cpu")])
    tmp = a.out.with_name(a.out.stem + ".fp32-check.npz")
    save_npz(tmp, vocab, sd["emb.weight"], sd["out.bias"], layers, dtype=np.float32)
    report["numpy_vs_torch_fp32_max_abs"] = float(np.max(np.abs(LstmLM(tmp).score(check) - ref)))
    tmp.unlink()
    assert report["numpy_vs_torch_fp32_max_abs"] < 1e-3, report["numpy_vs_torch_fp32_max_abs"]
    report["fp16_vs_fp32_max_abs"] = float(np.max(np.abs(LstmLM(a.out).score(check) - ref)))

    if a.val:
        val = read(a.val)
        lps = token_logprobs(model, val, enc, "cpu")
        known, ken = [], []
        km = None
        if a.kenlm:
            import kenlm
            km = kenlm.Model(a.kenlm)
        for s, lp in zip(val, lps):
            kscores = list(km.full_scores(" ".join(s), bos=True, eos=True)) if km else [(0.0, 0, False)] * (len(s) + 1)
            for t, (lpk, _, oov) in enumerate(kscores):
                if oov or (t < len(s) and s[t] not in index):
                    continue
                known.append(lp[t])
                ken.append(lpk * math.log(10))
        report["val_positions"] = len(known)
        report["val_ppl_lstm"] = round(float(np.exp(-np.mean(known))), 2)
        if km:
            report["val_ppl_kenlm"] = round(float(np.exp(-np.mean(ken))), 2)
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
