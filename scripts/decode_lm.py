#!/usr/bin/env python
"""Décodage CTC beam search + LM KenLM (pyctcdecode) des log-probabilités enregistrées sur Kaggle (#10).

    PYTHONPATH=src python scripts/decode_lm.py --logprobs val_logprobs.npz --vocab fongbe_vocab.json \
        --lm models/lm/train4.arpa --alpha 0.5 --beta 1.0 --beam 32 --output preds.csv [--grid] [--jobs 8]

Sortie : CSV `id, transcription` (texte tonal brut) à évaluer avec scripts/evaluate.py.
--grid : balaie alpha × beta sur un sous-échantillon et affiche le WER val_mix de chaque couple.
"""
import argparse
import csv
import itertools
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from fongbe_asr import omni

_DEC = None


def _init(labels, lm, unigrams, alpha, beta):
    global _DEC
    from pyctcdecode import build_ctcdecoder
    _DEC = build_ctcdecoder(labels, kenlm_model_path=lm, unigrams=unigrams, alpha=alpha, beta=beta)


def _decode(args):
    key, lp, beam = args
    return key, " ".join(_DEC.decode(lp.astype(np.float32), beam_width=beam).split())


def decode_all(items, labels, lm, unigrams, alpha, beta, beam, jobs):
    with Pool(jobs, initializer=_init, initargs=(labels, lm, unigrams, alpha, beta)) as pool:
        return dict(pool.imap_unordered(_decode, [(k, v, beam) for k, v in items], chunksize=16))


def unigrams_of(arpa):
    out, inside = [], False
    with open(arpa, encoding="utf-8") as f:
        for line in f:
            if line.startswith("\\1-grams:"):
                inside = True
                continue
            if inside:
                if line.startswith("\\"):
                    break
                p = line.rstrip("\n").split("\t")
                if len(p) >= 2 and p[1] not in ("<s>", "</s>", "<unk>"):
                    out.append(p[1])
    return out


def write(preds, path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "transcription"])
        w.writerows(sorted(preds.items()))


def evaluate(path, manifests):
    r = subprocess.run([sys.executable, "scripts/evaluate.py", "--predictions", str(path), "--manifests", manifests],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "src"})
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logprobs", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--lm")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--beam", type=int, default=32)
    ap.add_argument("--output", required=True)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--alphas", default="0.2,0.4,0.6,0.8,1.0")
    ap.add_argument("--betas", default="0,1,2,3")
    ap.add_argument("--manifests", default="data/manifests")
    a = ap.parse_args()

    vocab = omni.load_vocab(a.vocab)
    labels = ["" if t == omni.BLANK else t for t in vocab]
    data = np.load(a.logprobs)
    items = [(k, data[k]) for k in data.files]
    unigrams = unigrams_of(a.lm) if a.lm else None

    if a.grid:
        for alpha, beta in itertools.product(map(float, a.alphas.split(",")), map(float, a.betas.split(","))):
            preds = decode_all(items, labels, a.lm, unigrams, alpha, beta, a.beam, a.jobs)
            write(preds, a.output)
            mix = [l for l in evaluate(a.output, a.manifests).splitlines() if "val_mix" in l or "WER pondéré" in l]
            print(f"alpha {alpha:.2f} beta {beta:.1f} | " + " | ".join(s.split("TER")[0].strip() for s in mix), flush=True)
        return
    preds = decode_all(items, labels, a.lm, unigrams, a.alpha, a.beta, a.beam, a.jobs)
    write(preds, a.output)
    print(f"{len(preds)} extraits → {a.output}")


if __name__ == "__main__":
    main()
