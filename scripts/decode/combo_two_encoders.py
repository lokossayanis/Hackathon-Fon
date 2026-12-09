#!/usr/bin/env python
"""Combinaison 300M + w2v-BERT à partir des log-probs déjà calculées (#59, #62, référence pour `infer.py` à 2 encodeurs, #19).

C'est le calcul exact du 0,0779 sur Zindi (`--bible w2v`) et du routage retenu au #62 (`--bible eleve`, par défaut).

Pour chaque extrait, selon sa route :

  général : chaque modèle (300M, w2v-BERT) fait son propre beam pyctcdecode avec le LM général (beam 64, alpha 0,7,
            beta 2,0), une fois avec prune_history=False et une fois avec True ; on garde les 16 premières hypothèses de
            chacune des 4 listes, on les réunit sans doublons (texte normalisé par " ".join(t.split())), puis
              score(h) = lm(h) + 0,75 · log P_300M(h) + 0,75 · log P_w2v(h)
  Bible, --bible eleve : N-best du 300M seul (mêmes 2 listes de 16), LM Bible (alpha 1,1, beta 3,0), puis
              score(h) = lm(h) + 1,0 · log P_300M(h) + 0,5 · log P_élève(h)        (= le système livré actuel)
  Bible, --bible w2v   : union des deux modèles comme pour le général, LM Bible, puis
              score(h) = lm(h) + 1,0 · log P_300M(h) + 0,25 · log P_w2v(h) + 1,0 · n_syllabes(h)

  lm(h) = combined_score − logit_score de pyctcdecode (LM pondéré par alpha + bonus de mots beta) ;
  log P_m(h) = log-probabilité CTC exacte de h sous le modèle m (`fongbe_asr.rescore.ctc_logprob`, indépendante du
  nombre de trames par seconde : 50 pour le 300M, 25 pour le w2v-BERT) ; n_syllabes(h) = len(syllabify(h).split()).

Validation (`--split val`) : route = vrai split (val_general / val_bible), LM du train seul (data/lm/models/*.bin).
Chiffres de référence (log-probs fp32 de Kaggle, vérifiés le 29/11, ≈ 4 min 30 s sur 12 processus) :
  --bible eleve : val_general 11,26 %, val_bible 3,20 %, val_mix 8,58 %
  --bible w2v   : val_general 11,26 %, val_bible 3,33 %, val_mix 8,62 %
Ce sont des chiffres réglés sur la validation ; en validation croisée par voix (#62), le général est à 11,49 %.
Test (`--split test`) : route donnée par le routeur (configs/router.json), LM train + validation (models/lm/final_*).

    python scripts/decode/combo_two_encoders.py --split val
    python scripts/decode/combo_two_encoders.py --split test --output outputs/combo/submission.csv
    # autres encodeurs (ex. pari A, #61) :
    python scripts/decode/combo_two_encoders.py --split test --omni outputs/omni300m_pariA --w2v outputs/w2vbert_run2c --output ...
    # LM LSTM sur la route générale (#20) : + 0,4 · log P_LSTM (bonus par mot 0) ; .npz de scripts/lm/train_lstm_lm.py,
    # appris sur le train seul pour --split val, sur train + validation pour --split test :
    python scripts/decode/combo_two_encoders.py --split val --lstm runs/lstm_lm/general_train.npz

Log-probs attendues (hors git) : outputs/omni300m_avg12/{val,test}_logprobs.npz, outputs/w2vbert_aug/{val,test}_logprobs.npz,
outputs/student_logits/{val_general,val_bible,test}.npz, toutes sur l'ordre de configs/vocab.json (blank = 0).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import wave
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "official")]
from fongbe_asr.metric import edit_distance  # noqa: E402
from fongbe_asr.rescore import ctc_logprob  # noqa: E402
from syllabify import syllabify  # noqa: E402

BEAM, NBEST = 64, 16
LM = {  # route : (LM validation, unigrammes validation, LM test, unigrammes test, alpha, beta)
    "general": ("data/lm/models/general.words.4gram.bin", "data/lm/general.unigrams.txt",
                "models/lm/final_general4.arpa", "models/lm/final_general4.unigrams.txt", 0.7, 2.0),
    "bible": ("data/lm/models/bible.words.4gram.bin", "data/lm/bible.unigrams.txt",
              "models/lm/final_bible4.arpa", "models/lm/final_bible4.unigrams.txt", 1.1, 3.0),
}
# (route, --bible) : (modèles qui proposent des hypothèses, poids 300M, poids w2v, poids élève, poids par syllabe)
SCORING = {
    ("general", "eleve"): (("a", "b"), 0.75, 0.75, 0.0, 0.0),
    ("general", "w2v"): (("a", "b"), 0.75, 0.75, 0.0, 0.0),
    ("bible", "eleve"): (("a",), 1.0, 0.0, 0.5, 0.0),
    ("bible", "w2v"): (("a", "b"), 1.0, 0.25, 0.0, 1.0),
}
VAL = {"general": "val_general", "bible": "val_bible"}
_G: dict = {}


def _init(vocab, split, bible, lstm=None):
    from pyctcdecode import build_ctcdecoder
    k = 0 if split == "val" else 2
    _G["index"] = {t: i for i, t in enumerate(vocab)}
    _G["bible"] = bible
    _G["lstm"] = None
    if lstm:
        from fongbe_asr.lstm_lm import LstmLM
        _G["lstm"] = (LstmLM(ROOT / lstm[0]), lstm[1], lstm[2])
    _G["dec"] = {r: build_ctcdecoder([""] + vocab[1:], kenlm_model_path=str(ROOT / v[k]), alpha=v[4], beta=v[5],
                                     unigrams=(ROOT / v[k + 1]).read_text(encoding="utf-8").split())
                 for r, v in LM.items()}


def best_hypothesis(route, lps):
    """lps : {"a": log-probs 300M, "b": w2v-BERT, "s": élève (si la route l'utilise)}, (T, 36) chacune."""
    sources, wa, wb, ws, wl = SCORING[(route, _G["bible"])]
    dec = _G["dec"][route]
    hyps = {}
    for m in sources:
        for ph in (False, True):
            for bm in dec.decode_beams(lps[m], beam_width=BEAM, prune_history=ph)[:NBEST]:
                hyps.setdefault(" ".join(bm[0].split()), bm[-1] - bm[-2])
    extra = dict.fromkeys(hyps, 0.0)
    if route == "general" and _G["lstm"]:          # LM LSTM (#20) : + poids · log P_LSTM + bonus par mot
        lstm, w_lstm, bonus = _G["lstm"]
        texts = list(hyps)
        for text, v in zip(texts, lstm.score(texts)):
            extra[text] = w_lstm * v + bonus * len(text.split())
    best, best_score = "", -np.inf
    for text, lm in hyps.items():
        ids = [_G["index"][c] for c in text if c in _G["index"]]
        s = lm + extra[text] + sum(w * ctc_logprob(lps[m], ids) for m, w in (("a", wa), ("b", wb), ("s", ws)) if w)
        if wl:
            s += wl * len(syllabify(text).split())
        if s > best_score:
            best, best_score = text, s
    return best


def _work(job):
    key, route, lps = job
    return key, route, best_hypothesis(route, {m: lp.astype(np.float32) for m, lp in lps.items()})


def load(paths):
    out = {}
    for p in paths:
        z = np.load(ROOT / p)
        out.update({k: z[k] for k in z.files})
    return out


def read_wav(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def decode_all(jobs, vocab, split, bible, workers, lstm=None):
    with get_context("fork").Pool(workers, initializer=_init, initargs=(vocab, split, bible, lstm)) as pool:
        return {k: (r, t) for k, r, t in pool.imap_unordered(_work, jobs, chunksize=8)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--bible", choices=["eleve", "w2v"], default="eleve")
    ap.add_argument("--output", type=Path, help="soumission ID,Target (test seulement)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--w2v", default="outputs/w2vbert_aug", help="dossier des log-probs du w2v-BERT")
    ap.add_argument("--omni", default="outputs/omni300m_avg12", help="dossier des log-probs du 300M")
    ap.add_argument("--lstm", help="LM LSTM .npz (#20) pour la route générale ; train seul en val, train + val en test")
    ap.add_argument("--lstm-weight", type=float, default=0.4)
    ap.add_argument("--lstm-word-bonus", type=float, default=0.0)
    a = ap.parse_args()
    vocab = json.loads((ROOT / "configs/vocab.json").read_text(encoding="utf-8"))
    A = load([f"{a.omni}/{a.split}_logprobs.npz"])
    B = load([f"{a.w2v}/{a.split}_logprobs.npz"])
    S = load(["outputs/student_logits/val_general.npz", "outputs/student_logits/val_bible.npz"] if a.split == "val"
             else ["outputs/student_logits/test.npz"]) if a.bible == "eleve" else {}

    def lps(k, route):
        return {"a": A[k], "b": B[k]} | ({"s": S[k]} if route == "bible" and a.bible == "eleve" else {})

    if a.split == "val":
        refs, routes = {}, {}
        for route, name in VAL.items():
            for line in open(ROOT / f"data/manifests/{name}.jsonl", encoding="utf-8"):
                d = json.loads(line)
                if syllabify(d["target"]).split():
                    refs[d["id"]], routes[d["id"]] = d["target"], route
    else:
        from fongbe_asr.router import Router
        router = Router.load(ROOT / "configs/router.json")
        rows = list(csv.DictReader(open(ROOT / "data/Test.csv", encoding="utf-8-sig")))
        routes = {r["id"]: router(read_wav(ROOT / "data" / r["audio_path"])) for r in rows}
        print(f"routeur : {sum(v == 'bible' for v in routes.values())} / {len(routes)} vers la Bible", flush=True)
    need = {r: (A, B, S) if r == "bible" and a.bible == "eleve" else (A, B) for r in LM}
    miss = [k for k, r in routes.items() if any(k not in X for X in need[r])]
    assert not miss, f"{len(miss)} extraits sans log-probs (ex. {miss[0]})"
    lstm = (a.lstm, a.lstm_weight, a.lstm_word_bonus) if a.lstm else None
    out = decode_all([(k, r, lps(k, r)) for k, r in routes.items()], vocab, a.split, a.bible, a.workers, lstm)

    if a.split == "val":
        res = {}
        for route, name in VAL.items():
            num = den = 0.0
            for k, (r, hyp) in out.items():
                if r != route:
                    continue
                ref = syllabify(refs[k]).split()
                n = len(ref)
                num += math.sqrt(n) * edit_distance(ref, syllabify(hyp).split()) / n
                den += math.sqrt(n)
            res[name] = num / den
        n_g, n_b = (sum(r == x for r in routes.values()) for x in ("general", "bible"))
        mix = (n_g * res["val_general"] + n_b * res["val_bible"]) / (n_g + n_b)
        print(f"--bible {a.bible} : val_general {res['val_general']:.4f}  val_bible {res['val_bible']:.4f}  "
              f"val_mix {mix:.4f}")
        return

    assert a.output, "--output obligatoire pour le test"
    ids = [r["ID"] for r in csv.DictReader(open(ROOT / "data/SampleSubmission.csv", encoding="utf-8-sig"))]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with open(a.output, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["ID", "Target"])
        w.writerows((i, syllabify(out[i][1])) for i in ids)
    rows = list(csv.DictReader(open(a.output, encoding="utf-8")))
    assert len(rows) == len(ids) and all(re.fullmatch(r"[a-zɔɖɛ1-5 ]*", r["Target"]) for r in rows), "format invalide"
    print(f"{a.output} : {len(rows)} lignes, {sum(not r['Target'] for r in rows)} vides, prêt pour Zindi")


if __name__ == "__main__":
    main()
