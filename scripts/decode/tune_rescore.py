#!/usr/bin/env python
"""Règle le rescorage N-best (#20) : poids professeur / élève / LM syllabes / bonus de longueur, par split.

    PYTHONPATH=src python scripts/decode/tune_rescore.py --teacher data/logits/val_logprobs.npz \
        --student data/student/logprobs/val_general.npz data/student/logprobs/val_bible.npz --name prof18k [--jobs 11]

Étape 1 (mise en cache dans `runs/rescore/<nom>.pkl`, relancée seulement avec `--rebuild`) : pour chaque extrait de
validation, union des N-best du beam + LM (`prune_history` false et true, comme `infer.py` en mode "both" ; avec
`--student-beams`, aussi ceux du beam + LM sur les log-probs de l'élève), et pour
chaque hypothèse : score LM de pyctcdecode, log P_CTC sous le professeur et sous l'élève (`fongbe_asr.rescore`), score
d'un LM de syllabes KenLM (unité de la métrique), nombre de syllabes, et sa contribution exacte au `weighted_wer`.

Étape 2 : grille de poids, par split (val_general avec le LM général, val_bible avec le LM Bible) :

    score(h) = LM_mots + w_prof · log P_prof + w_élève · log P_élève + w_syl · ln(10) · LM_syl + w_len · n_syllabes

Le choix est vérifié par validation croisée en 2 moitiés (réglé sur une moitié, mesuré sur l'autre) pour ne pas
surestimer le gain. Affiche aussi l'oracle (meilleure hypothèse du N-best) et le résultat dans `runs/rescore/<nom>.json`.
"""
import argparse
import itertools
import json
import math
import multiprocessing as mp
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "official"))
from fongbe_asr.data import build_splits  # noqa: E402
from fongbe_asr.metric import edit_distance  # noqa: E402
from fongbe_asr.rescore import ctc_logprob  # noqa: E402
from syllabify import syllabify  # noqa: E402

MIX = {"val_general": 6382 / 9407, "val_bible": 3025 / 9407}
LM = {"val_general": ("data/lm/models/general.words.4gram.bin", "data/lm/general.unigrams.txt", 0.7, 2.0, "general"),
      "val_bible": ("data/lm/models/bible.words.4gram.bin", "data/lm/bible.unigrams.txt", 1.1, 3.0, "bible")}
FEATS = ("lm", "t", "s", "syl", "nsyl")

_W = {}


def _init(T, S, refs, vocab, beam, nbest, syl_order, student_beams):
    _W.update(T=T, S=S, refs=refs, vocab=vocab, beam=beam, nbest=nbest, syl_order=syl_order,
              student_beams=student_beams, dec={}, syl={})


def _work(job):
    import kenlm
    from pyctcdecode import build_ctcdecoder
    split, ids = job
    if split not in _W["dec"]:
        p, u, a, b, corpus = LM[split]
        _W["dec"][split] = build_ctcdecoder([""] + _W["vocab"][1:], kenlm_model_path=str(ROOT / p), alpha=a, beta=b,
                                            unigrams=(ROOT / u).read_text(encoding="utf-8").split())
        _W["syl"][split] = kenlm.Model(str(ROOT / f"data/lm/models/{corpus}.syl.{_W['syl_order']}gram.bin"))
    dec, syl_lm = _W["dec"][split], _W["syl"][split]
    index = {t: i for i, t in enumerate(_W["vocab"])}
    out = {}
    for i in ids:
        lt, ls = _W["T"][i].astype(np.float32), _W["S"][i].astype(np.float32)
        ref = syllabify(_W["refs"][i]).split()
        n = len(ref)
        beams, seen = [], set()
        sources = [lt, ls] if _W["student_beams"] else [lt]     # l'élève propose aussi ses hypothèses
        for lp, ph in itertools.product(sources, (False, True)):
            for bm in dec.decode_beams(lp, beam_width=_W["beam"], prune_history=ph)[:_W["nbest"]]:
                text = " ".join(bm[0].split())
                if text not in seen:
                    seen.add(text)
                    beams.append((text, bm[-1] - bm[-2]))
        rows, errs, texts = [], [], []
        for text, lm in beams:
            ids_ = [index[c] for c in text if c in index]
            syl = syllabify(text)
            rows.append((lm, ctc_logprob(lt, ids_), ctc_logprob(ls, ids_), syl_lm.score(syl, bos=True, eos=True),
                         len(syl.split())))
            errs.append(math.sqrt(n) * edit_distance(ref, syl.split()) / n)
            texts.append(text)
        out[i] = {"x": np.array(rows, dtype=np.float64), "err": np.array(errs), "w": math.sqrt(n), "texts": texts}
    return out


def build_cache(a, path):
    vocab = json.loads((ROOT / a.vocab).read_text(encoding="utf-8"))
    splits, _ = build_splits(ROOT / "data")
    zt = np.load(ROOT / a.teacher)
    T = {k: zt[k] for k in zt.files}
    S = {}
    for f in a.student:
        zs = np.load(ROOT / f)
        S.update({k: zs[k] for k in zs.files})
    refs = {s: dict(list({u.id: u.text for u in splits[s] if u.id in T and u.id in S and syllabify(u.text).split()}
                         .items())[:a.limit]) for s in MIX}
    print({s: len(r) for s, r in refs.items()}, "extraits", flush=True)
    jobs = [(s, list(r)[j::a.jobs * 4]) for s, r in refs.items() for j in range(a.jobs * 4)]
    cache = {s: {} for s in MIX}
    allrefs = {i: t for r in refs.values() for i, t in r.items()}
    with mp.get_context("fork").Pool(a.jobs, initializer=_init,
                                     initargs=(T, S, allrefs, vocab, a.beam, a.nbest, a.syl_order, a.student_beams)) as pool:
        for (s, _), out in zip(jobs, pool.imap(_work, jobs)):
            cache[s].update(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(cache))
    return cache


def evaluate(utts, w):
    """weighted_wer de la sélection argmax(x · w) sur une liste d'extraits."""
    num = den = 0.0
    for u in utts:
        k = int(np.argmax(u["x"] @ w))
        num += u["err"][k]
        den += u["w"]
    return num / den


def weights(wt, ws, wsyl, wlen):
    return np.array([1.0, wt, ws, wsyl * math.log(10), wlen])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", nargs="+", required=True)
    ap.add_argument("--vocab", default="configs/vocab.json")
    ap.add_argument("--beam", type=int, default=64)
    ap.add_argument("--nbest", type=int, default=16)
    ap.add_argument("--syl-order", type=int, default=4)
    ap.add_argument("--wt", type=float, nargs="+", default=[0.5, 0.75, 1.0, 1.5])
    ap.add_argument("--ws", type=float, nargs="+", default=[0.0, 0.2, 0.3, 0.5, 0.75, 1.0])
    ap.add_argument("--wsyl", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0])
    ap.add_argument("--wlen", type=float, nargs="+", default=[-1.0, 0.0, 1.0, 2.0])
    ap.add_argument("--jobs", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--name", default="rescore")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--limit", type=int, help="extraits par split (essai rapide)")
    ap.add_argument("--student-beams", action="store_true",
                    help="ajoute au N-best les hypothèses du beam + LM sur les log-probs de l'élève")
    a = ap.parse_args()

    path = ROOT / "runs/rescore" / f"{a.name}.pkl"
    cache = pickle.loads(path.read_bytes()) if path.exists() and not a.rebuild else build_cache(a, path)
    grid = list(itertools.product(a.wt, a.ws, a.wsyl, a.wlen))
    res = {"args": vars(a), "splits": {}}
    for s in MIX:
        utts = [cache[s][i] for i in sorted(cache[s])]
        halves = [utts[0::2], utts[1::2]]
        den = sum(u["w"] for u in utts)
        top1 = evaluate(utts, np.array([1.0, 0, 0, 0, 0]))   # LM mots seul, sans score acoustique (repère bas)
        oracle = sum(u["err"].min() for u in utts) / den
        ref05 = evaluate(utts, weights(0.5, 0.5, 0, 0))
        ref1 = evaluate(utts, weights(1.0, 0.5, 0, 0))
        full = {g: evaluate(utts, weights(*g)) for g in grid}
        best = min(full, key=full.get)
        # validation croisée : réglé sur une moitié, mesuré sur l'autre
        cv_num = 0.0
        cv_pick = []
        for k in (0, 1):
            g = min(grid, key=lambda g: evaluate(halves[k], weights(*g)))
            cv_pick.append(g)
            other = halves[1 - k]
            cv_num += evaluate(other, weights(*g)) * sum(u["w"] for u in other)
        cv = cv_num / den
        nb = np.mean([len(u["err"]) for u in utts])
        res["splits"][s] = {"n": len(utts), "nbest_moyen": round(float(nb), 1), "lm_seul": top1, "oracle": oracle,
                            "w_0.5_0.5": ref05, "w_1_0.5": ref1, "best": {"wer": full[best], "wt_ws_wsyl_wlen": best},
                            "cv": {"wer": cv, "picks": cv_pick}}
        print(f"{s:12s} N-best {nb:.1f}  LM seul {top1:.4f}  0,5/0,5 {ref05:.4f}  1/0,5 {ref1:.4f}  "
              f"meilleur {full[best]:.4f} {best}  validation croisée {cv:.4f} {cv_pick}  oracle {oracle:.4f}", flush=True)
    mix = lambda key: sum(MIX[s] * (res["splits"][s][key] if not isinstance(res["splits"][s][key], dict)  # noqa: E731
                                    else res["splits"][s][key]["wer"]) for s in MIX)
    res["val_mix"] = {k: mix(k) for k in ("lm_seul", "w_0.5_0.5", "w_1_0.5", "best", "cv", "oracle")}
    print("val_mix :", {k: round(v, 4) for k, v in res["val_mix"].items()})
    out = ROOT / "runs/rescore" / f"{a.name}.json"
    out.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(f"→ {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
