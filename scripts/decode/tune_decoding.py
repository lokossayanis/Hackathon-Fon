#!/usr/bin/env python
"""Règle le décodage beam search + LM (#20) sur des log-probs CTC de validation déjà calculées.

    PYTHONPATH=src python scripts/decode/tune_decoding.py --logprobs data/logits/val_logprobs.npz \
        --vocab configs/vocab.json --alphas 0.3 0.5 0.7 0.9 --betas 0 1 2 3 --beams 32 [--limit 600] [--jobs 8]

Les log-probs viennent soit du notebook Kaggle (modèle GPU fp32), soit de `infer.py --dump-logits` (système livré
int8). Chaque split est décodé avec son LM : `val_general` avec le LM général, `val_bible` avec le LM Bible (le
routeur envoie 100 % de val_bible vers le LM Bible et 0,04 % de val_general, cf. #16) ; `--cross` mesure aussi
val_bible avec le LM général, pour chiffrer l'apport du LM Bible. Métrique : `weighted_wer` (WER syllabique pondéré
par √n, métrique Zindi), val_mix = 68 % général + 32 % Bible. Le décodage est parallélisé (réglage hors ligne : la
contrainte 1 thread ne s'applique qu'au système livré). Résultats : `runs/tune/<nom>.json`.
"""
import argparse
import itertools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "official"))
from fongbe_asr.data import build_splits  # noqa: E402
from fongbe_asr.metric import score  # noqa: E402
from syllabify import syllabify  # noqa: E402

MIX = {"val_general": 6382 / 9407, "val_bible": 3025 / 9407}
LMS = {"general": ("data/lm/models/general.words.4gram.bin", "data/lm/general.unigrams.txt"),
       "bible": ("data/lm/models/bible.words.4gram.bin", "data/lm/bible.unigrams.txt")}

_W = {}  # état des processus fils : log-probs et décodeurs (construits une fois par processus)


def _init(lps, labels, lms):
    _W.update(lps=lps, labels=labels, lms=lms, dec={})


def _decode(job):
    from pyctcdecode import build_ctcdecoder
    lm, alpha, beta, beam, ids = job
    key = (lm, alpha, beta)
    if key not in _W["dec"]:
        if lm == "greedy":
            _W["dec"][key] = None
        else:
            path, uni = _W["lms"][lm]
            _W["dec"][key] = build_ctcdecoder(_W["labels"], kenlm_model_path=path, alpha=alpha, beta=beta,
                                              unigrams=Path(uni).read_text(encoding="utf-8").split())
    dec = _W["dec"][key]
    out = {}
    for i in ids:
        lp = _W["lps"][i]
        out[i] = greedy(lp, _W["labels"]) if dec is None else dec.decode(lp, beam_width=beam)
    return out


def greedy(lp, labels):
    s, prev = [], -1
    for k in lp.argmax(-1):
        if k != prev and k != 0:
            s.append(labels[k])
        prev = k
    return " ".join("".join(s).split())


def wer(refs, hyps):
    return score([(syllabify(refs[i]), syllabify(hyps.get(i, ""))) for i in refs])["weighted_wer"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--logprobs", required=True)
    ap.add_argument("--vocab", default="configs/vocab.json")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 0.7, 0.9])
    ap.add_argument("--betas", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    ap.add_argument("--beams", type=int, nargs="+", default=[32])
    ap.add_argument("--limit", type=int, help="nombre d'extraits par split (grille grossière)")
    ap.add_argument("--cross", action="store_true", help="décode aussi val_bible avec le LM général")
    ap.add_argument("--jobs", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--name", default="grid")
    a = ap.parse_args()

    vocab = json.loads((ROOT / a.vocab).read_text(encoding="utf-8"))
    labels = [""] + vocab[1:]
    splits, _ = build_splits(ROOT / "data")
    z = np.load(ROOT / a.logprobs)
    refs = {}
    for s in MIX:
        items = [u for u in splits[s] if u.id in z.files]
        refs[s] = {u.id: u.text for u in items[: a.limit] if u.text.strip()}
        print(f"{s} : {len(refs[s])} extraits avec log-probs (sur {len(splits[s])})")
    lps = {i: z[i].astype(np.float32) for r in refs.values() for i in r}
    lms = {k: (str(ROOT / p), str(ROOT / u)) for k, (p, u) in LMS.items()}

    plan = [("val_general", "general"), ("val_bible", "bible")] + ([("val_bible", "general")] if a.cross else [])
    configs = [("greedy", 0.0, 0.0, 0)] + [(lm, al, be, bm) for lm in ("general", "bible")
                                           for al, be, bm in itertools.product(a.alphas, a.betas, a.beams)]
    jobs, meta = [], []
    for split, lm in plan:
        ids = list(refs[split])
        chunks = [ids[k::a.jobs] for k in range(a.jobs)]
        for c in configs:
            if c[0] not in ("greedy", lm):
                continue
            for ch in chunks:
                jobs.append((c[0], c[1], c[2], c[3], ch)); meta.append((split, c))
    print(f"{len(jobs)} tâches sur {a.jobs} processus…")
    t0 = time.time()
    hyps = {}
    with mp.get_context("fork").Pool(a.jobs, initializer=_init, initargs=(lps, labels, lms)) as pool:
        for (split, c), out in zip(meta, pool.imap(_decode, jobs, chunksize=1)):
            hyps.setdefault((split, c), {}).update(out)

    rows = []
    for (split, c), h in hyps.items():
        rows.append({"split": split, "lm": c[0], "alpha": c[1], "beta": c[2], "beam": c[3],
                     "wer": round(wer(refs[split], h), 5)})
    best = {}
    for split, lm in plan:
        cand = [r for r in rows if r["split"] == split and r["lm"] == lm]
        best[f"{split}/{lm}"] = min(cand, key=lambda r: r["wer"])
        g = next(r for r in rows if r["split"] == split and r["lm"] == "greedy")
        print(f"{split:12s} glouton {g['wer']:.4f}  →  LM {lm} {best[f'{split}/{lm}']}")
    mix_g = sum(MIX[s] * next(r["wer"] for r in rows if r["split"] == s and r["lm"] == "greedy") for s in MIX)
    mix_b = MIX["val_general"] * best["val_general/general"]["wer"] + MIX["val_bible"] * best["val_bible/bible"]["wer"]
    print(f"val_mix : glouton {mix_g:.4f} → meilleur réglage {mix_b:.4f}  ({time.time() - t0:.0f} s)")

    out = ROOT / "runs/tune" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "n": {s: len(r) for s, r in refs.items()}, "val_mix_greedy": mix_g,
                               "val_mix_best": mix_b, "best": best, "rows": sorted(rows, key=lambda r: (r["split"], r["wer"]))},
                              indent=1), encoding="utf-8")
    print(f"→ {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
