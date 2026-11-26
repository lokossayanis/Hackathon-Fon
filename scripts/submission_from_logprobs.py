#!/usr/bin/env python
"""Soumission (ou prédictions de validation) à partir de log-probs CTC déjà calculées (#18, #19).

C'est la chaîne qui a donné Zindi 0,0856 : beam 64 + LM KenLM mots (général / Bible selon le routeur), union des N-best
`prune_history` False + True, rescorage CTC avec l'élève (`fongbe_asr.rescore`).

    # validation (mesure, LM appris sur le train seul) :
    PYTHONPATH=src python scripts/submission_from_logprobs.py --split val \
        --teacher outputs/omni300m_aug/val_logprobs.npz \
        --student outputs/student_logits/val_general.npz outputs/student_logits/val_bible.npz \
        --lm-general data/lm/models/general.words.4gram.bin --unigrams-general data/lm/general.unigrams.txt \
        --lm-bible data/lm/models/bible.words.4gram.bin --unigrams-bible data/lm/bible.unigrams.txt \
        --output outputs/val_preds.csv
    # test (soumission, LM appris sur train + val) :
    PYTHONPATH=src python scripts/submission_from_logprobs.py --split test \
        --teacher outputs/omni300m_aug/test_logprobs.npz --student outputs/student_logits/test.npz \
        --lm-general ... --lm-bible ... --output outputs/submission.csv

En validation, val_general passe par le LM général et val_bible par le LM Bible (le routeur les sépare à 100 %) ; sur le
test, le routeur `configs/router.json` choisit par extrait (lecture des WAV de `data/Test.csv`). Sortie validation :
`id, transcription` (à passer à `scripts/evaluate.py`) ; sortie test : `ID, Target` syllabifié, ordre de
SampleSubmission, UTF-8. Les log-probs de l'élève doivent être dans l'ordre des colonnes du professeur (export de Raoul).
"""
import argparse
import csv
import json
import re
import sys
import wave
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "official")]
from fongbe_asr.rescore import ctc_logprob  # noqa: E402

_G = {}


def upsample(student, frames):
    """Élève 25 trames/s → cadence du professeur (≈ 50/s), seulement pour que les deux aient la même longueur."""
    s = np.repeat(student, 2, axis=0)
    if len(s) < frames:
        s = np.concatenate([s, np.repeat(s[-1:], frames - len(s), axis=0)])
    return s[:frames]


def _init(vocab, lms, beam, nbest):
    from pyctcdecode import build_ctcdecoder
    labels = ["" if t == "<blank>" else t for t in vocab]
    _G.update(index={t: i for i, t in enumerate(vocab)}, beam=beam, nbest=nbest, dec={
        name: build_ctcdecoder(labels, kenlm_model_path=path, alpha=alpha, beta=beta,
                               unigrams=Path(uni).read_text(encoding="utf-8").split())
        for name, (path, uni, alpha, beta) in lms.items()})


def _work(job):
    """N-best (union prune False + True) avec, pour chaque hypothèse : (texte, part LM, CTC professeur, CTC élève)."""
    key, route, lt, ls = job
    lt = lt.astype(np.float32)
    ls = None if ls is None else ls.astype(np.float32)
    hyps = {}
    for prune in (False, True):
        for b in _G["dec"][route].decode_beams(lt, beam_width=_G["beam"], prune_history=prune)[: _G["nbest"]]:
            text = " ".join(b[0].split())
            if text in hyps:
                continue
            ids = [_G["index"][c] for c in text if c in _G["index"]]
            hyps[text] = (b[-1] - b[-2], ctc_logprob(lt, ids), ctc_logprob(ls, ids) if ls is not None else 0.0)
    return key, hyps


def load_npz(paths):
    out = {}
    for p in paths:
        z = np.load(p)
        out.update({k: z[k] for k in z.files})       # chargé en mémoire : un .npz partagé entre processus se corrompt
    return out


def read_wav(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--teacher", nargs="+", required=True)
    ap.add_argument("--student", nargs="*", default=[])
    ap.add_argument("--vocab", default=str(ROOT / "configs/vocab.json"))
    ap.add_argument("--lm-general", required=True)
    ap.add_argument("--unigrams-general", required=True)
    ap.add_argument("--lm-bible", required=True)
    ap.add_argument("--unigrams-bible", required=True)
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--alpha-bible", type=float, default=1.1)
    ap.add_argument("--beta-bible", type=float, default=3.0)
    ap.add_argument("--beam", type=int, default=64)
    ap.add_argument("--nbest", type=int, default=16)
    ap.add_argument("--student-weight", type=float, default=0.3, help="0,3 : réglé sur la validation (plateau 0,25-0,5)")
    ap.add_argument("--router", default=str(ROOT / "configs/router.json"))
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    vocab = json.loads(Path(a.vocab).read_text(encoding="utf-8"))
    teacher, student = load_npz(a.teacher), load_npz(a.student)
    data = Path(a.data)
    if a.split == "val":
        routes = {}
        for split, route in (("val_general", "general"), ("val_bible", "bible")):
            for line in open(data / "manifests" / f"{split}.jsonl", encoding="utf-8"):
                routes[json.loads(line)["id"]] = route
    else:
        from fongbe_asr.router import Router
        router = Router.load(a.router)
        rows = list(csv.DictReader(open(data / "Test.csv", encoding="utf-8-sig")))
        routes = {r["id"]: router(read_wav(data / r["audio_path"])) for r in rows}
        print(f"routeur : {sum(v == 'bible' for v in routes.values())} / {len(routes)} extraits vers le LM Bible")
    missing = [k for k in routes if k not in teacher]
    if missing:
        sys.exit(f"{len(missing)} extraits sans log-probs du professeur (ex. {missing[0]})")

    lms = {"general": (a.lm_general, a.unigrams_general, a.alpha, a.beta),
           "bible": (a.lm_bible, a.unigrams_bible, a.alpha_bible, a.beta_bible)}
    jobs = [(k, r, teacher[k], upsample(student[k], len(teacher[k])) if k in student else None) for k, r in routes.items()]
    ws = a.student_weight if student else 0.0
    with Pool(a.jobs, initializer=_init, initargs=(vocab, lms, a.beam, a.nbest)) as pool:
        best = {}
        for key, hyps in pool.imap_unordered(_work, jobs, chunksize=8):
            best[key] = max(hyps, key=lambda t: hyps[t][0] + (1 - ws) * hyps[t][1] + ws * hyps[t][2]) if hyps else ""

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if a.split == "val":
            w.writerow(["id", "transcription"])
            w.writerows(sorted(best.items()))
        else:
            from syllabify import syllabify
            ids = [r["ID"] for r in csv.DictReader(open(data / "SampleSubmission.csv", encoding="utf-8-sig"))]
            w.writerow(["ID", "Target"])
            w.writerows((i, syllabify(best[i])) for i in ids)
    if a.split == "test":
        rows = list(csv.DictReader(open(out, encoding="utf-8")))
        assert len(rows) == len(ids) and all(re.fullmatch(r"[a-zɔɖɛ1-5 ]*", r["Target"]) for r in rows), "format invalide"
        print(f"{out} : {len(rows)} lignes, {sum(not r['Target'] for r in rows)} vides, UTF-8, prêt pour Zindi")
    else:
        print(f"{out} : {len(best)} extraits → PYTHONPATH=src python scripts/evaluate.py --predictions {out}")


if __name__ == "__main__":
    main()
