#!/usr/bin/env python
"""Chronomètre le beam search CTC + KenLM sur 1 thread (issue #10) : pyctcdecode vs flashlight-text.

Sans modèle acoustique entraîné, on SIMULE ses sorties : pour chaque phrase de validation, 50 trames/s sur sa vraie
durée, un pic bruité sur le bon caractère (36 sorties : blank + 35 caractères du corpus), du blank ailleurs, et une
part de trames où un autre caractère gagne (erreurs). Ça vaut pour le TEMPS (et comme test de bon fonctionnement),
pas pour mesurer le gain réel du LM, qui demande de vrais logits.

    python scripts/lm/bench_decoder.py --lm data/lm/models/general.words.4gram.bin --n 300 --beams 8 16 32
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "official"))
from syllabify import syllabify, tonal_target  # noqa: E402

FPS = 50


def load_val(data, n, seed):
    with open(Path(data) / "Train_reliable.csv", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["recommended_validation"] == "1"]
    rng = np.random.default_rng(seed)
    rows = [rows[i] for i in rng.choice(len(rows), min(n, len(rows)), replace=False)]
    return [(tonal_target(r["transcription"]), float(r["duration"]), r["transcription"]) for r in rows]


def simulate(text, dur, vocab, rng, err=0.15):
    """Log-probs (T, V) : blank = 0 ; les caractères de `text` répartis uniformément sur T trames."""
    idx = {c: i for i, c in enumerate(vocab)}
    T = max(int(dur * FPS), 2 * len(text) + 1)
    logits = rng.normal(0, 1, (T, len(vocab))).astype(np.float32)
    logits[:, 0] += 8.0                                   # trames vides : le blank domine nettement
    pos = np.linspace(0, T - 1, len(text) + 2)[1:-1].astype(int)
    for p, c in zip(pos, text):
        k = idx[c] if rng.random() > err else rng.integers(1, len(vocab))
        logits[p, k] += 10.0 + rng.normal(0, 1.5)
        logits[p, idx[c]] += 8.0                           # le bon caractère reste en 2e choix (utile au LM)
        logits[p, 0] -= 6.0
    logits -= logits.max(1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(1, keepdims=True))


def greedy(lp, vocab):
    ids, out, prev = lp.argmax(1), [], -1
    for i in ids:
        if i != prev and i != 0:
            out.append(vocab[i])
        prev = i
    return " ".join("".join(out).split())


def syl_wer(refs, hyps):
    from rapidfuzz.distance import Levenshtein
    e = n = 0
    for r, h in zip(refs, hyps):
        r, h = syllabify(r).split(), syllabify(h).split()
        e += Levenshtein.distance(r, h); n += len(r)
    return round(e / n, 4)


def make_pyctc(vocab, lm, alpha, beta, words):
    from pyctcdecode import build_ctcdecoder
    return build_ctcdecoder([""] + vocab[1:], kenlm_model_path=lm, unigrams=words, alpha=alpha, beta=beta)


def make_flashlight(vocab, lm, words, beam, alpha, beta):
    from flashlight.lib.text.decoder import (CriterionType, KenLM, LexiconDecoder, LexiconDecoderOptions,
                                             SmearingMode, Trie)
    from flashlight.lib.text.dictionary import Dictionary, create_word_dict
    tokens = Dictionary()
    for t in vocab:
        tokens.add_entry(t)
    lexicon = {w: [list(w) + [" "]] for w in words}
    word_dict = create_word_dict({**lexicon, "<unk>": [["<unk>"]]})
    klm = KenLM(lm, word_dict)
    sil = tokens.get_index(" ")
    trie = Trie(len(vocab), sil)
    start = klm.start(False)
    for w, spellings in lexicon.items():
        wi = word_dict.get_index(w)
        _, score = klm.score(start, wi)
        for s in spellings:
            trie.insert([tokens.get_index(t) for t in s], wi, score)
    trie.smear(SmearingMode.MAX)
    opts = LexiconDecoderOptions(beam_size=beam, beam_size_token=len(vocab), beam_threshold=25.0, lm_weight=alpha,
                                 word_score=beta, unk_score=float("-inf"), sil_score=0.0, log_add=False,
                                 criterion_type=CriterionType.CTC)
    dec = LexiconDecoder(opts, trie, klm, sil, 0, word_dict.get_index("<unk>"), [], False)

    def decode(lp):
        lp = np.ascontiguousarray(lp, dtype=np.float32)
        best = dec.decode(lp.ctypes.data, lp.shape[0], lp.shape[1])[0]
        ws = [word_dict.get_entry(i) for i in best.words if i >= 0]
        return " ".join(ws)
    return decode


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--lm", required=True, help="LM KenLM de MOTS (binaire)")
    ap.add_argument("--words", default="data/lm/general.words.txt", help="corpus → lexique pour flashlight")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--beams", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/lm/decoder_bench.json")
    a = ap.parse_args()

    text = Path(a.words).read_text(encoding="utf-8")
    chars = sorted(set(text) - {"\n", " "})
    vocab = ["<blank>", " "] + chars
    words = sorted(set(text.split()))
    rng = np.random.default_rng(a.seed)
    val = load_val(a.data, a.n, a.seed)
    lps = [simulate(t, d, vocab, rng) for t, d, _ in val]
    audio = sum(d for _, d, _ in val)
    refs = [t for t, _, _ in val]
    res = {"utterances": len(val), "audio_s": round(audio, 1), "vocab": len(vocab), "lexicon": len(words),
           "lm": a.lm, "alpha": a.alpha, "beta": a.beta, "runs": []}

    t0 = time.perf_counter(); hyps = [greedy(lp, vocab) for lp in lps]; dt = time.perf_counter() - t0
    res["runs"].append({"decoder": "greedy", "beam": 1, "rtf": round(dt / audio, 5), "syl_wer_sim": syl_wer(refs, hyps)})
    print(res["runs"][-1], flush=True)

    for beam in a.beams:
        t0 = time.perf_counter(); dec = make_flashlight(vocab, a.lm, words, beam, a.alpha, a.beta); load = time.perf_counter() - t0
        t0 = time.perf_counter(); hyps = [dec(lp) for lp in lps]; dt = time.perf_counter() - t0
        res["runs"].append({"decoder": "flashlight", "beam": beam, "load_s": round(load, 2), "rtf": round(dt / audio, 5),
                            "syl_wer_sim": syl_wer(refs, hyps)})
        print(res["runs"][-1], flush=True)

        t0 = time.perf_counter(); dec = make_pyctc(vocab, a.lm, a.alpha, a.beta, words); load = time.perf_counter() - t0
        t0 = time.perf_counter(); hyps = [dec.decode(lp, beam_width=beam) for lp in lps]; dt = time.perf_counter() - t0
        hyps = [" ".join(h.split()) for h in hyps]
        res["runs"].append({"decoder": "pyctcdecode", "beam": beam, "load_s": round(load, 2), "rtf": round(dt / audio, 5),
                            "syl_wer_sim": syl_wer(refs, hyps)})
        print(res["runs"][-1], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
