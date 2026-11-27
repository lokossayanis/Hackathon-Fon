#!/usr/bin/env python
"""Système livré (issue #19) : audio fongbe → texte tonal, sur 1 thread CPU, sans torch.

    python infer.py --csv {csv} --root {root} --output {output} [--config configs/system.json]
                    [--format plain|submission] [--dump-logits DIR]

Commande attendue par `official/measure_frugality.py`. Chaîne : lecture WAV → (découpage sur silence des extraits
longs) → frontend → ONNX Runtime int8 (1 thread, arena off) → log-probs CTC sur notre vocabulaire → beam search +
LM KenLM (ou glouton) → texte `target` (NFD, tons) → fichier `id, transcription` ou soumission syllabifiée `ID, Target`.

Le comportement est entièrement décrit par le JSON de config (chemins relatifs au fichier de config) :
  model           modèle ONNX ; entrée forme d'onde (N, T) ou features
  frontend        "raw" (forme d'onde normalisée) | "raw_unnorm"
  vocab           JSON [<blank>, " ", caractères…] (format de `fongbe_asr.omni.save_vocab`)
  model_tokens    optionnel : tokens.txt du modèle si sa sortie est plus large que `vocab` (on garde les colonnes
                  de nos symboles puis on renormalise ; sert à tester un modèle non fine-tuné)
  token_alias     optionnel : {"symbole de vocab": "symbole du modèle"}, ex. {"<blank>": "<s>"}
  max_chunk_s     découpage des extraits plus longs, au silence le plus proche de la limite
  decoder         {"type": "greedy" | "pyctcdecode", "lm": "lm.bin" | {"general": {...}, "bible": {...}},
                   "alpha", "beta", "beam"}
  router          optionnel : {"weights": "router.json"} — détecteur du lecteur biblique (#16) ; les extraits
                  détectés sont décodés avec le LM "bible" (alpha / beta propres), les autres avec "general"
  student         optionnel : second modèle CTC pour le rescorage (#15) : {"model": "student.int8.onnx",
                  "tokens": "tokens.txt", "frontend": "fbank"} ; ses colonnes sont remises dans l'ordre de `vocab`
                  (`|` de l'élève = espace)
  decoder.rescore optionnel : {"nbest": 16, "weights": [0.5, 0.5], "prune_history": false} — le beam + LM propose
                  un N-best, chaque hypothèse est rescorée par LM + Σ w · log P_CTC(modèle) (professeur, puis élève)
                  (`fongbe_asr.rescore`). prune_history=true donne le même top-1 que le décodage sans rescorage (meilleur
                  de 0,1 point) mais un N-best plus court (7,6 hypothèses en moyenne sur val_general, 2 sur val_bible) ;
                  "both" réunit les N-best des deux réglages (dédoublonnés) avant le rescorage. val_mix complet
                  (poids 0,5 / 0,5) : sans rescorage 9,86 %, false 9,76 %, true 9,82 %, both 9,69 % ; both avec
                  poids 1 / 0,5 : 9,64 %
Inférence déterministe (pas d'aléa, ordre fixe).
"""
import argparse
import csv
import json
import os
import sys
import time
import wave
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
SR = 16000


# ---------------------------------------------------------------- audio

def read_wav(path):
    with wave.open(str(path)) as w:
        if w.getframerate() != SR or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path} : WAV mono 16 kHz 16 bits attendu")
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def split_on_silence(x, max_s, search_s=3.0, frame_s=0.02):
    """Coupe x en morceaux ≤ max_s, chaque coupe au point de plus faible énergie des `search_s` dernières secondes."""
    max_n, search, hop = int(max_s * SR), int(search_s * SR), int(frame_s * SR)
    pieces, start = [], 0
    while len(x) - start > max_n:
        lo, hi = start + max_n - search, start + max_n
        seg = x[lo:hi]
        n = len(seg) // hop
        energy = (seg[:n * hop].reshape(n, hop) ** 2).mean(1)
        cut = lo + int(energy.argmin()) * hop + hop // 2
        pieces.append(x[start:cut])
        start = cut
    pieces.append(x[start:])
    return pieces


def frontend(x, kind):
    if kind == "raw":                       # = OmniASRFeatureExtractor : variance biaisée, eps 1e-5 sous la racine
        return (x - x.mean()) / np.sqrt(x.var() + 1e-5)
    if kind == "raw_unnorm":
        return x
    raise ValueError(f"frontend inconnu : {kind}")


# ---------------------------------------------------------------- modèle

class Acoustic:
    def __init__(self, cfg, base):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(base / cfg["model"]), so, providers=["CPUExecutionProvider"])
        self.inputs = self.sess.get_inputs()
        self.kind = cfg.get("frontend", "raw")
        self.vocab = json.loads((base / cfg["vocab"]).read_text(encoding="utf-8"))
        self.columns = None
        if cfg.get("model_tokens"):
            tok = {}
            for line in (base / cfg["model_tokens"]).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    s, i = line.rsplit(" ", 1)
                    tok[s if s else " "] = int(i)
            alias = cfg.get("token_alias", {})
            self.columns = np.array([tok[alias.get(t, t)] for t in self.vocab])

    def __call__(self, x):
        feats = frontend(x, self.kind).astype(np.float32)[None]
        feed = {self.inputs[0].name: feats}
        for i in self.inputs[1:]:
            feed[i.name] = np.array([feats.shape[1]], dtype=np.int64)
        out = self.sess.run(None, feed)[0][0]
        if self.columns is not None:
            out = out[:, self.columns]
        out = out - out.max(1, keepdims=True)
        return out - np.log(np.exp(out).sum(1, keepdims=True))     # log-probs normalisés sur notre vocabulaire


class Student:
    """Second modèle CTC (élève Zipformer, #15) : fbank 80 → ONNX (x, x_lens) → log-probs remises dans l'ordre de
    `vocab`, pour que le rescorage utilise les mêmes indices d'hypothèse pour les deux modèles."""

    def __init__(self, cfg, base, vocab):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        self.sess = ort.InferenceSession(str(base / cfg["model"]), so, providers=["CPUExecutionProvider"])
        if cfg.get("frontend", "fbank") != "fbank":
            raise ValueError("élève : seul le frontend fbank est pris en charge")
        symbols = [line.split(" ")[0] for line in (base / cfg["tokens"]).read_text(encoding="utf-8").splitlines()
                   if line.strip()]
        sym = {("|" if s == " " else s): i for i, s in enumerate(symbols)}
        sym[vocab[0]] = 0                                       # blank en 0 des deux côtés
        missing = [t for t in vocab if ("|" if t == " " else t) not in sym]
        if missing or len(symbols) != len(vocab):
            raise ValueError(f"vocabulaire élève incompatible : manquants {missing}, {len(symbols)} vs {len(vocab)}")
        self.columns = np.array([sym["|" if t == " " else t] for t in vocab])

    def __call__(self, x):
        from fongbe_asr.features import fbank
        feats = fbank(x)
        if len(feats) < 16:                                     # trop court pour le sous-échantillonnage
            return np.zeros((1, len(self.columns)), np.float32)
        lp, lens = self.sess.run(None, {"x": feats[None], "x_lens": np.array([len(feats)], dtype=np.int64)})
        return lp[0, : int(lens[0])][:, self.columns].astype(np.float32)


# ---------------------------------------------------------------- décodage

class Greedy:
    def __init__(self, vocab):
        self.vocab = vocab

    def __call__(self, lp, route=None, extra=()):
        ids, out, prev = lp.argmax(1), [], -1
        for i in ids:
            if i != prev and i != 0:
                out.append(self.vocab[i])
            prev = i
        return "".join(out)


class PyCTC:
    def __init__(self, vocab, cfg, base):
        from pyctcdecode import build_ctcdecoder
        self.beam = int(cfg.get("beam", 32))
        self.rescore = cfg.get("rescore")
        self.index = {t: i for i, t in enumerate(vocab)}
        lms = cfg["lm"] if isinstance(cfg["lm"], dict) else {"general": cfg["lm"]}
        self.decoders = {}
        for name, spec in lms.items():
            spec = spec if isinstance(spec, dict) else {"path": spec}
            unigrams = None
            if spec.get("unigrams"):
                unigrams = (base / spec["unigrams"]).read_text(encoding="utf-8").split()
            self.decoders[name] = build_ctcdecoder(
                [""] + vocab[1:], kenlm_model_path=str(base / spec["path"]), unigrams=unigrams,
                alpha=float(spec.get("alpha", cfg.get("alpha", 0.5))), beta=float(spec.get("beta", cfg.get("beta", 1.0))))

    def __call__(self, lp, route=None, extra=()):
        dec = self.decoders.get(route or "general", self.decoders.get("general"))
        if not self.rescore:
            return dec.decode(lp, beam_width=self.beam)
        from fongbe_asr.rescore import rescore
        nbest, mode = int(self.rescore.get("nbest", 16)), self.rescore.get("prune_history", False)
        if mode == "both":
            beams, seen = [], set()
            for ph in (False, True):
                for b in dec.decode_beams(lp, beam_width=self.beam, prune_history=ph)[:nbest]:
                    key = " ".join(b[0].split())
                    if key not in seen:
                        seen.add(key)
                        beams.append(b)
            nbest = len(beams)
        else:
            beams = dec.decode_beams(lp, beam_width=self.beam, prune_history=bool(mode))
        return rescore(beams, [lp, *extra], self.rescore["weights"], self.index, nbest)


def make_decoder(vocab, cfg, base):
    kind = cfg.get("type", "greedy")
    if kind == "greedy":
        return Greedy(vocab)
    if kind == "pyctcdecode":
        return PyCTC(vocab, cfg, base)
    raise ValueError(f"décodeur inconnu : {kind}")


# ---------------------------------------------------------------- principal

def main():
    t_start = time.perf_counter()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "system.json"))
    ap.add_argument("--format", choices=["plain", "submission"], default="plain",
                    help="plain : id,transcription (texte tonal) ; submission : ID,Target syllabifié pour Zindi")
    ap.add_argument("--dump-logits", help="dossier où écrire les log-probs (.npy par extrait) pour régler le décodeur")
    ap.add_argument("--stats", help="JSON : temps par étape")
    a = ap.parse_args()

    cfg_path = Path(a.config).resolve()
    cfg, base = json.loads(cfg_path.read_text(encoding="utf-8")), cfg_path.parent
    model = Acoustic(cfg, base)
    decoder = make_decoder(model.vocab, cfg.get("decoder", {}), base)
    student = Student(cfg["student"], base, model.vocab) if cfg.get("student") else None
    weights = cfg.get("decoder", {}).get("rescore", {}).get("weights", [])
    if student and len(weights) != 2:
        sys.exit("config : avec un élève, decoder.rescore.weights doit avoir 2 poids (professeur, élève)")
    router = None
    if cfg.get("router"):
        from fongbe_asr.router import Router
        router = Router.load(base / cfg["router"]["weights"])
    max_chunk = float(cfg.get("max_chunk_s", 25.0))
    dump = Path(a.dump_logits) if a.dump_logits else None
    if dump:
        dump.mkdir(parents=True, exist_ok=True)
        (dump / "vocab.json").write_text(json.dumps(model.vocab, ensure_ascii=False), encoding="utf-8")
    with open(a.csv, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    st = {"load_s": time.perf_counter() - t_start, "acoustic_s": 0.0, "student_s": 0.0, "route_s": 0.0, "decode_s": 0.0,
          "audio_s": 0.0, "chunks": 0, "routed_bible": 0}
    out, routes, root = [], [], Path(a.root)
    for r in rows:
        x = read_wav(root / r["audio_path"])
        st["audio_s"] += len(x) / SR
        t0 = time.perf_counter()
        chunks = [p for p in split_on_silence(x, max_chunk) if len(p) >= SR // 20]
        lps = [model(p) for p in chunks]
        lp = np.concatenate(lps) if lps else np.zeros((1, len(model.vocab)), np.float32)
        ts = time.perf_counter()
        extra = ()
        if student:
            sl = [student(p) for p in chunks]
            extra = (np.concatenate(sl) if sl else np.zeros((1, len(model.vocab)), np.float32),)
        tr = time.perf_counter()
        st["student_s"] += tr - ts
        route = router(x) if router else "general"
        st["routed_bible"] += route == "bible"
        routes.append((r["id"], route))
        t1 = time.perf_counter()
        st["route_s"] += t1 - tr
        text = " ".join(decoder(lp, route, extra).split())
        st["acoustic_s"] += ts - t0
        st["decode_s"] += time.perf_counter() - t1
        st["chunks"] += len(lps)
        if dump:
            np.save(dump / f"{r['id']}.npy", lp.astype(np.float16))
            if extra:
                np.save(dump / f"{r['id']}.student.npy", extra[0].astype(np.float16))
        out.append((r["id"], text))

    with open(a.output, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if a.format == "submission":
            sys.path.insert(0, str(ROOT / "official"))
            from syllabify import syllabify
            w.writerow(["ID", "Target"])
            w.writerows((i, syllabify(t)) for i, t in out)
        else:
            w.writerow(["id", "transcription"])
            w.writerows(out)
    if dump:
        with open(dump / "routes.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f); w.writerow(["id", "route"]); w.writerows(routes)
    st["total_s"] = time.perf_counter() - t_start
    if st["audio_s"]:
        for k in ("acoustic", "student", "route", "decode", "total"):
            st[f"{k}_rtf"] = st[f"{k}_s"] / st["audio_s"]
    st = {k: round(v, 4) if isinstance(v, float) else v for k, v in st.items()}
    print(json.dumps(st), file=sys.stderr)
    if a.stats:
        Path(a.stats).write_text(json.dumps(st, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
