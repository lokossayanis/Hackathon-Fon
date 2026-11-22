#!/usr/bin/env python
"""Inférence de bench (issue #5) : même interface que l'`infer.py` attendu par `official/measure_frugality.py`.

    python scripts/bench/bench_infer.py --model m.int8.onnx --frontend raw \
        --csv {csv} --root {root} --output {output} [--tokens tokens.txt] [--stats stats.json]

Conditions du contrôle officiel : ONNX Runtime 1 thread (intra = inter = 1), exécution séquentielle, arena mémoire
désactivée, AUCUN import de torch. Les extraits de plus de `--chunk` secondes sont découpés en fenêtres. Décodage CTC
glouton (le beam search + LM viendra avec #10). Le temps de chargement compte, comme dans la mesure officielle.

Frontends :
  raw      forme d'onde normalisée (moyenne 0, variance 1) — wav2vec2 / XLS-R / Omnilingual
  w2vbert  fbank Kaldi 80 (fenêtre Povey), normalisation par extrait, empilement ×2 → 160 — w2v-BERT 2.0
  fbank80  fbank Kaldi 80 — Zipformer / FastConformer (sherpa-onnx)
"""
import argparse
import csv
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

SR = 16000


def read_wav(path):
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


class Fbank:
    def __init__(self, num_bins=80, normalize=False, stack=1, scale=1.0):
        import kaldi_native_fbank as knf
        self.knf, self.normalize, self.stack, self.scale = knf, normalize, stack, scale
        o = knf.FbankOptions()
        o.frame_opts.samp_freq = SR
        o.frame_opts.dither = 0.0
        o.frame_opts.window_type = "povey"
        o.frame_opts.snip_edges = True
        o.mel_opts.num_bins = num_bins
        self.opts = o

    def __call__(self, x):
        f = self.knf.OnlineFbank(self.opts)
        f.accept_waveform(SR, (x * self.scale).tolist())
        f.input_finished()
        feats = np.array([f.get_frame(i) for i in range(f.num_frames_ready)], dtype=np.float32)
        if self.normalize:
            feats = (feats - feats.mean(0)) / np.sqrt(feats.var(0) + 1e-7)
        if self.stack > 1:
            t = feats.shape[0] // self.stack * self.stack
            feats = feats[:t].reshape(t // self.stack, -1)
        return feats


def raw_frontend(x):
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)


FRONTENDS = {
    "raw": lambda: raw_frontend,
    # SeamlessM4TFeatureExtractor travaille sur des entiers 16 bits (scale 32768)
    "w2vbert": lambda: Fbank(80, normalize=True, stack=2, scale=32768.0),
    "fbank80": lambda: Fbank(80, normalize=False, stack=1, scale=32768.0),
}


def make_session(model):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])


def build_feed(sess, feats):
    """Remplit les entrées du graphe d'après leur rang et leur type (formats HF, sherpa-onnx, NeMo)."""
    feed, main = {}, sess.get_inputs()[0]
    if len(main.shape) == 2:                                   # (N, T) forme d'onde ou (N, T) déjà prête
        x = feats[None]
    elif feats.ndim == 2 and main.shape[1] == feats.shape[1]:  # (N, T, C)
        x = feats[None]
    elif feats.ndim == 2:                                      # (N, C, T) : NeMo
        x = feats.T[None]
    else:
        x = feats[None]
    feed[main.name] = np.ascontiguousarray(x, dtype=np.float32)
    t = x.shape[1] if (len(main.shape) == 2 or x.shape[2] == feats.shape[-1]) else x.shape[2]
    for i in sess.get_inputs()[1:]:
        if "int" in i.type:
            feed[i.name] = np.array([t], dtype=np.int64 if "64" in i.type else np.int32)
        elif "bool" in i.type or "mask" in i.name:
            feed[i.name] = np.ones((1, t), dtype=np.int64 if "int" in i.type else np.float32)
        else:
            sys.exit(f"entrée non gérée : {i.name} {i.type} {i.shape}")
    return feed


def greedy(logits, blank, tokens):
    ids = logits.argmax(-1)
    out, prev = [], -1
    for i in ids:
        if i != prev and i != blank:
            out.append(int(i))
        prev = i
    if tokens:
        return "".join(tokens.get(i, "") for i in out).replace("▁", " ").strip()
    return " ".join(map(str, out))


def main():
    t_start = time.perf_counter()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--frontend", choices=FRONTENDS, required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--tokens", help="tokens.txt (format sherpa-onnx : `symbole id`)")
    ap.add_argument("--blank", type=int, default=0)
    ap.add_argument("--chunk", type=float, default=25.0, help="découpage des extraits plus longs (s)")
    ap.add_argument("--stats", help="JSON : temps par étape")
    a = ap.parse_args()

    tokens = {}
    if a.tokens:
        for line in open(a.tokens, encoding="utf-8"):
            p = line.rstrip("\n").rsplit(" ", 1)
            if len(p) == 2:
                tokens[int(p[1])] = p[0]
        a.blank = next((i for i, s in tokens.items() if s in ("<blk>", "<blank>", "<pad>", "<s>") and i == 0), a.blank)

    sess = make_session(a.model)
    frontend = FRONTENDS[a.frontend]()
    t_loaded = time.perf_counter()
    with open(a.csv, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    st = {"load_s": t_loaded - t_start, "read_s": 0.0, "feat_s": 0.0, "enc_s": 0.0, "dec_s": 0.0, "audio_s": 0.0,
          "max_frames": 0, "chunks": 0}
    out_rows, step = [], int(a.chunk * SR)
    root = Path(a.root)
    for r in rows:
        t0 = time.perf_counter()
        x = read_wav(root / r["audio_path"])
        st["audio_s"] += len(x) / SR
        t1 = time.perf_counter(); st["read_s"] += t1 - t0
        parts = []
        for s in range(0, len(x), step):
            piece = x[s:s + step]
            if len(piece) < SR // 10 and parts:
                break
            ta = time.perf_counter()
            feats = frontend(piece)
            tb = time.perf_counter()
            logits = sess.run(None, build_feed(sess, feats))[0][0]
            tc = time.perf_counter()
            parts.append(greedy(logits, a.blank, tokens))
            td = time.perf_counter()
            st["feat_s"] += tb - ta; st["enc_s"] += tc - tb; st["dec_s"] += td - tc
            st["max_frames"] = max(st["max_frames"], logits.shape[0]); st["chunks"] += 1
        out_rows.append((r["id"], " ".join(p for p in parts if p) or "a"))

    with open(a.output, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "transcription"]); w.writerows(out_rows)
    st["total_s"] = time.perf_counter() - t_start
    for k in ("load_s", "feat_s", "enc_s", "dec_s", "total_s"):
        st[k.replace("_s", "_rtf")] = st[k] / st["audio_s"] if st["audio_s"] else None
    st = {k: round(v, 4) if isinstance(v, float) else v for k, v in st.items()}
    print(json.dumps(st), file=sys.stderr)
    if a.stats:
        Path(a.stats).write_text(json.dumps(st, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
