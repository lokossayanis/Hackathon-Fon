#!/usr/bin/env python
"""Moyenne des poids de plusieurs runs du w2v-BERT (#63), puis log-probs CTC sur CPU, au format des notebooks Kaggle.

    python scripts/w2vbert_soup.py --models outputs/w2vbert_aug/model outputs/w2vbert_run2a/model \
        --out outputs/w2vbert_soup12 --splits val

Sorties dans --out : model/ (poids moyens + configs du 1er modèle), {val,test}_logprobs.npz (float16, trames valides,
25 trames/s, ordre de configs/vocab.json : comme `dump_logprobs` des notebooks), val_report.json (WER glouton pondéré
par √n syllabes, par split). Un extrait par passe (pas de remplissage), fp32.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "official")]
from fongbe_asr.metric import edit_distance  # noqa: E402
from syllabify import syllabify  # noqa: E402


def soup(models: list[Path], out: Path):
    out.mkdir(parents=True, exist_ok=True)
    states = [load_file(str(m / "model.safetensors")) for m in models]
    keys = states[0].keys()
    assert all(s.keys() == keys for s in states), "architectures différentes"
    avg = {k: (sum(s[k].double() for s in states) / len(states)).to(states[0][k].dtype)
           if states[0][k].is_floating_point() else states[0][k] for k in keys}
    save_file(avg, str(out / "model.safetensors"), metadata={"format": "pt"})
    for f in models[0].iterdir():
        if f.name != "model.safetensors" and f.is_file():
            shutil.copy(f, out / f.name)
    print(f"moyenne de {len(models)} modèles → {out}", flush=True)


def items(split):
    if split == "val":
        for name in ("val_general", "val_bible"):
            for line in open(ROOT / f"data/manifests/{name}.jsonl", encoding="utf-8"):
                d = json.loads(line)
                yield d["id"], ROOT / "data" / d["audio_path"], name, d["target"]
    else:
        for r in csv.DictReader(open(ROOT / "data/Test.csv", encoding="utf-8-sig")):
            yield r["id"], ROOT / "data" / r["audio_path"], "test", None


@torch.no_grad()
def dump(model_dir: Path, out: Path, split: str, vocab: list[str]):
    from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertForCTC
    fe = SeamlessM4TFeatureExtractor.from_pretrained(model_dir)
    model = Wav2Vec2BertForCTC.from_pretrained(model_dir).eval()
    assert model.lm_head.out_features == len(vocab)
    res, hyps, refs, t0, audio_s = {}, {}, {}, time.time(), 0.0
    todo = list(items(split))
    for n, (i, path, name, target) in enumerate(todo):
        x, sr = sf.read(path, dtype="float32")
        assert sr == 16000, path
        x = x if x.ndim == 1 else x.mean(axis=1)
        audio_s += len(x) / sr
        b = fe(x, sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
        lp = torch.log_softmax(model(**b).logits.float(), -1)[0]
        lp = lp[: int(model._get_feat_extract_output_lengths(b["attention_mask"].sum(-1))[0])]
        res[i] = lp.numpy().astype(np.float16)
        if target is not None:
            ids, prev, txt = lp.argmax(-1).tolist(), -1, []
            for k in ids:
                if k != prev and k != 0:
                    txt.append(vocab[k])
                prev = k
            hyps.setdefault(name, {})[i] = " ".join("".join(txt).split())
            refs.setdefault(name, {})[i] = target
        if n % 200 == 0:
            el = time.time() - t0
            print(f"  {split} {n}/{len(todo)}  {el / 60:.1f} min  RTF {el / max(audio_s, 1e-9):.3f}", flush=True)
    np.savez(out / f"{split}_logprobs.npz", **res)
    if hyps:
        rep = {}
        for name in hyps:
            num = den = 0.0
            for i, h in hyps[name].items():
                r = syllabify(refs[name][i]).split()
                if r:
                    num += math.sqrt(len(r)) * edit_distance(r, syllabify(h).split()) / len(r)
                    den += math.sqrt(len(r))
            rep[name] = {"weighted_wer": num / den, "utterances": len(hyps[name])}
        (out / f"{split}_report.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="*", default=["val"], choices=["val", "test"])
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    vocab = json.loads((ROOT / "configs/vocab.json").read_text(encoding="utf-8"))
    if not (a.out / "model/model.safetensors").exists():
        soup(a.models, a.out / "model")
    for s in a.splits:
        dump(a.out / "model", a.out, s, vocab)


if __name__ == "__main__":
    main()
