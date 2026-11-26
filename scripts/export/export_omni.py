#!/usr/bin/env python
"""Exporte un Omnilingual CTC fine-tuné (Hugging Face `OmniASRForCTC`, notebook #7) en système livrable (#19).

    python scripts/export/export_omni.py --checkpoint CHEMIN_CKPT --vocab CHEMIN/vocab.json --out system/
    python scripts/export/export_omni.py --random --vocab configs/vocab.json --out runs/export_test/   # test à blanc

Étapes : chargement PyTorch → ONNX fp32 (entrée `input_values` (1, T), sortie `logits` (1, T', V)) → int8 dynamique
MatMul seulement → vérification de parité (PyTorch vs ONNX fp32 vs int8 sur de vrais WAV : écart des log-probs et
accord du décodage glouton) → `config.json` pour `infer.py`. Le dossier de sortie contient tout ce qu'il faut livrer
(sauf les LM) : `model.int8.onnx`, `vocab.json`, `config.json`, `export_report.json`.

`--random` : architecture de `hf-audio/omniasr-ctc-300m-v2` (config seule, aucun poids téléchargé), tête de la taille
de `--vocab`. Valide l'export, la quantification et la vitesse ; la parité int8 n'y est pas représentative.
"""
import argparse
import csv
import json
import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HUB = "hf-audio/omniasr-ctc-300m-v2"


class Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_values):                       # (N, T) → (N, 1, T) attendu par OmniASR
        return torch.log_softmax(self.model(input_values=input_values[:, None, :]).logits, dim=-1)


def normalize(x):                                          # = OmniASRFeatureExtractor (variance biaisée, eps 1e-5)
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-5)).astype(np.float32)


def read_wav(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def greedy(lp):
    ids, out, prev = lp.argmax(-1), [], -1
    for i in ids:
        if i != prev and i != 0:
            out.append(int(i))
        prev = i
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", help="dossier save_pretrained du modèle fine-tuné")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check-csv", default="data/Test.csv", help="WAV réels pour la parité")
    ap.add_argument("--check-n", type=int, default=8)
    ap.add_argument("--keep-fp32", action="store_true")
    ap.add_argument("--layers", type=int, help="avec --random : nombre de couches (test d'export avec peu de RAM)")
    a = ap.parse_args()
    if not (a.checkpoint or a.random):
        sys.exit("--checkpoint ou --random")

    from transformers import AutoConfig, OmniASRForCTC
    vocab = json.loads(Path(a.vocab).read_text(encoding="utf-8"))
    torch.manual_seed(0)
    if a.random:
        cfg = AutoConfig.from_pretrained(HUB)
        cfg.vocab_size = len(vocab)
        if a.layers:
            cfg.audio_config.num_hidden_layers = a.layers
        model = OmniASRForCTC(cfg)
    else:
        model = OmniASRForCTC.from_pretrained(a.checkpoint, dtype=torch.float32)
    model.eval()
    n_out = model.config.vocab_size
    if n_out != len(vocab):
        sys.exit(f"la tête a {n_out} sorties mais vocab.json en a {len(vocab)} : mauvais vocab ?")

    a.out.mkdir(parents=True, exist_ok=True)
    fp32 = a.out / "model.fp32.onnx"
    wrapper = Wrapper(model).eval()
    with torch.no_grad():
        torch.onnx.export(wrapper, (torch.randn(1, 16000 * 6),), str(fp32), input_names=["input_values"],
                          output_names=["logits"], dynamic_axes={"input_values": {1: "samples"}, "logits": {1: "frames"}},
                          opset_version=17, dynamo=False, external_data=True)

    from onnxruntime.quantization import QuantType, quantize_dynamic
    int8 = a.out / "model.int8.onnx"
    quantize_dynamic(str(fp32), str(int8), op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QInt8)

    # ---- parité sur de vrais extraits
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    s32 = ort.InferenceSession(str(fp32), so, providers=["CPUExecutionProvider"])
    s8 = ort.InferenceSession(str(int8), so, providers=["CPUExecutionProvider"])
    with open(ROOT / a.check_csv, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))[: a.check_n]
    diffs32, diffs8, agree8 = [], [], []
    for r in rows:
        x = normalize(read_wav(ROOT / "data" / r["audio_path"]))[None]
        with torch.no_grad():
            ref = wrapper(torch.from_numpy(x)).numpy()[0]
        o32 = s32.run(None, {"input_values": x})[0][0]
        o8 = s8.run(None, {"input_values": x})[0][0]
        diffs32.append(float(np.abs(ref - o32).max())); diffs8.append(float(np.abs(ref - o8).max()))
        g_ref, g8 = greedy(ref), greedy(o8)
        agree8.append(float(g_ref == g8))
    size = lambda p: sum(f.stat().st_size for f in [p, *p.parent.glob(p.name + ".data")] if f.exists())  # noqa: E731
    report = {"source": "random" if a.random else a.checkpoint, "vocab": len(vocab),
              "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
              "size_fp32_mb": round(sum(f.stat().st_size for f in a.out.iterdir() if f.name.startswith("model.fp32")) / 1e6, 1),
              "size_int8_mb": round(int8.stat().st_size / 1e6, 1),
              "max_abs_diff_fp32": round(max(diffs32), 6), "max_abs_diff_int8": round(max(diffs8), 4),
              "greedy_identical_int8": f"{int(sum(agree8))}/{len(agree8)}"}

    shutil.copy(a.vocab, a.out / "vocab.json")
    (a.out / "config.json").write_text(json.dumps({
        "model": "model.int8.onnx", "frontend": "raw", "vocab": "vocab.json", "max_chunk_s": 25.0,
        "decoder": {"type": "greedy"}}, indent=1), encoding="utf-8")
    if not a.keep_fp32:
        for f in a.out.iterdir():
            if f.name.startswith("model.fp32") or f.name.endswith(".data") and "fp32" in f.name:
                f.unlink()
        for f in a.out.glob("*.data"):
            if not f.name.startswith("model.int8"):
                f.unlink()
    (a.out / "export_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
