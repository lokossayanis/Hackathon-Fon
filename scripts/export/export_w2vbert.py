#!/usr/bin/env python
"""Exporte notre w2v-BERT 2.0 fine-tuné (Hugging Face `Wav2Vec2BertForCTC`, #59) en ONNX int8 pour le système livré (#19).

    python scripts/export/export_w2vbert.py --checkpoint outputs/w2vbert_aug/model --out runs/export_w2vbert/

Étapes : chargement PyTorch → remplacement du calcul des positions relatives (voir plus bas) → ONNX fp32 (entrées
`input_features` (1, T, 160) et `attention_mask` (1, T) de `fongbe_asr.features.w2vbert_features`, sorties `log_probs`
(1, T', V) à 25 trames/s et `out_lens` (1,)) → int8 dynamique MatMul/Gemm → parité sur de vrais extraits de validation
(PyTorch d'origine vs PyTorch modifié vs ONNX fp32 vs int8 : écart des log-probs et décodage glouton identique) →
`config.json` pour `infer.py`.

Positions relatives : `position_embeddings_type = "relative_key"` matérialise, dans chaque couche, un tenseur
(T, T, 64) d'embeddings de distance (400 Mo par couche pour 25 s, 4 fois la matrice d'attention), d'où les > 2 Go de RAM
mesurés au #5. Les distances étant bornées à [-64, 8], on calcule les 73 scores q · E par trame, puis on les place sur la
bande par décalage de lignes (pad + reshape) et on diffuse les deux valeurs de bord hors de la bande : même résultat
(écart ~1e-6) sans le tenseur (T, T, 64).

Convolutions 1×1 : `quantize_dynamic` ne quantifie que MatMul / Gemm ; les 48 convolutions 1×1 du module conformer
(302 Mo) sont donc réécrites en Linear avant l'export, et les 2 convolutions de l'adaptateur passent en ConvInteger.

Mesuré le 29/11 sur nos poids (sha256 5220c64e…), CPU du laptop de Raoul :
  - PyTorch modifié vs d'origine : écart max 1,5e-4 ; ONNX fp32 vs PyTorch : 5,5e-4, glouton identique 8/8 ;
    WER glouton de l'ONNX fp32 sur 300 + 300 extraits = celui des log-probs de Kaggle (13,42 / 4,86 % contre
    13,45 / 4,86 %) : features NumPy et export justes.
  - int8 : 612 Mo, RTF 1 cœur 0,22 (5 s) / 0,45 (15 s) / 0,63 (25 s), RAM 0,88 / 1,30 / 1,81 Go → morceaux ≤ 15 s.
    WER glouton 13,96 / 5,02 % (+0,5 point sur le général). Poids par canal et attention en fp32 : identique au
    dix-millième près (la perte vient de la quantification dynamique des activations). Poids seuls en 4 bits par blocs
    de 32 (MatMulNBits) : 399 Mo, 13,69 / 5,23 %, mais RTF 0,60 / 0,84 sur 1 cœur → écarté.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
from fongbe_asr.data import read_manifest  # noqa: E402
from fongbe_asr.features import w2vbert_features  # noqa: E402


def relative_key_banded(module, query, key):
    """Remplace `_apply_relative_key_position_encoding` de transformers : biais (B, H, T, T) sans tenseur (T, T, d)."""
    T = query.shape[2]
    L, R = module.left_max_position_embeddings, module.right_max_position_embeddings
    W = L + R + 1
    s = torch.matmul(query, module.distance_embedding.weight.to(query.dtype).t())          # (B, H, T, 73)
    b, h = s.shape[0], s.shape[1]
    # ligne i décalée de i : z[i, i + m] = s[i, m] ; la colonne c correspond à la position j = c - L
    z = torch.nn.functional.pad(s, (0, T)).reshape(b, h, T * (W + T))[..., : T * (W + T - 1)]
    band = z.reshape(b, h, T, W + T - 1)[..., L: L + T]                                     # 0 hors de la bande
    rel = torch.arange(T, device=query.device)[None, :] - torch.arange(T, device=query.device)[:, None]
    bias = band + s[..., :1] * (rel < -L).to(s.dtype) + s[..., -1:] * (rel > R).to(s.dtype)
    return query, bias * module.scaling


class PointwiseLinear(torch.nn.Module):
    """Conv1d à noyau 1 (B, C, T) → même calcul en Linear : devient un MatMul, que quantize_dynamic passe en int8
    (les 48 convolutions 1×1 du module conformer pèsent 302 Mo et restaient en fp32)."""

    def __init__(self, conv):
        super().__init__()
        assert conv.kernel_size == (1,) and conv.stride == (1,) and conv.groups == 1, conv
        self.linear = torch.nn.Linear(conv.in_channels, conv.out_channels, bias=conv.bias is not None)
        self.linear.weight.data.copy_(conv.weight.data[:, :, 0])
        if conv.bias is not None:
            self.linear.bias.data.copy_(conv.bias.data)

    def forward(self, x):
        return self.linear(x.transpose(1, 2)).transpose(1, 2)


class Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_features, attention_mask):
        logits = self.model(input_features=input_features, attention_mask=attention_mask).logits
        lens = self.model._get_feat_extract_output_lengths(attention_mask.sum(-1), add_adapter=True)
        return torch.log_softmax(logits, dim=-1), lens


def greedy(lp):
    ids, out, prev = lp.argmax(-1), [], -1
    for i in ids:
        if i != prev and i != 0:
            out.append(int(i))
        prev = i
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True, help="dossier save_pretrained (config, poids, preprocessor, vocab)")
    ap.add_argument("--vocab", help="défaut : fongbe_vocab.json du checkpoint")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check-n", type=int, default=8, help="extraits de validation pour la parité (moitié général, moitié Bible)")
    ap.add_argument("--max-check-s", type=float, default=15.0, help="durée max des extraits de contrôle (morceaux d'infer.py)")
    ap.add_argument("--keep-fp32", action="store_true")
    a = ap.parse_args()

    import transformers.models.wav2vec2_bert.modeling_wav2vec2_bert as M
    from transformers import Wav2Vec2BertForCTC
    ck = Path(a.checkpoint)
    vocab_path = Path(a.vocab) if a.vocab else ck / "fongbe_vocab.json"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    pad_value = float(json.loads((ck / "preprocessor_config.json").read_text()).get("padding_value", 0.0))
    model = Wav2Vec2BertForCTC.from_pretrained(ck, dtype=torch.float32, attn_implementation="eager").eval()
    if model.config.vocab_size != len(vocab):
        sys.exit(f"la tête a {model.config.vocab_size} sorties mais le vocabulaire en a {len(vocab)}")
    if model.config.position_embeddings_type != "relative_key":
        sys.exit(f"positions {model.config.position_embeddings_type!r} : ce script ne remplace que relative_key")

    # ---- extraits de contrôle (validation : jamais vus à l'entraînement), ≤ max-check-s
    checks = []
    for split in ("val_general", "val_bible"):
        items = [u for u in read_manifest(ROOT / f"data/manifests/{split}.jsonl") if u["duration"] <= a.max_check_s]
        items = sorted(items, key=lambda u: -u["duration"])          # les plus longs : le pire cas pour la RAM
        checks += items[: a.check_n // 2]
    feats = []
    for u in checks:
        wav, sr = sf.read(ROOT / "data" / u["audio_path"], dtype="float32")
        f, m = w2vbert_features(wav, pad_value)
        feats.append((u["id"], f[None], m[None]))

    wrapper = Wrapper(model).eval()

    def forward_all():                     # log-probs coupées aux trames valides (la trame de remplissage est retirée)
        out = []
        for _, f, m in feats:
            lp, n = wrapper(torch.from_numpy(f), torch.from_numpy(m))
            out.append(lp.numpy()[0, : int(n[0])])
        return out

    with torch.no_grad():
        ref = forward_all()
        original = M._apply_relative_key_position_encoding
        M._apply_relative_key_position_encoding = relative_key_banded
        n_pw = 0
        for layer in model.wav2vec2_bert.encoder.layers:
            cm = layer.conv_module
            for name in ("pointwise_conv1", "pointwise_conv2"):
                setattr(cm, name, PointwiseLinear(getattr(cm, name)))
                n_pw += 1
        patched = forward_all()
    diff_patch = max(float(np.abs(r - p).max()) for r, p in zip(ref, patched))
    print(f"positions en bande + {n_pw} convolutions 1×1 en Linear : écart max {diff_patch:.2e} sur {len(feats)} "
          "extraits", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    fp32 = a.out / "model.fp32.onnx"
    x0, m0 = torch.from_numpy(feats[0][1]), torch.from_numpy(feats[0][2])
    with torch.no_grad():
        torch.onnx.export(wrapper, (x0, m0), str(fp32), input_names=["input_features", "attention_mask"],
                          output_names=["log_probs", "out_lens"],
                          dynamic_axes={"input_features": {1: "frames"}, "attention_mask": {1: "frames"},
                                        "log_probs": {1: "out_frames"}},
                          opset_version=17, dynamo=False, external_data=True)
    M._apply_relative_key_position_encoding = original
    del model, wrapper
    import gc
    gc.collect()
    print("ONNX fp32 écrit", flush=True)

    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    int8 = a.out / "model.int8.onnx"
    # Conv : seules les 2 convolutions de l'adaptateur (noyau 3, 50 Mo) passent en int8 ; les 24 convolutions
    # depthwise (0,1 Mo chacune) restent en fp32 (ConvInteger depthwise : lent et sans gain de taille)
    graph = onnx.load(str(fp32), load_external_data=False).graph
    depthwise = [n.name for n in graph.node if n.op_type == "Conv" and any("depthwise" in i for i in n.input)]
    # L'export TorchScript écrit un fichier par poids (onnx__MatMul_…, model.wav2vec2_bert.…, sans suffixe .data) :
    # on les liste depuis le graphe pour la taille fp32 et pour le nettoyage
    fp32_files = [fp32] + sorted({a.out / e.value for t in graph.initializer
                                  if t.data_location == onnx.TensorProto.EXTERNAL
                                  for e in t.external_data if e.key == "location"})
    del graph
    quantize_dynamic(str(fp32), str(int8), op_types_to_quantize=["MatMul", "Gemm", "Conv"],
                     nodes_to_exclude=depthwise, weight_type=QuantType.QInt8)
    print(f"ONNX int8 écrit ({len(depthwise)} convolutions depthwise laissées en fp32)", flush=True)

    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    res = {}
    for name, path in (("fp32", fp32), ("int8", int8)):
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        diffs, same, t_run, audio = [], 0, 0.0, 0.0
        for (uid, f, m), r in zip(feats, ref):
            t0 = time.perf_counter()
            lp, n = sess.run(None, {"input_features": f, "attention_mask": m})
            t_run += time.perf_counter() - t0
            audio += f.shape[1] / 50.0
            lp = lp[0, : int(n[0])]
            if lp.shape != r.shape:
                sys.exit(f"{name} {uid} : forme {lp.shape} au lieu de {r.shape}")
            diffs.append(float(np.abs(lp - r).max()))
            same += greedy(lp) == greedy(r)
        res[name] = {"max_abs_diff": round(max(diffs), 5), "greedy_identical": f"{same}/{len(feats)}",
                     "rtf_1thread": round(t_run / audio, 3)}
        print(name, res[name], flush=True)
        del sess

    report = {"source": str(ck), "vocab": len(vocab), "padding_value": pad_value,
              "positions_banded_max_abs_diff": diff_patch,
              "size_fp32_mb": round(sum(f.stat().st_size for f in fp32_files) / 1e6, 1),
              "size_int8_mb": round(sum(f.stat().st_size for f in a.out.iterdir() if f.name.startswith("model.int8")) / 1e6, 1),
              "check": {"utterances": [u for u, _, _ in feats], "max_s": a.max_check_s}, **res}
    shutil.copy(vocab_path, a.out / "vocab.json")
    (a.out / "config.json").write_text(json.dumps({
        "model": "model.int8.onnx", "frontend": "w2vbert", "padding_value": pad_value, "vocab": "vocab.json",
        "max_chunk_s": 15.0, "frame_rate": 25}, indent=1), encoding="utf-8")
    if not a.keep_fp32:
        for f in fp32_files:
            f.unlink(missing_ok=True)
    (a.out / "export_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
