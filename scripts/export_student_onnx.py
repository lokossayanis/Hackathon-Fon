"""Exporte l'élève Zipformer-CTC en ONNX (fp32 + int8 dynamique) pour l'inférence CPU sans torch.

    PYTHONPATH=src python scripts/export_student_onnx.py --ckpt runs/student-small/averaged.pt \\
        --tokens runs/student-small/tokens.txt --out runs/student-small/onnx

Produit dans --out : model.onnx (fp32), model.int8.onnx (poids int8 MatMul/Gemm, activations quantifiées à la volée)
et tokens.txt. L'entrée du graphe est la fbank (N, T, 80) + longueurs (N,) ; la sortie, les log-probas CTC (N, T', V)
et les longueurs T'. La fbank et le décodage glouton restent en NumPy (`fongbe_asr.infer_onnx`).

Comme dans icefall (zipformer/export-onnx.py) : `convert_scaled_to_non_scaled(is_onnx=True)` remplace les modules
d'entraînement (Balancer, Whiten, SwooshL/R, ...) par leurs équivalents d'inférence exportables.
"""
from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fongbe_asr.student import ZipformerCTC, fbank  # noqa: E402
from fongbe_asr.zipformer.scaling_converter import convert_scaled_to_non_scaled  # noqa: E402


class PosEncOnnx(torch.nn.Module):
    """CompactRelPositionalEncoding recalculé dans le graphe pour la longueur courante (icefall le compile en
    TorchScript, que l'exporteur de torch 2.15 refuse dans une trace). Mêmes formules ; inférence, sans contexte gauche."""

    def __init__(self, m):
        super().__init__()
        self.embed_dim, self.length_factor = m.embed_dim, m.length_factor
        self.register_buffer("freqs", 1 + torch.arange(m.embed_dim // 2, dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(0)
        pos = torch.arange(-(T - 1), T, device=x.device).to(torch.float32).unsqueeze(1)
        c = self.embed_dim ** 0.5
        compressed = c * pos.sign() * ((pos.abs() + c).log() - math.log(c))
        angle = (compressed / (self.length_factor * self.embed_dim / (2.0 * math.pi))).atan() * self.freqs
        pe = torch.stack((angle.cos(), angle.sin()), dim=-1).reshape(2 * T - 1, self.embed_dim)
        pe = torch.cat((pe[:, :-1], torch.ones_like(pe[:, :1])), dim=1)     # dernière colonne à 1 (biais)
        return pe.to(x.dtype).unsqueeze(0)


class DownsampleOnnx(torch.nn.Module):
    """SimpleDownsample sans `if pad > 0` (figé à la trace) : on complète en répétant la dernière trame par index."""

    def __init__(self, m):
        super().__init__()
        self.ds, self.bias = m.downsample, m.bias

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        seq_len, batch, ch = src.shape
        d_len = (seq_len + self.ds - 1) // self.ds
        idx = torch.arange(d_len * self.ds, device=src.device).clamp(max=seq_len - 1)
        src = src.index_select(0, idx).reshape(d_len, self.ds, batch, ch)
        w = self.bias.softmax(dim=0).unsqueeze(-1).unsqueeze(-1)
        return (src * w).sum(dim=1)


def make_exportable(model: torch.nn.Module) -> None:
    from fongbe_asr.zipformer.zipformer import CompactRelPositionalEncoding, SimpleDownsample

    repl = {name: (PosEncOnnx(m) if isinstance(m, CompactRelPositionalEncoding) else DownsampleOnnx(m))
            for name, m in model.named_modules() if isinstance(m, (CompactRelPositionalEncoding, SimpleDownsample))}
    for name, new in repl.items():
        parent, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), child, new)


class OnnxCTC(torch.nn.Module):
    def __init__(self, model: ZipformerCTC):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, x_lens: torch.Tensor):
        return self.model(x, x_lens)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True, help="best.pt ou averaged.pt (champ model + config)")
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--check-wavs", nargs="*", type=Path, default=[], help="wav de contrôle torch vs ONNX")
    a = ap.parse_args()

    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    vocab = len(a.tokens.read_text(encoding="utf-8").splitlines())
    model = ZipformerCTC(vocab, ck.get("encoder") or ck["config"])
    model.load_state_dict(ck["model"])
    model.eval()
    with torch.no_grad():
        x = torch.randn(1, 777, 80)
        ref = model(x, torch.tensor([777]))[0]
        make_exportable(model)
        diff = (model(x, torch.tensor([777]))[0] - ref).abs().max().item()
    print(f"remplacement des modules : écart max {diff:.2e}")
    assert diff < 1e-3, diff
    convert_scaled_to_non_scaled(model, inplace=True, is_onnx=True)
    wrapper = OnnxCTC(model).eval()

    a.out.mkdir(parents=True, exist_ok=True)
    fp32, int8 = a.out / "model.onnx", a.out / "model.int8.onnx"
    x = torch.randn(1, 500, 80)
    x_lens = torch.tensor([500], dtype=torch.int64)
    with torch.no_grad():
        torch.onnx.export(wrapper, (x, x_lens), str(fp32), opset_version=a.opset, dynamo=False,
                          input_names=["x", "x_lens"], output_names=["log_probs", "out_lens"],
                          dynamic_axes={"x": {0: "N", 1: "T"}, "x_lens": {0: "N"},
                                        "log_probs": {0: "N", 1: "T_out"}, "out_lens": {0: "N"}})
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    shutil.copy(a.tokens, a.out / "tokens.txt")
    for p in (fp32, int8):
        print(f"{p} : {p.stat().st_size / 1e6:.1f} Mo")

    # contrôle : mêmes argmax que torch (fp32) et proportion de trames identiques (int8)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sessions = {p.name: ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"]) for p in (fp32, int8)}
    inputs = [torch.from_numpy(fbank(_read(w)))[None] for w in a.check_wavs] or [torch.randn(1, 300, 80),
                                                                                  torch.randn(1, 1234, 80)]
    for feats in inputs:
        lens = torch.tensor([feats.shape[1]], dtype=torch.int64)
        with torch.no_grad():
            ref, ref_lens = wrapper(feats, lens)
        for name, s in sessions.items():
            lp, ol = s.run(None, {"x": feats.numpy(), "x_lens": lens.numpy()})
            same = (lp.argmax(-1) == ref.numpy().argmax(-1)).mean()
            print(f"  T={feats.shape[1]:5d} {name:16s} écart max {np.abs(lp - ref.numpy()).max():.2e}  "
                  f"argmax identiques {same:.1%}  longueurs {ol.tolist()} / {ref_lens.tolist()}")
    return 0


def _read(path: Path) -> np.ndarray:
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32")
    assert sr == 16000, f"{path} : {sr} Hz"
    return wav if wav.ndim == 1 else wav.mean(axis=1)


if __name__ == "__main__":
    sys.exit(main())
