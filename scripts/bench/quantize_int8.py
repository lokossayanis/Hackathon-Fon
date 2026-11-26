#!/usr/bin/env python
"""Quantification dynamique int8 d'un modèle ONNX, MatMul seulement par défaut (issue #5).

Les convolutions (extracteur CNN de wav2vec2, convolution positionnelle, modules conv des Conformer) restent en fp32 :
c'est la recette du rapport stack, la quantification des Conv dégrade fortement certains modèles de parole.

    python scripts/bench/quantize_int8.py models/xlsr300m/model.onnx models/xlsr300m-int8/model.int8.onnx
"""
import argparse
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--ops", nargs="+", default=["MatMul", "Gemm"], help="types d'opérateurs à quantifier")
    ap.add_argument("--per-channel", action="store_true")
    ap.add_argument("--reduce-range", action="store_true", help="poids 7 bits (CPU sans VNNI)")
    a = ap.parse_args()

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(a.input, str(out), op_types_to_quantize=a.ops, per_channel=a.per_channel,
                     reduce_range=a.reduce_range, weight_type=QuantType.QInt8)
    size = sum(f.stat().st_size for f in out.parent.iterdir() if f.is_file() and f.suffix != ".txt")
    print(f"{a.input} → {out} ({size / 1e6:.0f} Mo, ops {a.ops})")


if __name__ == "__main__":
    main()
