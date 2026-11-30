#!/usr/bin/env python
"""Stocke en fp16 les gros poids de convolution restés en fp32 dans un ONNX int8 (taille du système livré, #19).

    python scripts/export/fp16_conv_weights.py IN.onnx OUT.onnx [--min-mb 1]

`quantize_dynamic` ne quantifie que MatMul / Gemm : les convolutions gardent leurs poids en fp32. Dans le 300M, ce sont
52 Mo, dont 33,5 Mo pour la convolution de positions. Chaque poids de Conv de plus de --min-mb est écrit en fp16 et
suivi d'un nœud Cast vers fp32 ; ONNX Runtime replie ce Cast au chargement (constant folding). Le calcul reste en
fp32 : seul l'arrondi des poids en fp16 change le résultat. Sur disque, ces poids pèsent moitié moins.

Mesuré sur le 300M avg12 (300 extraits de val_general, glouton) : `--only encode_positions` (−16,8 Mo) donne un WER
de 15,07 % contre 15,03 % (bruit : l'int8 dynamique amplifie toute petite perturbation, 71 textes sur 300 changent
dans les deux sens) ; toutes les convolutions (−25,2 Mo) donnent 15,20 %. On ne convertit donc que celle des positions.
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def convert(inp: Path, out: Path, min_mb: float = 1.0, only: str | None = None) -> list[str]:
    """Écrit `out` ; renvoie les noms des poids passés en fp16."""
    m = onnx.load(str(inp))
    g = m.graph
    inits = {t.name: t for t in g.initializer}
    conv_weights = {n.input[1] for n in g.node if n.op_type == "Conv" and len(n.input) > 1}
    done, saved = [], 0
    for name in sorted(conv_weights):
        t = inits.get(name)
        if t is None or t.data_type != onnx.TensorProto.FLOAT or (only and only not in name):
            continue
        w = numpy_helper.to_array(t)
        if w.nbytes < min_mb * 1e6:
            continue
        half = numpy_helper.from_array(w.astype(np.float16), name + "_fp16")
        g.initializer.remove(t)
        g.initializer.append(half)
        g.node.insert(0, helper.make_node("Cast", [half.name], [name], to=onnx.TensorProto.FLOAT,
                                          name=name + "_cast"))
        done.append(name)
        saved += w.nbytes // 2
    big = sum(t.ByteSize() for t in g.initializer) > 1.8e9
    onnx.save_model(m, str(out), save_as_external_data=big)
    print(f"{len(done)} poids de convolution en fp16, {saved / 1e6:.1f} Mo gagnés ; taille {out.stat().st_size / 1e6:.1f} Mo")
    for n in done:
        print("  ", n)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inp", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-mb", type=float, default=1.0)
    ap.add_argument("--only", help="ne convertir que les poids dont le nom contient ce texte (ex. encode_positions)")
    a = ap.parse_args()
    convert(a.inp, a.out, a.min_mb, a.only)


if __name__ == "__main__":
    main()
