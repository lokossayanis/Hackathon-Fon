#!/usr/bin/env python
"""Taille, RTF et RAM 1 thread d'Omnilingual CTC exporté avec L couches (poids aléatoires), pour extrapoler le 1B (#7).

    python scripts/bench/bench_omni_scaling.py --hub hf-audio/omniasr-ctc-1b-v2 --layers 8 16 [--pos-conv] [--int4]

Pour chaque L : architecture HF (config seule, aucun poids téléchargé) réduite à L couches, tête de 36 symboles, export
ONNX fp32, puis quantification int8 dynamique des MatMul/Gemm (comme `export_omni.py`). `--pos-conv` quantifie aussi en
int8 la convolution de positions (`encode_positions`, 13 M paramètres sur le 1B, en fp32 sinon) ; les convolutions du
front-end restent en fp32 (les quantifier ralentit beaucoup). `--int4` mesure aussi l'int4 par blocs (MatMulNBits).
L'inférence tourne dans un processus neuf, avec les réglages d'ONNX Runtime de `infer.py` : RTF sur 3 × 20 s d'audio,
pic de RAM sur un morceau de `--chunk-s` secondes (VmHWM, remis à zéro au lancement : ru_maxrss hériterait du
processus parent). `--no-prepack` désactive la copie pré-emballée des poids d'ONNX Runtime (environ 0,7 × la taille
des poids en moins, un peu plus lent).
Taille, RTF et RAM sont affines en L : deux valeurs de L suffisent pour extrapoler au modèle complet.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RUN = r"""
import sys, time, numpy as np, onnxruntime as ort
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL; so.enable_cpu_mem_arena = False; so.enable_mem_pattern = False
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
if sys.argv[2] == "1":
    so.add_session_config_entry("session.disable_prepacking", "1")
s = ort.InferenceSession(sys.argv[1], so, providers=["CPUExecutionProvider"])
x = np.random.default_rng(0).normal(scale=0.1, size=(1, int(16000 * float(sys.argv[3])))).astype(np.float32)
s.run(None, {"input_values": x})
ram = next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmHWM")) * 1024 / 1e9
t = time.perf_counter()
for _ in range(3):
    s.run(None, {"input_values": x[:, :16000 * 20] if x.shape[1] >= 16000 * 20 else x})
print((time.perf_counter() - t) / (3 * min(x.shape[1], 16000 * 20) / 16000), ram)
"""


def export(hub, layers, out):
    import torch
    from transformers import AutoConfig, OmniASRForCTC
    sys.path.insert(0, str(ROOT / "scripts/export"))
    from export_omni import Wrapper
    cfg = AutoConfig.from_pretrained(hub)
    cfg.vocab_size = 36
    cfg.audio_config.num_hidden_layers = layers
    torch.manual_seed(0)
    model = OmniASRForCTC(cfg).eval()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    with torch.no_grad():
        torch.onnx.export(Wrapper(model).eval(), (torch.randn(1, 16000 * 6),), str(out / "fp32.onnx"),
                          input_names=["input_values"], output_names=["logits"],
                          dynamic_axes={"input_values": {1: "samples"}, "logits": {1: "frames"}},
                          opset_version=17, dynamo=False, external_data=True)
    return params


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hub", default="hf-audio/omniasr-ctc-1b-v2")
    ap.add_argument("--layers", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--pos-conv", action="store_true")
    ap.add_argument("--int4", action="store_true")
    ap.add_argument("--no-prepack", action="store_true", help="session.disable_prepacking : une seule copie des poids")
    ap.add_argument("--chunk-s", type=float, default=25.0, help="longueur du morceau pour le pic de RAM")
    a = ap.parse_args()

    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    rows = []
    for L in a.layers:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            params = export(a.hub, L, d)
            fp32 = str(d / "fp32.onnx")
            convs = [n.name for n in onnx.load(fp32, load_external_data=False).graph.node if n.op_type == "Conv"]
            ops = ["MatMul", "Gemm"] + (["Conv"] if a.pos_conv else [])
            excl = [n for n in convs if "encode_positions" not in n] if a.pos_conv else []
            quantize_dynamic(fp32, str(d / "int8.onnx"), op_types_to_quantize=ops, weight_type=QuantType.QInt8,
                             nodes_to_exclude=excl)
            variants = ["int8"]
            if a.int4:
                from onnxruntime.quantization.matmul_nbits_quantizer import (DefaultWeightOnlyQuantConfig,
                                                                              MatMulNBitsQuantizer)
                q = MatMulNBitsQuantizer(onnx.load(fp32), algo_config=DefaultWeightOnlyQuantConfig(
                    block_size=32, is_symmetric=True, accuracy_level=4))
                q.process()
                q.model.save_model_to_file(str(d / "int4.onnx"), use_external_data_format=True)
                variants.append("int4")
            row = {"layers": L, "params_M": round(params, 1)}
            for v in variants:
                size = sum(f.stat().st_size for f in d.iterdir() if f.name.startswith(v)) / 1e6
                out = subprocess.run([sys.executable, "-c", RUN, str(d / f"{v}.onnx"),
                                      "1" if a.no_prepack else "0", str(a.chunk_s)], capture_output=True, text=True,
                                     env={"OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"}, check=True).stdout.split()
                row[v] = {"mb": round(size, 1), "rtf": round(float(out[0]), 4), "ram_gb": round(float(out[1]), 3)}
            print(json.dumps(row), flush=True)
            rows.append(row)
    if len(rows) >= 2:
        r0, r1 = rows[0], rows[-1]
        from transformers import AutoConfig
        full = AutoConfig.from_pretrained(a.hub).audio_config.num_hidden_layers
        for v in [k for k in r0 if k.startswith("int")]:
            ext = {m: round(r0[v][m] + (r1[v][m] - r0[v][m]) * (full - r0["layers"]) / (r1["layers"] - r0["layers"]), 3)
                   for m in ("mb", "rtf", "ram_gb")}
            print(f"extrapolé à {full} couches, {v} : {ext}")


if __name__ == "__main__":
    main()
