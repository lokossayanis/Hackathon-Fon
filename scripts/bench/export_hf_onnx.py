#!/usr/bin/env python
"""Exporte un encodeur Hugging Face (wav2vec2 / XLS-R / w2v-BERT 2.0) en ONNX fp32 avec une tête CTC (issue #5).

Pour mesurer la vitesse, les poids pré-entraînés suffisent, et même `--random` (poids aléatoires) : la tête CTC est une simple couche linéaire initialisée au
hasard (`--vocab` sorties, ordre de grandeur de notre inventaire de caractères), dont le coût est négligeable.

    python scripts/bench/export_hf_onnx.py facebook/wav2vec2-xls-r-300m models/xlsr300m/model.onnx
    python scripts/bench/export_hf_onnx.py facebook/w2v-bert-2.0 models/w2vbert/model.onnx

Entrées du graphe : `input_values` (1, T) pour wav2vec2, `input_features` (1, T, 160) pour w2v-BERT.
Sortie : `logits` (1, T', vocab). Les poids sont écrits en données externes (modèles > 2 Go).
"""
import argparse
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel


class CTCWrapper(torch.nn.Module):
    def __init__(self, encoder, hidden, vocab):
        super().__init__()
        self.encoder = encoder
        self.head = torch.nn.Linear(hidden, vocab)

    def forward(self, x):
        h = self.encoder(x).last_hidden_state
        return torch.log_softmax(self.head(h), dim=-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model_id")
    ap.add_argument("output")
    ap.add_argument("--vocab", type=int, default=64)
    ap.add_argument("--layers", type=int, help="ne garder que les N premières couches (test d'élagage)")
    ap.add_argument("--seconds", type=float, default=8.0, help="durée de l'exemple de traçage")
    ap.add_argument("--random", action="store_true",
                    help="poids aléatoires depuis la config seule (pas de téléchargement) : même coût de calcul, "
                         "même taille, valable pour la vitesse et la RAM, PAS pour la précision")
    a = ap.parse_args()

    cfg = AutoConfig.from_pretrained(a.model_id)
    if a.layers:
        cfg.num_hidden_layers = a.layers
    torch.manual_seed(0)
    if a.random:
        enc = AutoModel.from_config(cfg).eval()
    else:
        enc = AutoModel.from_pretrained(a.model_id, config=cfg, dtype=torch.float32).eval()
    model = CTCWrapper(enc, cfg.hidden_size, a.vocab).eval()

    is_bert = cfg.model_type == "wav2vec2-bert"
    if is_bert:
        x = torch.randn(1, int(a.seconds * 50), 160)
        name, axes = "input_features", {0: "batch", 1: "frames"}
    else:
        x = torch.randn(1, int(a.seconds * 16000))
        name, axes = "input_values", {0: "batch", 1: "samples"}

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(model, (x,), str(out), input_names=[name], output_names=["logits"],
                          dynamic_axes={name: axes, "logits": {0: "batch", 1: "time"}},
                          opset_version=17, dynamo=False, external_data=True)
    size = sum(f.stat().st_size for f in out.parent.iterdir() if f.is_file())
    print(f"{a.model_id} ({sum(p.numel() for p in model.parameters()) / 1e6:.0f} M param) → {out} ({size / 1e6:.0f} Mo)")


if __name__ == "__main__":
    main()
