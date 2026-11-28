#!/usr/bin/env python
"""Exporte l'encodeur isolé d'un Omnilingual CTC fine-tuné : livrable du top 10, utilisé pour l'analyse des tons
du papier de synthèse (#21).

    python scripts/export/export_encoder.py --model CHEMIN/model --out system/encoder [--dtype float16] \
        [--check data/manifests/val_general.jsonl --data data --n 8]

`--model` est un dossier Hugging Face `OmniASRForCTC` (sortie des notebooks Kaggle : `model/`). Le dossier de sortie
contient l'encodeur seul (`OmniASRAudioModel` : front-end convolutif + 24 couches Transformer, sans la tête CTC),
la configuration du pré-traitement, un README d'utilisation, `encoder_report.json` (parité, sommes SHA-256).

Parité vérifiée sur `--n` extraits réels : les 25 états cachés de l'encodeur rechargé seul doivent être identiques
à ceux du modèle complet, et la tête CTC appliquée à sa dernière couche doit redonner les logits du modèle.
"""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

README = """# Encodeur isolé — {name}

Encodeur acoustique du système livré pour « Frugal Tonal ASR for Fongbe » : Omnilingual ASR CTC-300M
(`hf-audio/omniasr-ctc-300m-v2`, Apache-2.0) fine-tuné sur les données du concours. Ce dossier contient
l'encodeur seul, sans la tête CTC ({vocab} symboles : caractères NFD, les tons sont des diacritiques séparés).

- Architecture : front-end convolutif (7 couches, trame de 20 ms) + {layers} couches Transformer, dimension {dim}.
- Entrée : audio mono 16 kHz, normalisé par le `processor` (moyenne nulle, variance unité par extrait).
- Poids : {dtype}, {size} Mo. Modèle d'origine : `{model}`.

```python
import soundfile as sf, torch
from transformers import AutoProcessor
from transformers.models.omniasr.modeling_omniasr import OmniASRAudioModel   # transformers >= 5.21

processor = AutoProcessor.from_pretrained("{out}")
encoder = OmniASRAudioModel.from_pretrained("{out}").eval()
audio, sr = sf.read("extrait.wav", dtype="float32")                          # 16 kHz mono
inputs = processor.feature_extractor([audio], sampling_rate=16000, return_tensors="pt")
with torch.no_grad():
    out = encoder(input_values=inputs["input_values"], output_hidden_states=True)
states = out.hidden_states        # 25 tenseurs (1, trames, {dim}) : sortie du front-end puis des {layers} couches
```

Une trame toutes les 20 ms. `hidden_states[-1]` est l'entrée de la tête CTC du système.
Le système livré (`infer.py`) utilise ce même modèle exporté en ONNX int8 ; ces poids sont la version non quantifiée.
Sondage du ton par couche sur la validation : `reports/tons.md` du dépôt.
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    ap.add_argument("--check", type=Path, help="manifeste JSONL d'extraits réels pour la parité")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()

    from transformers import AutoProcessor, OmniASRForCTC
    from transformers.models.omniasr.modeling_omniasr import OmniASRAudioModel

    processor = AutoProcessor.from_pretrained(a.model)
    full = OmniASRForCTC.from_pretrained(a.model).eval()
    a.out.mkdir(parents=True, exist_ok=True)
    copy.deepcopy(full.model.audio_tower).to(getattr(torch, a.dtype)).save_pretrained(a.out)   # référence intacte
    processor.save_pretrained(a.out)
    encoder = OmniASRAudioModel.from_pretrained(a.out, dtype=torch.float32).eval()

    report = {"model": str(a.model), "dtype": a.dtype, "class": "OmniASRAudioModel",
              "layers": encoder.config.num_hidden_layers, "hidden_size": encoder.config.hidden_size}
    if a.check:
        rows = [json.loads(line) for line in a.check.open(encoding="utf-8")][:a.n]
        worst_rel, same, frames = 0.0, 0, 0
        for r in rows:
            x, sr = sf.read(a.data / r["audio_path"], dtype="float32")
            assert sr == 16000, f"{r['audio_path']} : {sr} Hz"
            inputs = processor.feature_extractor([x], sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                ref = full(**inputs, output_hidden_states=True)
                out = encoder(input_values=inputs["input_values"], output_hidden_states=True)
                logits = full.ctc_head(out.last_hidden_state)
            # écart relatif : max |différence| / max |référence|, couche par couche (les états ont de grandes valeurs)
            worst_rel = max(worst_rel, max(float((p - q).abs().max() / p.abs().max())
                                           for p, q in zip(ref.hidden_states, out.hidden_states)))
            same += int((ref.logits.argmax(-1) == logits.argmax(-1)).sum())
            frames += logits.shape[1]
        report["parity"] = {"utterances": len(rows), "max_relative_diff_hidden_states": worst_rel,
                            "greedy_frame_agreement": same / frames}
        print(f"parité sur {len(rows)} extraits : écart relatif max des états {worst_rel:.2e}, "
              f"accord du glouton {100 * same / frames:.2f} % des trames")
        ok = worst_rel < 1e-5 and same == frames if a.dtype == "float32" else worst_rel < 1e-2 and same / frames > 0.995
        if not ok:
            print("ÉCHEC de la parité", file=sys.stderr)
            return 1

    weights = a.out / "model.safetensors"
    report["sha256"] = {p.name: sha256(p) for p in sorted(a.out.iterdir()) if p.is_file() and p.suffix in (".json", ".safetensors")}
    (a.out / "README.md").write_text(README.format(
        name=a.model.parent.name or a.model.name, vocab=full.config.vocab_size, layers=report["layers"],
        dim=report["hidden_size"], dtype=a.dtype, size=round(weights.stat().st_size / 1e6), model=a.model,
        out=a.out), encoding="utf-8")
    (a.out / "encoder_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"encodeur ({report['layers']} couches, {a.dtype}, {weights.stat().st_size / 1e6:.0f} Mo) → {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
