"""Inférence CPU de l'élève Zipformer-CTC exporté en ONNX (scripts/export_student_onnx.py), sans torch.

Chaîne complète : wav 16 kHz → fbank 80 (kaldi-native-fbank) → ONNX Runtime (1 thread par défaut) → CTC glouton
→ texte tonalisé NFC. Dépendances : numpy, soundfile, kaldi-native-fbank, onnxruntime.

    from fongbe_asr.infer_onnx import StudentONNX
    asr = StudentONNX("runs/student-small/onnx/model.int8.onnx")
    asr.transcribe_file("x.wav")
"""
from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np

from .features import SAMPLE_RATE, fbank

WORD = "|"


class StudentONNX:
    def __init__(self, model: str | Path, tokens: str | Path | None = None, threads: int = 1):
        import onnxruntime as ort

        model = Path(model)
        tokens = Path(tokens) if tokens else model.parent / "tokens.txt"
        self.symbols = [line.split(" ")[0] for line in tokens.read_text(encoding="utf-8").splitlines()]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])

    def decode(self, ids: np.ndarray) -> str:
        """Glouton : fusion des répétitions, suppression des blanks (id 0), `|` = espace entre mots."""
        keep = np.ones(len(ids), dtype=bool)
        keep[1:] = ids[1:] != ids[:-1]
        chars = "".join(self.symbols[i] for i in ids[keep] if i != 0)
        return unicodedata.normalize("NFC", " ".join(w for w in chars.split(WORD) if w))

    def transcribe(self, wav: np.ndarray) -> str:
        feats = fbank(wav)
        if len(feats) < 16:                      # trop court pour la sous-échantillonnage (< 0,16 s)
            return ""
        lp, lens = self.session.run(None, {"x": feats[None], "x_lens": np.array([len(feats)], dtype=np.int64)})
        return self.decode(lp[0, : int(lens[0])].argmax(-1))

    def transcribe_file(self, path: str | Path) -> str:
        import soundfile as sf

        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if sr != SAMPLE_RATE:                    # le corpus est en 16 kHz ; filet de sécurité (interpolation linéaire)
            n = int(round(len(wav) * SAMPLE_RATE / sr))
            wav = np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav).astype(np.float32)
        return self.transcribe(wav)
