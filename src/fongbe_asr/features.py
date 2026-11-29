"""Features acoustiques de l'élève (#15), sans torch : partagées par l'entraînement et l'inférence ONNX sur CPU.

80 fbank Kaldi (kaldi-native-fbank), 100 trames/s, mêmes réglages que lhotse/icefall : dither 0, snip_edges False,
high_freq -400, signal mis à l'échelle int16.
"""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000
NUM_MEL = 80

_OPTS = None


def _fbank_options():
    import kaldi_native_fbank as knf

    o = knf.FbankOptions()
    o.frame_opts.samp_freq = SAMPLE_RATE
    o.frame_opts.dither = 0.0
    o.frame_opts.snip_edges = False
    o.mel_opts.num_bins = NUM_MEL
    o.mel_opts.high_freq = -400
    return o


def fbank(wav: np.ndarray) -> np.ndarray:
    """wav float32 mono 16 kHz dans [-1, 1] → (T, 80) float32, 100 trames/s."""
    global _OPTS
    import kaldi_native_fbank as knf

    if _OPTS is None:
        _OPTS = _fbank_options()
    fb = knf.OnlineFbank(_OPTS)
    fb.accept_waveform(SAMPLE_RATE, (np.asarray(wav, dtype=np.float32) * 32768.0).tolist())
    fb.input_finished()
    n = fb.num_frames_ready
    if n == 0:
        return np.zeros((0, NUM_MEL), dtype=np.float32)
    return np.stack([fb.get_frame(i) for i in range(n)]).astype(np.float32)


# ---------------------------------------------------------------- w2v-BERT 2.0 (#19)
# Recalcul en NumPy seul du `SeamlessM4TFeatureExtractor` de transformers (pas de transformers dans le système livré) :
# 80 log-mel Kaldi (fenêtre povey 25 ms, pas 10 ms, snip_edges, pré-accentuation 0,97, DC retiré, FFT 512, échelle mel
# Kaldi triangulaire dans l'espace mel, plancher 1,19e-7), normalisation moyenne / variance par bande sur l'extrait
# (ddof = 1), puis empilement de 2 trames → 160 valeurs à 50 trames/s. Nombre impair de trames : HF ajoute une trame de
# remplissage (`padding_value` du preprocessor_config.json : 1 pour nos poids) et la masque (attention_mask = 0 sur la
# dernière trame empilée), reproduit ici.
W2V_FRAME, W2V_HOP, W2V_FFT, W2V_STRIDE = 400, 160, 512, 2
_W2V = {}


def _w2v_constants():
    if not _W2V:
        n = np.arange(W2V_FRAME, dtype=np.float64)
        _W2V["window"] = (0.5 - 0.5 * np.cos(2 * np.pi * n / (W2V_FRAME - 1))) ** 0.85          # povey, non périodique
        mel = lambda f: 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)          # noqa: E731  (Kaldi)
        bins = mel(np.linspace(0, SAMPLE_RATE // 2, W2V_FFT // 2 + 1))
        edges = np.linspace(mel(20.0), mel(SAMPLE_RATE // 2), NUM_MEL + 2)
        left, center, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
        up, down = (bins[None] - left) / (center - left), (right - bins[None]) / (right - center)
        _W2V["mel"] = np.maximum(0.0, np.minimum(up, down)).T                                    # (257, 80)
    return _W2V


def w2vbert_features(wav: np.ndarray, padding_value: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """wav float32 mono 16 kHz dans [-1, 1] → (input_features (T', 160) float32, attention_mask (T',) int64), 50 trames/s.

    Identique au `SeamlessM4TFeatureExtractor` (un extrait par appel) ; T' = 0 si l'extrait fait moins de 25 ms."""
    c = _w2v_constants()
    x = np.asarray(wav, dtype=np.float64).reshape(-1) * 32768.0
    if len(x) < W2V_FRAME:
        return np.zeros((0, NUM_MEL * W2V_STRIDE), np.float32), np.zeros(0, np.int64)
    n = 1 + (len(x) - W2V_FRAME) // W2V_HOP
    frames = np.lib.stride_tricks.sliding_window_view(x, W2V_FRAME)[::W2V_HOP][:n].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1].copy()
    frames[:, 0] *= 1 - 0.97
    spec = np.abs(np.fft.rfft(frames * c["window"], n=W2V_FFT)) ** 2
    feats = np.log(np.maximum(spec @ c["mel"], 1.192092955078125e-07))
    if n > 1:
        feats = (feats - feats.mean(0)) / np.sqrt(feats.var(0, ddof=1) + 1e-7)
    mask = np.ones(n, np.int64)
    if n % W2V_STRIDE:
        feats = np.concatenate([feats, np.full((1, NUM_MEL), padding_value)])
        mask = np.concatenate([mask, [0]])
    feats = feats.reshape(-1, NUM_MEL * W2V_STRIDE).astype(np.float32)
    return feats, mask[W2V_STRIDE - 1::W2V_STRIDE].copy()
