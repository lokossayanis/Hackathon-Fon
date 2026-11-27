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
