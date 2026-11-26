"""Élève compact (#15) : Zipformer2 (icefall) + tête CTC sur les caractères tonals.

Briques partagées par l'entraînement (`scripts/train_student.py`) et, plus tard, l'export ONNX / l'inférence CPU :
  - `fbank()`        : 80 fbank Kaldi en NumPy (kaldi-native-fbank), identiques à l'entraînement et à l'inférence
  - `CharTokenizer`  : schéma `char` de `units.py` (NFD, chaque marque de ton est un token) + blank CTC
  - `ZipformerCTC`   : encodeur Zipformer2 + Linear + log-softmax, sortie à 25 trames/s (ou 50 : `output_rate`)
  - `greedy_decode()`: décodage CTC glouton

    from fongbe_asr.student import ZipformerCTC, CharTokenizer
    model = ZipformerCTC(vocab_size=len(tok), config="small")
"""
from __future__ import annotations

import unicodedata
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .features import NUM_MEL, SAMPLE_RATE, fbank  # noqa: F401  (réexportés)
from .units import get_scheme

warnings.filterwarnings("ignore", message=r".*torch\.cuda\.amp\.custom_(fwd|bwd).*", category=FutureWarning)

from .zipformer.scaling import ScheduledFloat  # noqa: E402
from .zipformer.subsampling import Conv2dSubsampling  # noqa: E402
from .zipformer.zipformer import Zipformer2  # noqa: E402

BLANK = "<blk>"

# Configurations d'icefall (egs/librispeech/ASR/zipformer/RESULTS.md) : small ≈ 22 M, medium ≈ 65 M paramètres
# avec un décodeur transducteur ; ici, en CTC seul, small ≈ 21 M.
_COMMON = dict(downsampling_factor="1,2,4,8,4,2", num_heads="4,4,4,8,4,4", query_head_dim="32", value_head_dim="12",
               pos_head_dim="4", pos_dim=48, cnn_module_kernel="31,31,15,15,15,31")
CONFIGS = {
    "small": dict(_COMMON, num_encoder_layers="2,2,2,2,2,2", feedforward_dim="512,768,768,768,768,768",
                  encoder_dim="192,256,256,256,256,256", encoder_unmasked_dim="192,192,192,192,192,192"),
    "medium": dict(_COMMON, num_encoder_layers="2,2,3,4,3,2", feedforward_dim="512,768,1024,1536,1024,768",
                   encoder_dim="192,256,384,512,384,256", encoder_unmasked_dim="192,192,256,256,256,192"),
}


# ---------------------------------------------------------------- features (fbank : voir features.py)
def num_output_frames(num_feature_frames: int | torch.Tensor, output_rate: int = 25):
    """Nombre de trames en sortie du modèle (25 ou 50/s) pour T trames de features (100/s)."""
    embed = (num_feature_frames - 7) // 2                       # Conv2dSubsampling : 50 trames/s
    return embed if output_rate == 50 else (embed + 1) // 2


# ---------------------------------------------------------------- tokens
class CharTokenizer:
    """Caractères NFD de `tonal_target` (schéma `char` de units.py), `|` entre les mots, blank en position 0."""

    def __init__(self, symbols: list[str]):
        self.symbols = [BLANK] + [s for s in symbols if s != BLANK]
        self.index = {s: i for i, s in enumerate(self.symbols)}
        self.scheme = get_scheme("char")

    @classmethod
    def build(cls, texts: list[str]) -> "CharTokenizer":
        scheme = get_scheme("char")
        return cls(sorted({t for text in texts for t in scheme.encode(text)}))

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        symbols = [line.rstrip("\n").split(" ")[0] for line in Path(path).read_text(encoding="utf-8").splitlines()]
        return cls(symbols)

    def save(self, path: Path) -> None:
        Path(path).write_text("".join(f"{s} {i}\n" for i, s in enumerate(self.symbols)), encoding="utf-8")

    def __len__(self) -> int:
        return len(self.symbols)

    @property
    def blank_id(self) -> int:
        return 0

    def encode(self, text: str) -> list[int]:
        """Les caractères hors vocabulaire sont ignorés (ils n'existent pas dans le train)."""
        return [self.index[t] for t in self.scheme.encode(text) if t in self.index]

    def decode(self, ids: list[int]) -> str:
        """ids sans blank → texte tonalisé NFC (prêt pour `syllabify`)."""
        tokens = [self.symbols[i] for i in ids if 0 < i < len(self.symbols)]
        return unicodedata.normalize("NFC", self.scheme.decode(tokens))


def ctc_frames_needed(ids: list[int]) -> int:
    """Trames minimales pour un alignement CTC : un par token + un blank entre deux tokens identiques."""
    return len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))


# ---------------------------------------------------------------- modèle
def make_pad_mask(lengths: torch.Tensor, max_len: int = 0) -> torch.Tensor:
    """True aux positions de padding, forme (N, T)."""
    max_len = max(max_len, int(lengths.max()))
    return torch.arange(max_len, device=lengths.device).expand(lengths.numel(), max_len) >= lengths.unsqueeze(-1)


def _ints(s) -> tuple[int, ...]:
    return tuple(int(x) for x in str(s).split(","))


class ZipformerCTC(nn.Module):
    def __init__(self, vocab_size: int, config: str | dict = "small"):
        super().__init__()
        cfg = CONFIGS[config] if isinstance(config, str) else config
        self.config = dict(cfg)
        # 25 trames/s (défaut d'icefall) ou 50 : on saute alors le dernier sous-échantillonnage ×2 de l'encodeur, pour
        # suivre trame à trame un professeur à 50 trames/s (distillation, #15) ; le reste du réseau est inchangé.
        self.output_rate = int(cfg.get("output_rate", 25))
        assert self.output_rate in (25, 50), self.output_rate
        dims = _ints(cfg["encoder_dim"])
        self.encoder_embed = Conv2dSubsampling(
            in_channels=NUM_MEL, out_channels=dims[0], dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)))
        self.encoder = Zipformer2(
            output_downsampling_factor=2,
            downsampling_factor=_ints(cfg["downsampling_factor"]),
            num_encoder_layers=_ints(cfg["num_encoder_layers"]),
            encoder_dim=dims,
            encoder_unmasked_dim=_ints(cfg["encoder_unmasked_dim"]),
            query_head_dim=_ints(cfg["query_head_dim"]),
            pos_head_dim=_ints(cfg["pos_head_dim"]),
            value_head_dim=_ints(cfg["value_head_dim"]),
            pos_dim=int(cfg["pos_dim"]),
            num_heads=_ints(cfg["num_heads"]),
            feedforward_dim=_ints(cfg["feedforward_dim"]),
            cnn_module_kernel=_ints(cfg["cnn_module_kernel"]),
            dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
            warmup_batches=4000.0,
            causal=False,
            chunk_size=(-1,),
            left_context_frames=(-1,),
        )
        if self.output_rate == 50:
            self.encoder.downsample_output = nn.Identity()
        self.ctc_output = nn.Sequential(nn.Dropout(p=0.1), nn.Linear(max(dims), vocab_size), nn.LogSoftmax(dim=-1))

    def forward(self, x: torch.Tensor, x_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x (N, T, 80), x_lens (N,) → log-probas (N, T', V) et longueurs (N,), T' ≈ T / 4 (ou T / 2 à 50 trames/s)."""
        x, x_lens = self.encoder_embed(x, x_lens)
        mask = make_pad_mask(x_lens, x.size(1))
        out, out_lens = self.encoder(x.permute(1, 0, 2), x_lens, mask)
        if self.output_rate == 50:
            out_lens = x_lens
        return self.ctc_output(out.permute(1, 0, 2)), out_lens


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- décodage
def greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor, blank: int = 0) -> list[list[int]]:
    """CTC glouton : argmax, fusion des répétitions, suppression des blanks."""
    best = log_probs.argmax(dim=-1).cpu().numpy()
    out = []
    for seq, n in zip(best, lengths.cpu().tolist()):
        seq = seq[:n]
        keep = np.ones(len(seq), dtype=bool)
        keep[1:] = seq[1:] != seq[:-1]
        out.append([int(t) for t in seq[keep] if t != blank])
    return out
