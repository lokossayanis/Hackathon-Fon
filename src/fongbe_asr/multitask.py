"""Tête CTC auxiliaire sans tons (issue #14) : exploiter l'incertain pour les segments sans recopier ses tons.

Deux têtes sur le même encodeur Omnilingual :
- **tonale** (`model.ctc_head`, 36 symboles) : apprend seulement sur les sources aux tons fiables (fiable, Bible) ;
- **sans tons** (`AuxHead`, 31 symboles = les 36 moins les 5 marques de ton) : apprend sur **tout**, incertain compris.

    perte = CTC_tonale(extraits fiables) + aux_weight × CTC_sans_tons(tous les extraits)

À l'inférence, seule la tête tonale sert : la tête auxiliaire est sauvegardée à part (`aux_head.pt`) et n'entre pas
dans `model/`, donc ni l'export ONNX, ni la taille, ni le RTF ne changent.

L'A/B #9 a montré pourquoi deux têtes : en tête unique, une cible sans tons apprend au modèle à omettre les tons
(variante C : TER 8,2 → 14,2 %), alors que les segments de l'incertain aident sur un domaine nouveau.
"""
from __future__ import annotations

import unicodedata as ud
from pathlib import Path

import torch
import torch.nn.functional as F

from fongbe_asr import omni
from fongbe_asr.ctc_train import SpeechSet

TONE_MARKS = {"̀", "́", "̂", "̄", "̌"}   # grave, aigu, circonflexe, macron, caron
DEFAULT_TONAL_SOURCES = ("reliable", "religious")


def toneless(target: str) -> str:
    """Cible sans aucune marque de ton (NFD), y compris sur une consonne (`ń` → `n`) : la tête n'apprend que les
    segments. Différent de `normalize.strip_tones`, qui garde `ń` et le recompose en un caractère hors vocabulaire."""
    return "".join(ch for ch in ud.normalize("NFD", target) if ch not in TONE_MARKS)


def toneless_vocab(vocab: list[str]) -> list[str]:
    return [t for t in vocab if t not in TONE_MARKS]


class AuxHead(torch.nn.Module):
    """Linear encodeur → vocabulaire sans tons, initialisé en recopiant les lignes de la tête tonale (mêmes lettres,
    même blank) : au départ, les deux têtes donnent la même chose une fois les tons retirés."""

    def __init__(self, tonal_head: torch.nn.Linear, vocab: list[str], plain_vocab: list[str]):
        super().__init__()
        self.linear = torch.nn.Linear(tonal_head.in_features, len(plain_vocab), bias=tonal_head.bias is not None,
                                      device=tonal_head.weight.device, dtype=tonal_head.weight.dtype)
        index = {t: i for i, t in enumerate(vocab)}
        with torch.no_grad():
            for j, tok in enumerate(plain_vocab):
                self.linear.weight[j] = tonal_head.weight[index[tok]]
                if self.linear.bias is not None:
                    self.linear.bias[j] = tonal_head.bias[index[tok]]

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.linear(hidden)


class MultiTaskSet(SpeechSet):
    """Comme SpeechSet, plus la cible sans tons et un drapeau « tons fiables » par extrait."""

    def __init__(self, rows: list[dict], data_root: Path, vocab: list[str], plain_vocab: list[str],
                 tonal_sources=DEFAULT_TONAL_SOURCES):
        super().__init__(rows, data_root, vocab)
        self.plain = [omni.encode(toneless(r["target"]), plain_vocab) for r in rows]
        self.tonal = [r.get("source") in tonal_sources and not r.get("tones_masked") for r in rows]

    def __getitem__(self, i: int) -> dict:
        item = super().__getitem__(i)
        item["plain_labels"] = self.plain[i]
        item["tonal"] = self.tonal[i]
        return item


class MultiTaskCollator:
    def __init__(self, collator):
        self.base = collator   # ctc_train.Collator : audio + labels tonals

    def __call__(self, items: list[dict]) -> dict:
        batch = self.base(items)
        n = max(len(x["plain_labels"]) for x in items)
        plain = torch.full((len(items), max(n, 1)), -100, dtype=torch.long)
        for i, x in enumerate(items):
            plain[i, :len(x["plain_labels"])] = torch.tensor(x["plain_labels"], dtype=torch.long)
        batch["plain_labels"] = plain
        batch["tonal"] = torch.tensor([x["tonal"] for x in items], dtype=torch.bool)
        return batch


def _ctc_per_utt(logits: torch.Tensor, lengths: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Perte CTC par extrait, divisée par la longueur de la cible (comme la réduction `mean` de PyTorch)."""
    log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)        # (T, B, V)
    mask = labels >= 0
    target_lengths = mask.sum(-1)
    flat = labels[mask]
    loss = F.ctc_loss(log_probs, flat, lengths, target_lengths, blank=0, reduction="none", zero_infinity=True)
    return loss / target_lengths.clamp(min=1)


def multitask_loss(model, aux: AuxHead, batch: dict, aux_weight: float) -> tuple[torch.Tensor, dict]:
    """Passe avant partagée + les deux pertes. Renvoie (perte totale, détail pour le log)."""
    enc = model.model(input_values=batch["input_values"], padding_mask=batch.get("padding_mask"),
                      output_attention_mask=True)
    hidden = enc.last_hidden_state
    lengths = enc.attention_mask.sum(-1)
    tonal = batch["tonal"]
    zero = hidden.new_zeros(())
    tonal_loss = zero
    if tonal.any():
        per_utt = _ctc_per_utt(model.ctc_head(hidden[tonal]), lengths[tonal], batch["labels"][tonal])
        tonal_loss = per_utt.mean()
    plain_loss = _ctc_per_utt(aux(hidden), lengths, batch["plain_labels"]).mean()
    total = tonal_loss + aux_weight * plain_loss
    return total, {"tonal": float(tonal_loss.detach()), "plain": float(plain_loss.detach()),
                   "n_tonal": int(tonal.sum())}
