"""Outils pour fine-tuner Omnilingual ASR CTC (hf-audio/omniasr-ctc-*-v2, Apache-2.0) sur le fongbe.

Idée clé : le vocabulaire Omnilingual (10 288 symboles) contient déjà toutes nos lettres et les 5 diacritiques de ton
en symboles séparés (NFD). On remplace la tête CTC par une tête réduite à nos symboles en **recopiant les lignes
pré-entraînées** correspondantes, au lieu d'une tête aléatoire : le modèle part de ce qu'il sait déjà du fon.

Vocabulaire réduit : 0 = blank CTC (ligne `blank_token_id` d'Omnilingual, c.-à-d. <s>), 1 = espace, puis les caractères de `tonal_target`.
"""
from __future__ import annotations

import json
from pathlib import Path

BLANK = "<blank>"


def build_vocab(texts) -> list[str]:
    chars = sorted(set("".join(texts)) - {" "})
    return [BLANK, " ", *chars]


def save_vocab(vocab: list[str], path: Path) -> None:
    Path(path).write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")


def load_vocab(path: Path) -> list[str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _ctc_head(model: torch.nn.Module) -> tuple[torch.nn.Module, str, torch.nn.Linear]:
    """Le Linear de sortie (out_features == vocab_size), avec son parent et son nom d'attribut."""
    import torch   # importé ici : le décodage / l'évaluation n'ont pas besoin de torch
    size = model.config.vocab_size
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if isinstance(child, torch.nn.Linear) and child.out_features == size:
                return module, child_name, child
    raise RuntimeError(f"tête CTC (Linear → {size}) introuvable")


def shrink_ctc_head(model: torch.nn.Module, omni_vocab: dict[str, int], vocab: list[str]) -> dict:
    """Remplace la tête CTC par une tête sur `vocab`, initialisée depuis les lignes pré-entraînées."""
    import torch
    parent, attr, head = _ctc_head(model)
    blank_id = getattr(model.config, "blank_token_id", 0)   # <s> (id 0) chez Omnilingual, pas <pad>
    rows, missing = [], []
    for tok in vocab:
        if tok == BLANK:
            rows.append(blank_id)
        elif tok in omni_vocab:
            rows.append(omni_vocab[tok])
        else:
            rows.append(None)
            missing.append(tok)
    new = torch.nn.Linear(head.in_features, len(vocab), bias=head.bias is not None,
                          device=head.weight.device, dtype=head.weight.dtype)
    with torch.no_grad():
        torch.nn.init.normal_(new.weight, std=0.02)
        if new.bias is not None:
            new.bias.zero_()
        for i, r in enumerate(rows):
            if r is not None:
                new.weight[i] = head.weight[r]
                if new.bias is not None:
                    new.bias[i] = head.bias[r]
    setattr(parent, attr, new)
    model.config.vocab_size = len(vocab)
    model.config.blank_token_id = 0        # blank CTC = index 0 dans notre vocabulaire
    model.config.pad_token_id = 0
    model.config.bos_token_id = None
    model.config.eos_token_id = None
    return {"head": f"{type(parent).__name__}.{attr}", "copied": len(vocab) - len(missing), "random": missing}


def omni_vocab_from_tokenizer(tokenizer) -> dict[str, int]:
    return dict(tokenizer.get_vocab())


def encode(text: str, vocab: list[str]) -> list[int]:
    index = {t: i for i, t in enumerate(vocab)}
    return [index[c] for c in text.strip() if c in index]


def greedy_decode(ids, vocab: list[str]) -> str:
    """Décodage CTC glouton : fusion des répétitions puis suppression du blank (0)."""
    out, prev = [], -1
    for i in ids:
        i = int(i)
        if i != prev and i != 0:
            out.append(vocab[i])
        prev = i
    return " ".join("".join(out).split())
