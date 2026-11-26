"""Distillation de l'élève (#15) depuis les log-probs CTC du professeur Omnilingual (#12, #34).

Format attendu (celui des notebooks Kaggle `omni300m_logits` / `omni300m_aug`) : un ou plusieurs `.npz` avec une entrée
par id d'extrait, de forme (T_prof, V) en float16, colonnes dans l'ordre du `vocab.json` du professeur
(`["<blank>", " ", "a", ...]`), plus ce `vocab.json` (ou `fongbe_vocab.json`) dans le même dossier.

Cadence : le professeur sort ≈ 50 trames/s. Élève à 50 trames/s (`output_rate=50`, recommandé) : correspondance trame à
trame avec un décalage (`shift_frames`, le professeur émet ses lettres ≈ 6 trames plus tard). Élève à 25 trames/s :
regroupement (`pool_ctc_posteriors`), qui perd des lettres (voir `kd_loss`). Puis perte KL(professeur ‖ élève) par trame.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

TEACHER_WORD = " "


class TeacherLogprobs:
    """Accès paresseux aux log-probs du professeur par id, colonnes remises dans l'ordre des tokens de l'élève.

    Chaque processus (worker de DataLoader) rouvre ses propres fichiers : un descripteur partagé après fork
    donnerait des lectures croisées."""

    def __init__(self, directory: str | Path, student_symbols: list[str], student_word: str = "|"):
        directory = Path(directory)
        vocab_path = next((p for p in (directory / "vocab.json", directory / "fongbe_vocab.json") if p.exists()), None)
        if vocab_path is None:
            raise FileNotFoundError(f"vocab.json du professeur absent de {directory}")
        teacher = json.loads(vocab_path.read_text(encoding="utf-8"))
        teacher = [student_word if s == TEACHER_WORD else s for s in teacher]
        # le blank est en position 0 des deux côtés, sous des noms différents
        idx = {s: i for i, s in enumerate(teacher)}
        idx[student_symbols[0]] = 0
        missing = [s for s in student_symbols if s not in idx]
        if missing:
            raise ValueError(f"symboles de l'élève absents du vocabulaire du professeur : {missing}")
        extra = set(teacher) - set(student_symbols) - {teacher[0]}
        if extra:
            raise ValueError(f"symboles du professeur inconnus de l'élève : {sorted(extra)}")
        self.columns = np.array([idx[s] for s in student_symbols])
        self.paths = sorted(directory.glob("*.npz"))
        if not self.paths:
            raise FileNotFoundError(f"aucun .npz dans {directory}")
        self.where: dict[str, int] = {}
        for k, p in enumerate(self.paths):
            with np.load(p) as z:
                for name in z.files:
                    self.where.setdefault(name, k)
        self._files, self._pid = None, None

    def __contains__(self, utt_id: str) -> bool:
        return utt_id in self.where

    def __len__(self) -> int:
        return len(self.where)

    def get(self, utt_id: str) -> torch.Tensor | None:
        """(T_prof, V_élève) float16 ou None si l'extrait n'a pas de sortie du professeur."""
        k = self.where.get(utt_id)
        if k is None:
            return None
        if self._pid != os.getpid():
            self._files, self._pid = [np.load(p) for p in self.paths], os.getpid()
        return torch.from_numpy(np.ascontiguousarray(self._files[k][utt_id][:, self.columns]))

    def __getstate__(self):          # les fichiers ouverts ne passent pas aux workers
        d = dict(self.__dict__)
        d["_files"], d["_pid"] = None, None
        return d


def resample_frames(probs: torch.Tensor, src_lens: torch.Tensor, dst_lens: torch.Tensor, dst_max: int) -> torch.Tensor:
    """Moyenne d'aire : la trame j de sortie couvre [j·r, (j+1)·r) des trames source, r = src_len / dst_len.

    probs (N, T_src, V) → (N, dst_max, V). Pour r = 2 c'est la moyenne de 2 trames ; r < 1 répète les trames.
    Les trames au-delà de dst_lens valent 0."""
    n, t_src, v = probs.shape
    cs = torch.cat((probs.new_zeros(n, 1, v), probs.cumsum(dim=1)), dim=1)          # (N, T_src + 1, V)
    src = src_lens.to(probs.device).float().clamp(min=1)
    dst = dst_lens.to(probs.device).float().clamp(min=1)
    r = (src / dst)[:, None]                                                        # (N, 1)
    x = torch.arange(dst_max + 1, device=probs.device, dtype=torch.float32)[None] * r
    x = torch.minimum(x, src[:, None])                                              # (N, dst_max + 1)
    k = x.floor().long().clamp(max=t_src - 1)
    k = torch.minimum(k, (src_lens.to(probs.device) - 1).clamp(min=0)[:, None])
    frac = (x - k.float())[..., None]
    gather = lambda t, idx: t.gather(1, idx[..., None].expand(-1, -1, v))            # noqa: E731
    integral = gather(cs, k) + frac * gather(probs, k)                              # (N, dst_max + 1, V)
    out = (integral[:, 1:] - integral[:, :-1]) / r[..., None]
    valid = torch.arange(dst_max, device=probs.device)[None] < dst_lens.to(probs.device)[:, None]
    return out * valid[..., None]


def pool_ctc_posteriors(probs: torch.Tensor, src_lens: torch.Tensor, dst_lens: torch.Tensor, dst_max: int,
                        blank: int = 0) -> torch.Tensor:
    """Ramène des postérieures CTC à dst_lens trames en gardant les pics.

    Une moyenne simple couperait un pic du professeur (lettre sur 1 trame à 50 Hz, blanc autour) en ½ lettre + ½ blanc
    à 25 Hz : l'élève apprendrait à hésiter et le glouton perdrait des lettres. Ici la masse des lettres est **sommée**
    sur la fenêtre (r × moyenne, renormalisée si elle dépasse 1) et le blanc prend le reste. Pour r ≤ 1 (professeur
    plus lent), c'est la moyenne (répétition des trames)."""
    p = resample_frames(probs, src_lens, dst_lens, dst_max)
    r = (src_lens.to(p.device).float() / dst_lens.to(p.device).float().clamp(min=1)).clamp(min=1.0)[:, None, None]
    keep = torch.ones(p.size(-1), dtype=torch.bool, device=p.device)
    keep[blank] = False
    labels = p[..., keep] * r
    total = labels.sum(-1, keepdim=True)
    labels = labels / total.clamp(min=1.0)
    out = torch.empty_like(p)
    out[..., keep] = labels
    out[..., blank] = (1.0 - labels.sum(-1)).clamp(min=0.0)
    valid = torch.arange(dst_max, device=p.device)[None] < dst_lens.to(p.device)[:, None]
    return out * valid[..., None]


def shift_frames(probs: torch.Tensor, src_lens: torch.Tensor, dst_lens: torch.Tensor, dst_max: int,
                 offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Même cadence : la trame i de l'élève reçoit la trame i + offset du professeur, sans mélange de trames.

    Renvoie (N, dst_max, V) et le masque (N, dst_max) des trames qui ont une cible (i < dst_len, 0 ≤ i + offset < src_len)."""
    n, t_src, v = probs.shape
    i = torch.arange(dst_max, device=probs.device)[None] + offset                     # (1, dst_max)
    src = src_lens.to(probs.device)[:, None]
    valid = (i >= 0) & (i < src) & (torch.arange(dst_max, device=probs.device)[None] < dst_lens.to(probs.device)[:, None])
    idx = i.clamp(0, t_src - 1).expand(n, -1)
    out = probs.gather(1, idx[..., None].expand(-1, -1, v))
    return out * valid[..., None], valid


def kd_loss(student_lp: torch.Tensor, student_lens: torch.Tensor, teacher_lp: torch.Tensor,
            teacher_lens: torch.Tensor, blank: int = 0, offset: int = 0) -> tuple[torch.Tensor, int]:
    """Somme sur les trames de KL(p_prof ‖ p_élève), pour les extraits qui ont un professeur (teacher_lens > 0).

    student_lp (N, T, V) log-probs fp32 ; teacher_lp (N, T_prof, V) log-probs (fp16 accepté).
    Si les cadences sont égales (élève à 50 trames/s comme le professeur) : correspondance trame à trame décalée de
    `offset` (`shift_frames`). Sinon (élève à 25 trames/s) : regroupement `pool_ctc_posteriors` — à éviter : sur la
    validation, le professeur regroupé à 25 trames/s ne se décode plus qu'à 46,5 % de WER (15,1 % à 50 trames/s),
    tons collés à leur voyelle et lettres doublées perdus.
    Renvoie (somme, nombre de trames comptées)."""
    has = teacher_lens > 0
    if not bool(has.any()):
        return student_lp.new_zeros(()), 0
    s_lp, s_lens, t_lens = student_lp[has], student_lens[has], teacher_lens[has]
    ratio = float(t_lens.sum()) / max(float(s_lens.sum()), 1.0)
    p = teacher_lp[has].float().exp()
    if ratio < 1.5:
        p, mask = shift_frames(p, t_lens, s_lens, s_lp.size(1), offset)
    else:
        p = pool_ctc_posteriors(p, t_lens, s_lens, s_lp.size(1), blank)
        mask = torch.arange(s_lp.size(1), device=s_lp.device)[None] < s_lens.to(s_lp.device)[:, None]
    p = p / p.sum(-1, keepdim=True).clamp(min=1e-8)
    kl = (p * (p.clamp(min=1e-10).log() - s_lp)).sum(-1)                           # (N', T)
    return (kl * mask).sum(), int(mask.sum())
