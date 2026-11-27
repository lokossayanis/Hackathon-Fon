"""Remplace les trois dépendances d'icefall qui ne s'installent pas avec torch 2.15 : k2, lhotse et icefall.utils.

k2 n'est utilisé que pour les activations SwooshL / SwooshR (noyaux CUDA fusionnés). On les recalcule ici en
PyTorch pur : mêmes formules, un peu plus de mémoire à l'entraînement, résultat identique.

    SwooshL(x) = log(1 + exp(x - 4)) - 0.08 x - 0.035
    SwooshR(x) = log(1 + exp(x - 1)) - 0.08 x - 0.313261687
"""
from __future__ import annotations

import contextlib
import random

import numpy as np
import torch
import torch.nn.functional as F

_L_SHIFT, _L_BIAS = 4.0, 0.035
_R_SHIFT, _R_BIAS = 1.0, 0.313261687


def _swoosh(x: torch.Tensor, shift: float, bias: float) -> torch.Tensor:
    xf = x.float()
    return (F.softplus(xf - shift) - 0.08 * xf - bias).to(x.dtype)


def _swoosh_and_deriv(x: torch.Tensor, shift: float, bias: float) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    y = F.softplus(xf - shift) - 0.08 * xf - bias
    return y.to(x.dtype), (torch.sigmoid(xf - shift) - 0.08).to(x.dtype)


class _SwooshFunction(torch.autograd.Function):
    """Comme le noyau de k2 : ne garde que l'entrée pour la rétropropagation et recalcule la dérivée.
    (L'autograd naïf garderait plusieurs intermédiaires fp32 par activation : +2 Go sur une 4050.)"""

    @staticmethod
    def forward(ctx, x, shift, bias):
        ctx.save_for_backward(x)
        ctx.shift = shift
        return _swoosh(x, shift, bias)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        deriv = torch.sigmoid(x.float() - ctx.shift) - 0.08
        return (grad.float() * deriv).to(x.dtype), None, None


# API de k2 utilisée par scaling.py
def swoosh_l(x):
    return _SwooshFunction.apply(x, _L_SHIFT, _L_BIAS)


def swoosh_r(x):
    return _SwooshFunction.apply(x, _R_SHIFT, _R_BIAS)


def swoosh_l_forward(x):
    with torch.no_grad():
        return _swoosh(x, _L_SHIFT, _L_BIAS)


def swoosh_r_forward(x):
    with torch.no_grad():
        return _swoosh(x, _R_SHIFT, _R_BIAS)


def swoosh_l_forward_and_deriv(x):
    with torch.no_grad():
        return _swoosh_and_deriv(x, _L_SHIFT, _L_BIAS)


def swoosh_r_forward_and_deriv(x):
    with torch.no_grad():
        return _swoosh_and_deriv(x, _R_SHIFT, _R_BIAS)


# icefall.utils.torch_autocast
@contextlib.contextmanager
def torch_autocast(device_type: str = "cuda", **kwargs):
    with torch.amp.autocast(device_type=device_type, **kwargs):
        yield


# lhotse.utils.fix_random_seed
def fix_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
