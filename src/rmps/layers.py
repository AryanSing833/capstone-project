"""Small building blocks shared by the stages. Their internals are part of the ``choice`` fields in config.py."""

from __future__ import annotations

import torch
from torch import nn


def mlp(n_in: int, hidden: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, n_out))


def _groups(w: int) -> int:
    for g in (8, 4, 2, 1):
        if w % g == 0:
            return g
    return 1


def conv_stack(in_ch: int, widths) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    c = in_ch
    for w in widths:
        layers += [nn.Conv2d(c, w, 3, stride=2, padding=1), nn.GroupNorm(_groups(w), w), nn.GELU()]
        c = w
    return nn.Sequential(*layers), c


def masked_input(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """[observation with invalid pixels set to 0, validity mask] -> (N, 2, H, W).

    The mask is an explicit input, so a zeroed pixel is never indistinguishable from an observed zero.
    """
    return torch.stack([torch.where(valid, x, torch.zeros_like(x)), valid.to(x.dtype)], 1)
