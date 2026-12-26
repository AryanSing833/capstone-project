"""The six loss terms of p12:

    L = l1 L_intensity + l2 L_RI + l3 L_latent + l4 L_consistency + l5 L_reliability + l6 L_uncertainty

The patent names the terms and says their "details ... will vary". Every form below is a ``choice`` recorded in
LossConfig, except L_latent = ||z_m - z^_m||^2, which follows p11.

Missing targets are NaN and are masked out, never filled. A term with no valid element is 0.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.rmps.config import LossConfig

TERMS = ("intensity", "ri", "latent", "consistency", "reliability", "uncertainty")


def masked_mean(v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    m = m.expand_as(v)
    return torch.where(m, v, torch.zeros_like(v)).sum() / m.sum().clamp_min(1).to(v.dtype)


def step_mask(y: torch.Tensor, mode: str) -> torch.Tensor:
    """(B, T) bool: timesteps at which intensity / RI / uncertainty are supervised."""
    b, t = y.shape[:2]
    m = torch.zeros(b, t, dtype=torch.bool, device=y.device)
    if mode == "all":
        m[:] = True
    elif mode == "last":
        m[:, -1] = True
    else:
        raise ValueError(mode)
    return m


def intensity_loss(mu, y, sm, kind: str):
    fin = torch.isfinite(y) & sm[..., None]
    e = mu - torch.nan_to_num(y)
    if kind == "l1":
        v = e.abs()
    elif kind == "mse":
        v = e ** 2
    else:
        raise ValueError(kind)
    return masked_mean(v, fin)


def ri_loss(logit, ri, sm):
    fin = torch.isfinite(ri) & sm
    v = F.binary_cross_entropy_with_logits(logit, torch.nan_to_num(ri), reduction="none")
    return masked_mean(v, fin)


def latent_loss(z_hat, z_target, mask, detach: bool):
    t = z_target.detach() if detach else z_target
    return masked_mean(((z_hat - t) ** 2).sum(-1), mask)


def consistency_loss(clean, deg, deg_modality_mask, cfg: LossConfig):
    """Clean pass: mean d_ij over observed pairs (agreement). Degraded pass: hinge relu(margin - d_ij) on the pairs
    that contain the degraded modality at the altered frames (disagreement is expected there)."""
    t1 = masked_mean(clean["d_pair"], clean["pair"])
    if deg is None:
        return t1
    dm = deg_modality_mask
    m2 = deg["pair"] & (dm[..., :, None] | dm[..., None, :])
    t2 = masked_mean(torch.relu(cfg.consistency_margin - deg["d_pair"]), m2)
    return t1 + cfg.consistency_degraded_weight * t2


def reliability_loss(r, labels, mask, kind: str):
    if kind == "bce":
        v = F.binary_cross_entropy(r.clamp(1e-6, 1 - 1e-6), labels.clamp(0, 1), reduction="none")
    elif kind == "mse":
        v = (r - labels) ** 2
    else:
        raise ValueError(kind)
    return masked_mean(v, mask)


def uncertainty_loss(mu, logvar, y, sm, clamp: float):
    fin = torch.isfinite(y) & sm[..., None]
    lv = logvar.clamp(-clamp, clamp)
    v = 0.5 * (lv + (mu - torch.nan_to_num(y)) ** 2 * torch.exp(-lv))
    return masked_mean(v, fin)


def weighted_total(terms: dict, cfg: LossConfig) -> torch.Tensor:
    missing = set(TERMS) - set(terms)
    if missing:
        raise ValueError(f"missing loss terms: {sorted(missing)}")
    return sum(getattr(cfg, f"lambda_{k}") * terms[k] for k in TERMS)
