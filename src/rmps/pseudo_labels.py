"""Reliability pseudo-labels from controlled degradation (p12).

The patent states the direction only: a higher prediction error (in a prediction-consistency measure) or a higher
cross-modal disagreement gives a lower reliability label. The measures and the mapping are ``choice`` fields:

    err   = |mu_deg - mu_clean|                         ('prediction_shift', mean over outputs), or
            relu(|mu_deg - y| - |mu_clean - y|)         ('target_error_increase', labelled outputs only)
    dd_m  = relu(d_m,deg - d_m,clean)
    r~_m  = clean_target * exp(-(a * err + b * dd_m))   for the degraded modality at the altered frames
    r~_m  = clean_target                                for other observed modalities (if label_undegraded)

The label is monotone non-increasing in err and in dd. A modality that is not observed in a frame gets no r label.
All labels are computed without gradient.
"""

from __future__ import annotations

import torch

from src.rmps.config import PseudoLabelConfig
from src.rmps.degradation import DegradationInfo


def label_from(err: torch.Tensor, dd: torch.Tensor, cfg: PseudoLabelConfig) -> torch.Tensor:
    if cfg.mapping != "exp":
        raise ValueError(cfg.mapping)
    return cfg.clean_target * torch.exp(-(cfg.error_scale * err + cfg.disagreement_scale * dd))


def reliability_pseudo_labels(clean: dict, deg: dict, info: DegradationInfo, y: torch.Tensor,
                              cfg: PseudoLabelConfig) -> dict:
    with torch.no_grad():
        m = deg["r"].shape[-1]
        dm = info.modality_mask(m)
        if cfg.error_measure == "prediction_shift":
            err = (deg["mu"] - clean["mu"]).abs().mean(-1)
            err_ok = torch.ones_like(err, dtype=torch.bool)
        elif cfg.error_measure == "target_error_increase":
            fin = torch.isfinite(y)
            yz = torch.nan_to_num(y)
            inc = torch.relu((deg["mu"] - yz).abs() - (clean["mu"] - yz).abs())
            n = fin.sum(-1)
            err = torch.where(fin, inc, torch.zeros_like(inc)).sum(-1) / n.clamp_min(1)
            err_ok = n > 0
        else:
            raise ValueError(cfg.error_measure)
        dd = torch.relu(deg["d"] - clean["d"])
        lab = label_from(err[..., None], dd, cfg)
        deg_labels = torch.where(dm, lab, torch.full_like(lab, cfg.clean_target))
        deg_mask = dm & deg["avail"] & err_ok[..., None]
        if cfg.label_undegraded:
            deg_mask = deg_mask | (~dm & deg["avail"])
            clean_mask = clean["avail"].clone()
        else:
            clean_mask = torch.zeros_like(clean["avail"])
        clean_labels = torch.full_like(clean["r"], cfg.clean_target)
    return {"deg_labels": deg_labels, "deg_mask": deg_mask, "clean_labels": clean_labels, "clean_mask": clean_mask,
            "err": err, "dd": dd, "degraded_modality_mask": dm}
