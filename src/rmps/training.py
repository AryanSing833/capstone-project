"""One loss computation for one batch: clean pass, controlled degradation, degraded pass, pseudo-labels, L.

This module builds no optimiser and runs no loop. Nothing in the RMPS package trains a model.
"""

from __future__ import annotations

import torch

from src.rmps.config import RMPSConfig
from src.rmps.degradation import degrade
from src.rmps.losses import (consistency_loss, intensity_loss, latent_loss, masked_mean, reliability_loss, ri_loss,
                             step_mask, uncertainty_loss, weighted_total)
from src.rmps.pseudo_labels import reliability_pseudo_labels


def _mean(vals):
    return torch.stack(vals).mean()


def compute_loss(model, batch: dict, cfg: RMPSConfig, generator: torch.Generator, force_op: str | None = None,
                 force_modality: int | None = None) -> dict:
    lc = cfg.loss
    clean = model(batch)
    deg_batch, info = degrade(batch, cfg.degradation, generator, force_op, force_modality)
    deg = model(deg_batch)
    y, ri = batch["y"], batch["ri"]
    sm = step_mask(y, lc.supervise_steps)
    passes = {"clean": clean, "degraded": deg}
    sup = [passes[p] for p in lc.supervised_passes]
    zero = clean["mu"].new_zeros(())

    terms = {"intensity": _mean([intensity_loss(p["mu"], y, sm, lc.intensity_kind) for p in sup]),
             "ri": _mean([ri_loss(p["ri_logit"], ri, sm) for p in sup])}
    if clean["z_hat"] is not None:
        mn = cfg.model.reconstruction_min_observed
        terms["latent"] = _mean([latent_loss(p["z_hat"], clean["z"], clean["avail"] & (p["n_obs"] >= mn),
                                             lc.latent_detach_target) for p in sup])
    else:
        terms["latent"] = zero
    dm = info.modality_mask(clean["r"].shape[-1])
    terms["consistency"] = consistency_loss(clean, deg, dm, lc)
    pl = reliability_pseudo_labels(clean, deg, info, y, cfg.pseudo_label)
    r_all = torch.cat([deg["r"], clean["r"]])
    lab_all = torch.cat([pl["deg_labels"], pl["clean_labels"]])
    mask_all = torch.cat([pl["deg_mask"], pl["clean_mask"]])
    terms["reliability"] = reliability_loss(r_all, lab_all, mask_all, lc.reliability_kind)
    if clean["logvar"] is not None:
        terms["uncertainty"] = _mean([uncertainty_loss(p["mu"], p["logvar"], y, sm, lc.logvar_clamp) for p in sup])
    else:
        terms["uncertainty"] = zero
    return {"loss": weighted_total(terms, lc), "terms": terms, "info": info, "pseudo_labels": pl,
            "clean": clean, "degraded": deg, "n_reliability_labels": int(mask_all.sum())}
