"""The RMPS model: the eight stages wired frame by frame, then the prediction heads (p4, p8).

Per frame t, with h_prev = h_{t-1} (zero at t = 0; ``context_for_R_F_G = "h_prev"`` interpretation):

    z_m        = E_m(x_m)                                   stage 1
    q_m        = Q_m(x_m, a_m)                              stage 2
    d_m        = sum_j alpha_mj (1 - C(z_m, z_j))           stage 3   (observed partners only)
    r_m        = R(z_m, q_m, d_m, h_prev)                   stage 4   (observed modalities)
    z^_m, r*_m = G_m({z_j}_{j != m}, h_prev, q), R*(...)    stage 7   (missing modalities, if enabled)
    w_m        = F(z_m, r_m, d_m, h_prev)                   stage 5   (observed z_m, or z^_m with r*_m)
    z_F        = sum_m w~_m z_m,  w~ = w / sum w            stage 6
    h_t        = T(z_F, h_prev)                             stage 8
    heads(h_t) -> standardised intensity now + horizons, log-variance, RI logit

A modality that is neither observed nor reconstructed gets fusion weight 0. If no modality is usable in a frame,
h_t = h_{t-1} (the frame carries no observation), and ``fused_ok`` is False for that frame. This handling is a
choice; the patent does not address a frame with no usable modality.

Batch tensors (B batch, T time, M = 4 modalities, H x W image):
    x (B,T,M,H,W) float, standardised, invalid pixels arbitrary (they are masked)
    valid (B,T,M,H,W) bool   per-pixel validity
    status (B,T,M) long      0 ok / 1 partial / 2 unavailable / 3 constant
    cov201 (B,T,M) float     valid fraction on the original 201 x 201 grid
    avail (B,T,M) bool       modality observed in this frame
    dt (B,T) float           optional, hours since the previous frame
    age (B,T,M) float        optional, observation age a_m. Not available in the NIO data.
"""

from __future__ import annotations

import torch
from torch import nn

from src.rmps.config import ModelConfig
from src.rmps.layers import mlp
from src.rmps.modalities import N_MODALITIES, PRESENT_KEYS, check_modality_axis
from src.rmps.stages import (AdaptiveFusion, CrossModalConsistency, LatentReconstruction, ModalityEncoders,
                             ObservationQuality, ReliabilityEstimator, TemporalState)


def _build_encoders(cfg: ModelConfig, out_dim: int):
    """cfg.model.encoder selects the stage-1 encoder family (z_m = E_m(x_m), p15-16). 'small_cnn' is the
    original, trained-from-scratch encoder (stages.ModalityEncoders). 'densenet121' is the Experiment 4
    pretrained-DenseNet alternative (encoders_densenet.py); importing it only when selected keeps
    torchvision an optional dependency for every other config."""
    if cfg.encoder == "small_cnn":
        return ModalityEncoders(PRESENT_KEYS, cfg.encoder_widths, out_dim)
    if cfg.encoder == "densenet121":
        from src.rmps.encoders_densenet import DenseNet121ModalityEncoders
        enc = DenseNet121ModalityEncoders(PRESENT_KEYS, out_dim, pretrained=cfg.densenet_pretrained,
                                          memory_efficient=cfg.densenet_memory_efficient)
        enc.set_stage(cfg.densenet_stage)
        return enc
    raise ValueError(f"unknown model.encoder {cfg.encoder!r}")


def _stack(steps, key):
    vals = [s[key] for s in steps]
    return None if vals[0] is None else torch.stack(vals, 1)


class RMPSModel(nn.Module):
    def __init__(self, cfg: ModelConfig, n_horizons: int):
        super().__init__()
        check_modality_axis(len(PRESENT_KEYS))
        if cfg.track_head:
            raise NotImplementedError("track head: project-owner decision pending. The patent lists track as an "
                                      "output (p4), but its loss L (p12) has no track term")
        if cfg.context_for_R_F_G != "h_prev":
            raise ValueError(cfg.context_for_R_F_G)
        self.cfg = cfg
        m, d, hd, mh, qd = N_MODALITIES, cfg.latent_dim, cfg.hidden_dim, cfg.mlp_hidden, cfg.quality_dim
        self.n_out = 1 + n_horizons
        self.encoders = _build_encoders(cfg, d)
        self.quality = ObservationQuality(m, qd, cfg.quality_conv_widths, mh, cfg.use_age)
        self.consistency = CrossModalConsistency(m, d, cfg.consistency_proj_dim, cfg.consistency)
        self.reliability = ReliabilityEstimator(m, d, qd, hd, mh)
        self.fusion = AdaptiveFusion(m, d, hd, mh, cfg.fusion)
        self.reconstruction = LatentReconstruction(m, d, qd, hd, mh) if cfg.reconstruction else None
        self.temporal = TemporalState(d, hd, cfg.temporal, cfg.temporal_dt_input)
        self.head_mu = mlp(hd, mh, self.n_out)
        self.head_logvar = mlp(hd, mh, self.n_out) if cfg.uncertainty else None
        self.head_ri = mlp(hd, mh, 1)

    def check_batch(self, batch: dict) -> None:
        x = batch["x"]
        if x.dim() != 5:
            raise ValueError("x must be (B, T, M, H, W)")
        check_modality_axis(x.shape[2])
        b, t, m = x.shape[:3]
        for k, shape in (("valid", tuple(x.shape)), ("status", (b, t, m)), ("cov201", (b, t, m)),
                         ("avail", (b, t, m))):
            if tuple(batch[k].shape) != shape:
                raise ValueError(f"{k} has shape {tuple(batch[k].shape)}, expected {shape}")
        if batch["valid"].dtype != torch.bool or batch["avail"].dtype != torch.bool:
            raise TypeError("valid and avail must be bool")
        if self.cfg.temporal_dt_input and batch.get("dt") is None:
            raise ValueError("temporal_dt_input=True but no dt supplied")
        if self.cfg.use_age and batch.get("age") is None:
            raise ValueError("use_age=True but no observation age supplied")

    def step(self, x, valid, status, cov201, avail, state, dt=None, age=None):
        h_prev = state[0]
        z = self.encoders(x, valid)
        q, q_age = self.quality(x, valid, status, cov201, age)
        cons = self.consistency(z, avail)
        r = self.reliability(z, q, cons["d"], cons["has_partner"], h_prev)
        zero_m = torch.zeros_like(r)
        if self.reconstruction is not None:
            z_hat, n_obs = self.reconstruction(z, avail, q, h_prev)
            recon = ~avail & (n_obs >= self.cfg.reconstruction_min_observed)
            d_hat, hp_hat = self.consistency.disagreement(z_hat, z, avail)
            r_star = self.reliability.reconstructed(z_hat, q, d_hat, hp_hat, h_prev)
            z_alt, r_alt, d_alt = z_hat, r_star, d_hat
        else:
            z_hat = r_star = None
            n_obs = torch.zeros_like(avail, dtype=torch.long)
            recon = torch.zeros_like(avail)
            z_alt, r_alt, d_alt = torch.zeros_like(z), zero_m, zero_m
        usable = avail | recon
        z_use = torch.where(avail[..., None], z, torch.where(recon[..., None], z_alt, torch.zeros_like(z)))
        r_use = torch.where(avail, r, torch.where(recon, r_alt, zero_m))
        d_use = torch.where(avail, cons["d"], torch.where(recon, d_alt, zero_m))
        w, w_hat, z_f = self.fusion(z_use, r_use, d_use, h_prev, usable)
        fused_ok = usable.any(-1)
        new = self.temporal(z_f, state, dt)
        new = tuple(torch.where(fused_ok[:, None], n, s) for n, s in zip(new, state))
        h = new[0]
        out = {"z": z, "q": q, "q_age": q_age, "c": cons["c"], "d_pair": cons["d_pair"], "pair": cons["pair"],
               "alpha": cons["alpha"], "d": cons["d"], "has_partner": cons["has_partner"], "r": r,
               "z_hat": z_hat, "n_obs": n_obs, "recon": recon, "r_star": r_star, "usable": usable,
               "w": w, "w_hat": w_hat, "z_f": z_f, "fused_ok": fused_ok, "h": h, "avail": avail,
               "mu": self.head_mu(h), "ri_logit": self.head_ri(h)[:, 0],
               "logvar": self.head_logvar(h) if self.head_logvar is not None else None}
        return out, new

    def forward(self, batch: dict) -> dict:
        self.check_batch(batch)
        x, valid = batch["x"], batch["valid"]
        avail = batch["avail"] & valid.any((-2, -1))
        b, t = x.shape[:2]
        state = self.temporal.init_state(b, x.device, x.dtype)
        dt, age = batch.get("dt"), batch.get("age")
        steps = []
        for i in range(t):
            out, state = self.step(x[:, i], valid[:, i], batch["status"][:, i].long(), batch["cov201"][:, i],
                                   avail[:, i], state, None if dt is None else dt[:, i],
                                   None if age is None else age[:, i])
            steps.append(out)
        return {k: _stack(steps, k) for k in steps[0]}
