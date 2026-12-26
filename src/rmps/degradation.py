"""Controlled degradation (p12, p15). In a degraded sample exactly one modality is degraded.

The operations are those the patent lists. The parameterisation of each is a ``choice`` (DegradationConfig):

| op            | patent wording (p12 / p15)                      | implementation                                   |
|---------------|-------------------------------------------------|--------------------------------------------------|
| remove        | removing a modality                             | modality unavailable in every frame              |
| mask_region   | masking regions                                 | square region set invalid (pixels missing)       |
| noise         | adding noise                                    | additive Gaussian noise on valid pixels          |
| contamination | contamination / artefacts                       | additive Gaussian blob on valid pixels           |
| blur          | reducing spatial resolution                     | validity-aware block average, nearest upsample   |
| time_shift    | stale / delayed observations                    | frame t replaced by frame t - k of the modality  |
| drop_frames   | dropping frames                                 | the modality is unavailable in some frames       |
| invert        | adding the exact opposites of observations      | sign flip of the standardised field (reading)    |

Operations act on standardised values. A removed or dropped observation is marked unavailable (status 2, validity
False, coverage 0); it is never replaced by zeros that look observed. The originals are never modified: the
batch is cloned. Sampling uses an explicit ``torch.Generator`` so it is reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.rmps.config import DEGRADATION_OPS, DegradationConfig

UNAVAILABLE = 2
TEMPORAL_OPS = ("time_shift", "drop_frames")


@dataclass
class DegradationInfo:
    degraded: torch.Tensor  # (B,) bool
    modality: torch.Tensor  # (B,) long, -1 when the sample is not degraded
    severity: torch.Tensor  # (B,) float, 0 when not degraded
    steps: torch.Tensor     # (B, T) bool, frames in which the degraded modality was altered
    ops: list               # op name or None, per sample

    def modality_mask(self, n_mod: int) -> torch.Tensor:
        """(B, T, M) bool: the degraded modality at the altered frames."""
        oh = torch.zeros(self.steps.shape + (n_mod,), dtype=torch.bool, device=self.steps.device)
        for b in range(len(self.ops)):
            if bool(self.degraded[b]):
                oh[b, :, int(self.modality[b])] = self.steps[b]
        return oh


def _u(g) -> float:
    return float(torch.rand((), generator=g))


def _randint(g, lo: int, hi: int) -> int:
    return int(torch.randint(lo, hi, (), generator=g))


def _make_unavailable(s, frames):
    s["valid"][frames] = False
    s["x"][frames] = 0.0
    s["status"][frames] = UNAVAILABLE
    s["cov"][frames] = 0.0
    s["avail"][frames] = False


def _remove(s, sev, cfg, g):
    t = s["x"].shape[0]
    frames = torch.ones(t, dtype=torch.bool)
    _make_unavailable(s, frames)
    return frames


def _mask_region(s, sev, cfg, g):
    t, h, w = s["x"].shape
    side = max(1, round(sev * cfg.mask_max_frac * min(h, w)))
    y0, x0 = _randint(g, 0, h - side + 1), _randint(g, 0, w - side + 1)
    s["valid"][:, y0:y0 + side, x0:x0 + side] = False
    s["x"][:, y0:y0 + side, x0:x0 + side] = 0.0
    return torch.ones(t, dtype=torch.bool)


def _noise(s, sev, cfg, g):
    n = torch.randn(s["x"].shape, generator=g).to(s["x"]) * (sev * cfg.noise_sigma)
    s["x"].add_(torch.where(s["valid"], n, torch.zeros_like(n)))
    return torch.ones(s["x"].shape[0], dtype=torch.bool)


def _contamination(s, sev, cfg, g):
    t, h, w = s["x"].shape
    cy, cx = _u(g) * h, _u(g) * w
    rad = max(cfg.contamination_radius_frac * min(h, w), 1e-6)
    yy = torch.arange(h, dtype=s["x"].dtype)[:, None]
    xx = torch.arange(w, dtype=s["x"].dtype)[None, :]
    blob = sev * cfg.contamination_amplitude * torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * rad ** 2))
    blob = blob.to(s["x"]).expand(t, h, w)
    s["x"].add_(torch.where(s["valid"], blob, torch.zeros_like(blob)))
    return torch.ones(t, dtype=torch.bool)


def _blur(s, sev, cfg, g):
    t, h, w = s["x"].shape
    k = max(2, round(sev * cfg.blur_max_factor))
    v = s["valid"].to(s["x"].dtype)[:, None]
    num = F.avg_pool2d(s["x"][:, None] * v, k, k, ceil_mode=True)
    den = F.avg_pool2d(v, k, k, ceil_mode=True)
    val = (num / den.clamp_min(1e-12)).repeat_interleave(k, -2).repeat_interleave(k, -1)[:, 0, :h, :w]
    s["x"].copy_(torch.where(s["valid"], val, s["x"]))
    return torch.ones(t, dtype=torch.bool)


def _time_shift(s, sev, cfg, g):
    t = s["x"].shape[0]
    k = min(max(1, round(sev * cfg.time_shift_max_steps)), t - 1)
    idx = torch.arange(t)
    idx[k:] = torch.arange(t - k)
    for key in s:
        s[key].copy_(s[key][idx].clone())
    return torch.arange(t) >= k


def _drop_frames(s, sev, cfg, g):
    t = s["x"].shape[0]
    cand = torch.nonzero(s["avail"].cpu()).flatten()
    if len(cand) == 0:
        cand = torch.arange(t)
    n = min(len(cand), max(1, round(sev * cfg.drop_frames_max_frac * t)))
    frames = torch.zeros(t, dtype=torch.bool)
    frames[cand[torch.randperm(len(cand), generator=g)[:n]]] = True
    _make_unavailable(s, frames)
    return frames


def _invert(s, sev, cfg, g):
    s["x"].copy_(torch.where(s["valid"], -s["x"], s["x"]))
    return torch.ones(s["x"].shape[0], dtype=torch.bool)


OPS = {"remove": _remove, "mask_region": _mask_region, "noise": _noise, "contamination": _contamination,
       "blur": _blur, "time_shift": _time_shift, "drop_frames": _drop_frames, "invert": _invert}
assert tuple(OPS) == DEGRADATION_OPS


def degrade(batch: dict, cfg: DegradationConfig, generator: torch.Generator, force_op: str | None = None,
            force_modality: int | None = None) -> tuple[dict, DegradationInfo]:
    """Return a degraded copy of ``batch`` and what was done.

    ``force_op`` / ``force_modality`` (tests and diagnostics) degrade every sample with that op / modality.
    """
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    x = out["x"]
    b_, t_, m_ = x.shape[:3]
    base = torch.tensor([float(cfg.op_weights.get(o, 0.0)) for o in DEGRADATION_OPS])
    if t_ < 2:
        for o in TEMPORAL_OPS:
            base[DEGRADATION_OPS.index(o)] = 0.0
    degraded = torch.zeros(b_, dtype=torch.bool)
    modality = torch.full((b_,), -1, dtype=torch.long)
    severity = torch.zeros(b_)
    steps = torch.zeros(b_, t_, dtype=torch.bool)
    ops: list = [None] * b_
    observed = (batch["avail"] & batch["valid"].any((-2, -1))).any(1).cpu()  # (B, M): observed in some frame
    for b in range(b_):
        if force_op is None and _u(generator) >= cfg.p_degrade:
            continue
        cand = torch.nonzero(observed[b]).flatten()
        if force_modality is not None:
            cand = cand[cand == force_modality]
        if len(cand) == 0:
            continue
        if force_op is not None:
            if force_op not in OPS:
                raise ValueError(force_op)
            if t_ < 2 and force_op in TEMPORAL_OPS:
                continue
            op = force_op
        else:
            if base.sum() <= 0:
                continue
            op = DEGRADATION_OPS[int(torch.multinomial(base, 1, generator=generator))]
        m = int(cand[_randint(generator, 0, len(cand))])
        sev = cfg.severity_min + (cfg.severity_max - cfg.severity_min) * _u(generator)
        s = {"x": x[b, :, m], "valid": out["valid"][b, :, m], "status": out["status"][b, :, m],
             "cov": out["cov201"][b, :, m], "avail": out["avail"][b, :, m]}
        st = OPS[op](s, sev, cfg, generator)
        degraded[b], modality[b], severity[b], steps[b], ops[b] = True, m, sev, st, op
    out["avail"] = out["avail"] & out["valid"].any((-2, -1))
    dev = x.device
    return out, DegradationInfo(degraded.to(dev), modality.to(dev), severity.to(dev), steps.to(dev), ops)
