"""The eight core stages of the patent (key-formula table, p15-16), one module each.

| # | Patent formula                                   | Module                   |
|---|--------------------------------------------------|--------------------------|
| 1 | z_m = E_m(x_m)                                   | ModalityEncoders         |
| 2 | q_m = Q_m(x_m, a_m)                              | ObservationQuality       |
| 3 | d_ij = 1 - c_ij, c_ij = C(z_i, z_j); d_i = sum   | CrossModalConsistency    |
| 4 | r_m = R(z_m, q_m, d_m, h_t)                      | ReliabilityEstimator     |
| 5 | w_m = F(z_m, r_m, d_m, h_t)                      | AdaptiveFusion (scores)  |
| 6 | w~_m = w_m / sum_j w_j ; z_F = sum_m w~_m z_m    | AdaptiveFusion (fuse)    |
| 7 | z^_m = G_m({z_j : j != m}, h_t, q)               | LatentReconstruction     |
| 8 | h_t = T(z_F,t, h_{t-1})                          | TemporalState            |

The network family inside each module is a configuration ``choice`` (see config.py). The formulas are not.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.rmps.layers import conv_stack, masked_input, mlp

N_STATUS = 4  # 0 ok, 1 partial, 2 unavailable, 3 constant (prepare_nio_tcir status codes)
EPS = 1e-12


# 1 ------------------------------------------------------------------------------------------------------------
class SmallCNNEncoder(nn.Module):
    def __init__(self, widths, out_dim: int):
        super().__init__()
        self.body, c = conv_stack(2, widths)
        self.proj = nn.Linear(c, out_dim)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return self.proj(self.body(masked_input(x, valid)).mean(dim=(2, 3)))


class ModalityEncoders(nn.Module):
    """Stage 1. One independent encoder per modality, applied in parallel (p15)."""

    def __init__(self, keys, widths, out_dim: int):
        super().__init__()
        self.keys = tuple(keys)
        self.enc = nn.ModuleDict({k: SmallCNNEncoder(widths, out_dim) for k in self.keys})

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:  # (N, M, H, W) -> (N, M, D)
        if x.shape[1] != len(self.keys):
            raise ValueError(f"expected {len(self.keys)} modalities, got {x.shape[1]}")
        return torch.stack([self.enc[k](x[:, i], valid[:, i]) for i, k in enumerate(self.keys)], 1)


# 2 ------------------------------------------------------------------------------------------------------------
class ObservationQuality(nn.Module):
    """Stage 2. q_m = Q_m(x_m, a_m).

    It uses:
    - quality features learned from the observation (p9);
    - coverage on the 128 grid and on the original 201 grid;
    - the masked mean and std;
    - acquisition status as a one-hot (ok / partial / unavailable / constant).
    The optional staleness term q_age,m = exp(-lambda_m a_m) (p9) is used only when ``use_age``. lambda_m >= 0 is
    learned through a softplus.
    """

    def __init__(self, n_mod: int, q_dim: int, conv_widths, hidden: int, use_age: bool):
        super().__init__()
        self.use_age = use_age
        self.conv = nn.ModuleList()
        self.head = nn.ModuleList()
        for _ in range(n_mod):
            body, c = conv_stack(2, conv_widths)
            self.conv.append(body)
            self.head.append(mlp(c + 4 + N_STATUS + int(use_age), hidden, q_dim))
        self.lambda_raw = nn.Parameter(torch.zeros(n_mod)) if use_age else None

    def age_quality(self, age: torch.Tensor) -> torch.Tensor:
        return torch.exp(-F.softplus(self.lambda_raw) * age)

    @staticmethod
    def stats(x, valid, status, cov201) -> torch.Tensor:
        v = valid.to(x.dtype)
        n = v.sum((-2, -1)).clamp_min(1.0)
        xz = torch.where(valid, x, torch.zeros_like(x))
        mean = xz.sum((-2, -1)) / n
        var = torch.where(valid, (x - mean[..., None, None]) ** 2, torch.zeros_like(x)).sum((-2, -1)) / n
        cov = v.mean((-2, -1))
        onehot = F.one_hot(status.long().clamp(0, N_STATUS - 1), N_STATUS).to(x.dtype)
        return torch.cat([cov[..., None], cov201[..., None].to(x.dtype), mean[..., None],
                          (var + 1e-6).sqrt()[..., None], onehot], -1)

    def forward(self, x, valid, status, cov201, age=None):
        if self.use_age and age is None:
            raise ValueError("use_age=True but no observation age a_m was supplied")
        if not self.use_age and age is not None:
            raise ValueError("an observation age was supplied but use_age=False")
        s = self.stats(x, valid, status, cov201)
        q_age = self.age_quality(age) if self.use_age else None
        out = []
        for i in range(x.shape[1]):
            f = self.conv[i](masked_input(x[:, i], valid[:, i])).mean(dim=(2, 3))
            parts = [f, s[:, i]] + ([q_age[:, i:i + 1]] if self.use_age else [])
            out.append(self.head[i](torch.cat(parts, -1)))
        return torch.stack(out, 1), q_age


# 3 ------------------------------------------------------------------------------------------------------------
class CrossModalConsistency(nn.Module):
    """Stage 3. c_ij = C(z_i, z_j), d_ij = 1 - c_ij, d_i = sum_{j != i} alpha_ij d_ij.

    Only pairs in which both modalities are observed count ("in the context of the other observations
    remaining", p9). alpha_ij is normalised over the available partners j.
    """

    def __init__(self, n_mod: int, latent_dim: int, proj_dim: int, kind: str):
        super().__init__()
        if kind not in ("cosine", "euclidean"):
            raise ValueError(kind)
        self.kind = kind
        self.proj = nn.ModuleList([nn.Linear(latent_dim, proj_dim) for _ in range(n_mod)])
        self.alpha_logits = nn.Parameter(torch.zeros(n_mod, n_mod))

    def project(self, z):
        return torch.stack([self.proj[i](z[:, i]) for i in range(z.shape[1])], 1)

    def similarity(self, pa, pb):  # (N, M, P) x (N, M, P) -> (N, M, M); entry [i, j] = C(a_i, b_j)
        if self.kind == "cosine":
            return F.normalize(pa, dim=-1) @ F.normalize(pb, dim=-1).transpose(-1, -2)
        return torch.exp(-((pa[:, :, None] - pb[:, None]) ** 2).sum(-1))

    def aggregate(self, d, pair):
        e = torch.exp(self.alpha_logits - self.alpha_logits.max())[None] * pair.to(d.dtype)
        alpha = e / e.sum(-1, keepdim=True).clamp_min(EPS)
        return alpha, (alpha * d).sum(-1)

    @staticmethod
    def _not_eye(m, device):
        indices = torch.arange(m, device=device)
        return (indices[:, None] != indices[None, :])[None]

    def forward(self, z, avail):  # z (N, M, D), avail (N, M)
        p = self.project(z)
        c = self.similarity(p, p)
        d = 1.0 - c
        pair = avail[:, :, None] & avail[:, None, :] & self._not_eye(z.shape[1], z.device)
        alpha, d_i = self.aggregate(d, pair)
        return {"c": c, "d_pair": d, "pair": pair, "alpha": alpha, "d": d_i, "has_partner": pair.any(-1)}

    def disagreement(self, z_query, z_ref, ref_avail):
        """d_m of a query latent (a reconstructed z^_m) against the observed latents z_j, j != m."""
        d = 1.0 - self.similarity(self.project(z_query), self.project(z_ref))
        pair = ref_avail[:, None, :] & self._not_eye(z_ref.shape[1], z_ref.device)
        _, d_i = self.aggregate(d, pair)
        return d_i, pair.any(-1)


# 4 ------------------------------------------------------------------------------------------------------------
class ReliabilityEstimator(nn.Module):
    """Stage 4. r_m = R(z_m, q_m, d_m, h). This is a scalar in [0, 1] (the reliability form is a choice).

    ``reconstructed`` gives r*_m, the reliability of a reconstructed latent, which p11 distinguishes from that of
    an observed modality. It has the same inputs as R and a separate head.
    """

    def __init__(self, n_mod: int, latent: int, q_dim: int, h_dim: int, hidden: int):
        super().__init__()
        n_in = latent + q_dim + 2 + h_dim  # z_m, q_m, d_m, has_partner, h
        self.obs = nn.ModuleList([mlp(n_in, hidden, 1) for _ in range(n_mod)])
        self.rec = nn.ModuleList([mlp(n_in, hidden, 1) for _ in range(n_mod)])

    @staticmethod
    def _run(heads, z, q, d, has_partner, h):
        return torch.stack([torch.sigmoid(heads[i](torch.cat(
            [z[:, i], q[:, i], d[:, i, None], has_partner[:, i, None].to(z.dtype), h], -1)))[:, 0]
            for i in range(z.shape[1])], 1)

    def forward(self, z, q, d, has_partner, h):
        return self._run(self.obs, z, q, d, has_partner, h)

    def reconstructed(self, z_hat, q, d, has_partner, h):
        return self._run(self.rec, z_hat, q, d, has_partner, h)


# 5 + 6 --------------------------------------------------------------------------------------------------------
class AdaptiveFusion(nn.Module):
    """Stage 5: w_m = F(z_m, r_m, d_m, h). Stage 6: w~_m = w_m / sum_j w_j, z_F = sum_m w~_m z_m.

    Modes:
    - 'normalized' is formula 6 (default).
    - 'multiplicative' is z_F = sum_m r_m w_m z_m (p11, as written, with the raw w_m).
    - 'softmax' is w_m = softmax(f(z_m, r_m, c_m, h)) (p11), with c_m = 1 - d_m.
    Modalities that are not usable (missing and not reconstructed) get weight 0.
    """

    def __init__(self, n_mod: int, latent: int, h_dim: int, hidden: int, mode: str):
        super().__init__()
        if mode not in ("normalized", "multiplicative", "softmax"):
            raise ValueError(mode)
        self.mode = mode
        self.f = nn.ModuleList([mlp(latent + 2 + h_dim, hidden, 1) for _ in range(n_mod)])

    def scores(self, z, r, d, h):
        third = 1.0 - d if self.mode == "softmax" else d
        return torch.stack([self.f[i](torch.cat([z[:, i], r[:, i, None], third[:, i, None], h], -1))[:, 0]
                            for i in range(z.shape[1])], 1)

    def forward(self, z, r, d, h, usable):
        s = self.scores(z, r, d, h)
        u = usable.to(z.dtype)
        if self.mode == "softmax":
            s = s.masked_fill(~usable, -1e9)
            e = torch.exp(s - s.max(-1, keepdim=True).values) * u
            w = e / e.sum(-1, keepdim=True).clamp_min(EPS)
            w_hat = w
            coef = w
        else:
            w = F.softplus(s) * u
            w_hat = w / w.sum(-1, keepdim=True).clamp_min(EPS)
            coef = w_hat if self.mode == "normalized" else r * w
        z_f = (coef[..., None] * z).sum(1)
        return w, w_hat, z_f


# 7 ------------------------------------------------------------------------------------------------------------
class LatentReconstruction(nn.Module):
    """Stage 7. z^_m = G_m({z_j : j != m}, h, q).

    The input is the other latents, gated by explicit availability flags, plus all q_j and h. Modality m's own
    observation is never an input. It never reconstructs a raw image (p4, p11, p14).
    """

    def __init__(self, n_mod: int, latent: int, q_dim: int, h_dim: int, hidden: int):
        super().__init__()
        n_in = (n_mod - 1) * (latent + 1) + n_mod * q_dim + h_dim
        self.g = nn.ModuleList([mlp(n_in, hidden, latent) for _ in range(n_mod)])

    def forward(self, z, avail, q, h):
        b, m, _ = z.shape
        a = avail.to(z.dtype)
        zm = z * a[..., None]
        outs, n_obs = [], []
        for i in range(m):
            o = [j for j in range(m) if j != i]
            inp = torch.cat([zm[:, o].reshape(b, -1), a[:, o], q.reshape(b, -1), h], -1)
            outs.append(self.g[i](inp))
            n_obs.append(avail[:, o].sum(-1))
        return torch.stack(outs, 1), torch.stack(n_obs, 1)


# 8 ------------------------------------------------------------------------------------------------------------
class TemporalState(nn.Module):
    """Stage 8. h_t = T(z_F,t, h_{t-1}), as a recurrent cell. The initial state is zero."""

    def __init__(self, latent: int, h_dim: int, kind: str, dt_input: bool):
        super().__init__()
        self.kind, self.dt_input, self.h_dim = kind, dt_input, h_dim
        n_in = latent + int(dt_input)
        if kind == "gru":
            self.cell = nn.GRUCell(n_in, h_dim)
        elif kind == "lstm":
            self.cell = nn.LSTMCell(n_in, h_dim)
        else:
            raise NotImplementedError(f"temporal model {kind!r}: only 'gru' and 'lstm' are implemented. The "
                                      "patent also lists Transformer, ConvLSTM, TCN and state-space models")

    def init_state(self, b: int, device, dtype):
        h = torch.zeros(b, self.h_dim, device=device, dtype=dtype)
        return (h,) if self.kind == "gru" else (h, torch.zeros_like(h))

    def forward(self, z_f, state, dt=None):
        inp = torch.cat([z_f, dt[:, None].to(z_f.dtype)], -1) if self.dt_input else z_f
        if self.kind == "gru":
            return (self.cell(inp, state[0]),)
        return tuple(self.cell(inp, state))
