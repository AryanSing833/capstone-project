"""Unit tests for the RMPS implementation (src/rmps). Synthetic tensors only; nothing is trained."""

try:  # on this machine TensorFlow must be imported before torch (DLL conflict)
    import tensorflow  # noqa: F401
except Exception:  # pragma: no cover
    pass

import dataclasses

import pytest
import torch

from src.rmps import config as C
from src.rmps.degradation import DEGRADATION_OPS, degrade
from src.rmps.losses import TERMS, intensity_loss, masked_mean, reliability_loss, step_mask, weighted_total
from src.rmps.modalities import ABSENT_KEYS, N_MODALITIES, PRESENT_KEYS, check_modality_axis
from src.rmps.model import RMPSModel
from src.rmps.pseudo_labels import label_from, reliability_pseudo_labels
from src.rmps.stages import AdaptiveFusion, CrossModalConsistency, LatentReconstruction, ModalityEncoders, \
    ObservationQuality
from src.rmps.training import compute_loss

B, T, M, H = 2, 4, 4, 32


def small_cfg(**model_kw):
    cfg = C.RMPSConfig()
    cfg.data.seq_len = T
    cfg.model = dataclasses.replace(cfg.model, encoder_widths=[8, 8], latent_dim=16, quality_dim=4,
                                    quality_conv_widths=[4], hidden_dim=16, mlp_hidden=16,
                                    consistency_proj_dim=8, **model_kw)
    return cfg


def make_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, M, H, H, generator=g)
    valid = torch.ones(B, T, M, H, H, dtype=torch.bool)
    valid[0, :, 2] = False                      # VIS unavailable in sample 0
    status = torch.zeros(B, T, M, dtype=torch.long)
    status[0, :, 2] = 2
    y = torch.randn(B, T, 2, generator=g)
    y[1, -1, 1] = float("nan")                  # a missing horizon label
    ri = torch.tensor([[0.0, 1.0, float("nan"), 0.0]] * B)
    return {"x": x, "valid": valid, "status": status, "cov201": valid.float().mean((-2, -1)),
            "avail": valid.any((-2, -1)), "y": y, "ri": ri}


# config ---------------------------------------------------------------------------------------------------------
def test_default_config_valid_and_yaml_matches():
    assert C.load_config() == C.RMPSConfig()


def test_every_field_tagged():
    for r in C.registry():
        assert r["kind"] in C.KINDS and "ref" in r and "note" in r


@pytest.mark.parametrize("bad", [{"model": {"nope": 1}}, {"bogus": {}}, {"degradation": {"max_modalities_per_sample": 2}},
                                 {"model": {"fusion": "attention"}}, {"degradation": {"op_weights": {"warp": 1.0}}},
                                 {"loss": {"supervised_passes": []}}])
def test_config_rejects(bad):
    with pytest.raises(ValueError):
        C.from_dict(bad)


def test_patent_fields_are_patent():
    reg = {r["path"]: r["kind"] for r in C.registry()}
    assert reg["degradation.max_modalities_per_sample"] == "patent"
    assert reg["model.fusion"] == "patent"
    assert reg["model.use_age"] == "data_limitation"
    assert reg["model.context_for_R_F_G"] == "interpretation"
    for k in ("lambda_intensity", "lambda_ri", "lambda_latent", "lambda_consistency", "lambda_reliability",
              "lambda_uncertainty"):
        assert reg[f"loss.{k}"] == "choice"


# modalities -----------------------------------------------------------------------------------------------------
def test_modality_axis_is_explicit():
    assert PRESENT_KEYS == ("ir", "wv", "vis", "pmw") and N_MODALITIES == 4
    assert set(ABSENT_KEYS) == {"sst", "env"} and not set(ABSENT_KEYS) & set(PRESENT_KEYS)
    check_modality_axis(4)
    for n in (3, 5, 6):
        with pytest.raises(ValueError):
            check_modality_axis(n)


def test_model_rejects_padded_modalities():
    cfg = small_cfg()
    m = RMPSModel(cfg.model, 1)
    b = make_batch()
    for k in ("x", "valid"):
        b[k] = torch.cat([b[k], b[k][:, :, :2]], 2)       # 6 "modalities", e.g. zero-padded SST/env
    for k in ("status", "cov201", "avail"):
        b[k] = torch.cat([b[k], b[k][:, :, :2]], 2)
    with pytest.raises(ValueError):
        m(b)


# stages ---------------------------------------------------------------------------------------------------------
def test_encoder_ignores_invalid_pixel_values():
    enc = ModalityEncoders(PRESENT_KEYS, [8], 16)
    x = torch.randn(2, M, H, H)
    valid = torch.rand(2, M, H, H) > 0.3
    x2 = torch.where(valid, x, torch.randn_like(x) * 100)
    assert torch.allclose(enc(x, valid), enc(x2, valid))


def test_encoder_distinguishes_masked_from_observed_zero():
    enc = ModalityEncoders(PRESENT_KEYS, [8], 16)
    x = torch.zeros(1, M, H, H)
    assert not torch.allclose(enc(x, torch.ones_like(x, dtype=torch.bool)), enc(x, torch.zeros_like(x, dtype=torch.bool)))


def test_quality_age_term():
    q = ObservationQuality(M, 4, [4], 8, use_age=True)
    x, v = torch.randn(2, M, H, H), torch.ones(2, M, H, H, dtype=torch.bool)
    s, c = torch.zeros(2, M, dtype=torch.long), torch.ones(2, M)
    _, qa = q(x, v, s, c, age=torch.zeros(2, M))
    assert torch.allclose(qa, torch.ones_like(qa))                 # exp(-lambda * 0) = 1
    _, qa2 = q(x, v, s, c, age=torch.full((2, M), 5.0))
    assert (qa2 < 1).all() and (qa2 > 0).all()
    with pytest.raises(ValueError):
        q(x, v, s, c)
    with pytest.raises(ValueError):
        ObservationQuality(M, 4, [4], 8, use_age=False)(x, v, s, c, age=torch.zeros(2, M))


@pytest.mark.parametrize("kind", ["cosine", "euclidean"])
def test_consistency_only_over_observed_partners(kind):
    cc = CrossModalConsistency(M, 16, 8, kind)
    z = torch.randn(2, M, 16)
    avail = torch.tensor([[True, True, False, True], [True, False, False, False]])
    out = cc(z, avail)
    assert not out["pair"][0, 2].any() and not out["pair"][0, :, 2].any()
    assert torch.allclose(out["alpha"][0, 0].sum(), torch.tensor(1.0))
    assert out["alpha"][0, 0, 2] == 0
    assert not out["has_partner"][1].any() and torch.all(out["d"][1] == 0)
    z2 = z.clone()
    z2[0, 2] += 50                                                   # an unavailable latent cannot change d
    assert torch.allclose(cc(z2, avail)["d"][0, [0, 1, 3]], out["d"][0, [0, 1, 3]])
    c = out["c"]
    assert (c <= 1 + 1e-5).all() and torch.allclose(c, c.transpose(-1, -2), atol=1e-6)


@pytest.mark.parametrize("mode", ["normalized", "multiplicative", "softmax"])
def test_fusion_weights(mode):
    f = AdaptiveFusion(M, 16, 8, 16, mode)
    z, h = torch.randn(3, M, 16), torch.randn(3, 8)
    r, d = torch.rand(3, M), torch.rand(3, M)
    usable = torch.tensor([[True, True, False, True], [True, False, False, False], [True] * 4])
    w, w_hat, z_f = f(z, r, d, h, usable)
    assert torch.all(w[~usable] == 0) and torch.all(w_hat[~usable] == 0) and (w >= 0).all()
    assert torch.allclose(w_hat.sum(-1), torch.ones(3), atol=1e-5)
    coef = r * w if mode == "multiplicative" else w_hat
    assert torch.allclose(z_f, (coef[..., None] * z).sum(1), atol=1e-5)


def test_reconstruction_never_sees_own_or_missing_latent():
    g = LatentReconstruction(M, 16, 4, 8, 16)
    z = torch.randn(2, M, 16, requires_grad=True)
    avail = torch.tensor([[True, True, False, True], [True, True, True, True]])
    q, h = torch.randn(2, M, 4), torch.randn(2, 8)
    z_hat, n_obs = g(z, avail, q, h)
    for m in range(M):
        (grad,) = torch.autograd.grad(z_hat[:, m].sum(), z, retain_graph=True)
        assert torch.all(grad[:, m] == 0)                            # own latent is never an input
    (grad,) = torch.autograd.grad(z_hat.sum(), z)
    assert torch.all(grad[0, 2] == 0)                                # unavailable latent never used
    assert n_obs.tolist() == [[2, 2, 3, 2], [3, 3, 3, 3]]


# model ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("model_kw", [{}, {"temporal": "lstm"}, {"fusion": "softmax"}, {"fusion": "multiplicative"},
                                      {"reconstruction": False}, {"uncertainty": False},
                                      {"consistency": "euclidean"}, {"temporal_dt_input": True}])
def test_forward_shapes(model_kw):
    cfg = small_cfg(**model_kw)
    m = RMPSModel(cfg.model, 1)
    b = make_batch()
    b["dt"] = torch.full((B, T), 3.0)
    out = m(b)
    assert out["mu"].shape == (B, T, 2) and out["ri_logit"].shape == (B, T) and out["h"].shape == (B, T, 16)
    assert out["r"].shape == (B, T, M) and out["w_hat"].shape == (B, T, M) and out["z"].shape == (B, T, M, 16)
    assert ((out["r"] >= 0) & (out["r"] <= 1)).all()
    if model_kw.get("reconstruction", True):
        assert out["recon"][0, :, 2].all() and not out["recon"][1].any()
        assert (out["w"][0, :, 2] > 0).all()
    else:
        assert out["z_hat"] is None and torch.all(out["w"][0, :, 2] == 0)
    assert (out["logvar"] is None) == (model_kw.get("uncertainty") is False)


def test_frame_without_usable_modality_keeps_state():
    cfg = small_cfg(reconstruction=False)
    m = RMPSModel(cfg.model, 1)
    b = make_batch()
    b["valid"][:, 2] = False
    b["avail"][:, 2] = False
    out = m(b)
    assert not out["fused_ok"][:, 2].any()
    assert torch.allclose(out["h"][:, 2], out["h"][:, 1])


def test_track_head_and_age_refused_without_data():
    with pytest.raises(NotImplementedError):
        RMPSModel(small_cfg(track_head=True).model, 1)
    m = RMPSModel(small_cfg(use_age=True).model, 1)
    with pytest.raises(ValueError):
        m(make_batch())


# degradation ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("op", DEGRADATION_OPS)
def test_each_op_degrades_exactly_one_modality(op):
    b = make_batch()
    orig = {k: v.clone() for k, v in b.items()}
    cfg = C.DegradationConfig()
    d, info = degrade(b, cfg, torch.Generator().manual_seed(3), force_op=op)
    for k in b:
        assert torch.equal(b[k], orig[k]) or (torch.isnan(b[k]).any() and torch.allclose(b[k], orig[k], equal_nan=True))
    assert info.degraded.all() and info.ops == [op] * B
    for i in range(B):
        mi = int(info.modality[i])
        assert orig["avail"][i, :, mi].any()                         # only an observed modality is degraded
        others = [j for j in range(M) if j != mi]
        assert torch.equal(d["x"][i][:, others], b["x"][i][:, others])
        assert torch.equal(d["valid"][i][:, others], b["valid"][i][:, others])
        changed = not (torch.equal(d["x"][i, :, mi], b["x"][i, :, mi]) and
                       torch.equal(d["valid"][i, :, mi], b["valid"][i, :, mi]))
        assert changed and info.steps[i].any()
        if op in ("remove", "drop_frames"):
            st = info.steps[i]
            assert not d["avail"][i, st, mi].any() and (d["status"][i, st, mi] == 2).all()
            assert not d["valid"][i, st, mi].any()
        if op == "remove":
            assert info.steps[i].all()
        if op == "invert":
            v = b["valid"][i, :, mi]
            assert torch.equal(d["x"][i, :, mi][v], -b["x"][i, :, mi][v])
        if op == "time_shift":
            k = int((~info.steps[i]).sum())
            assert torch.equal(d["x"][i, k:, mi], b["x"][i, :T - k, mi])


def test_degradation_reproducible_and_probability():
    b = make_batch()
    cfg = C.DegradationConfig()
    d1, i1 = degrade(b, cfg, torch.Generator().manual_seed(7))
    d2, i2 = degrade(b, cfg, torch.Generator().manual_seed(7))
    assert i1.ops == i2.ops and torch.equal(d1["x"], d2["x"])
    cfg0 = dataclasses.replace(cfg, p_degrade=0.0)
    d0, i0 = degrade(b, cfg0, torch.Generator().manual_seed(7))
    assert not i0.degraded.any() and torch.equal(d0["x"], b["x"])


# pseudo-labels --------------------------------------------------------------------------------------------------
def test_pseudo_label_monotone():
    cfg = C.PseudoLabelConfig()
    e = torch.linspace(0, 5, 50)
    lab = label_from(e, torch.zeros_like(e), cfg)
    assert (lab[1:] <= lab[:-1]).all() and lab[0] == cfg.clean_target
    lab2 = label_from(torch.zeros_like(e), e, cfg)
    assert (lab2[1:] <= lab2[:-1]).all()


@pytest.mark.parametrize("measure", ["prediction_shift", "target_error_increase"])
def test_pseudo_labels_masks(measure):
    cfg = small_cfg()
    cfg.pseudo_label.error_measure = measure
    m = RMPSModel(cfg.model, 1)
    b = make_batch()
    with torch.no_grad():
        clean = m(b)
        d, info = degrade(b, cfg.degradation, torch.Generator().manual_seed(0), force_op="noise", force_modality=0)
        deg = m(d)
    pl = reliability_pseudo_labels(clean, deg, info, b["y"], cfg.pseudo_label)
    dm = pl["degraded_modality_mask"]
    assert dm[:, :, 0].all() and not dm[:, :, 1:].any()
    assert torch.all(pl["deg_labels"][~dm] == cfg.pseudo_label.clean_target)
    assert (pl["deg_labels"][dm] <= cfg.pseudo_label.clean_target).all()
    assert not pl["deg_mask"][0, :, 2].any() and not pl["clean_mask"][0, :, 2].any()   # unobserved: no label


# losses ---------------------------------------------------------------------------------------------------------
def test_missing_targets_are_masked_not_filled():
    mu = torch.zeros(1, 2, 2)
    y = torch.tensor([[[1.0, float("nan")], [float("nan"), float("nan")]]])
    sm = step_mask(y, "all")
    assert torch.isclose(intensity_loss(mu, y, sm, "l1"), torch.tensor(1.0))
    assert intensity_loss(mu, torch.full_like(y, float("nan")), sm, "l1") == 0
    assert step_mask(y, "last").tolist() == [[False, True]]
    assert masked_mean(torch.ones(3), torch.zeros(3, dtype=torch.bool)) == 0


def test_reliability_loss_minimised_at_label():
    lab = torch.full((4,), 0.3)
    mask = torch.ones(4, dtype=torch.bool)
    assert reliability_loss(lab, lab, mask, "mse") == 0
    assert reliability_loss(lab, lab, mask, "bce") < reliability_loss(torch.full((4,), 0.9), lab, mask, "bce")


def test_weighted_total_has_six_terms():
    assert TERMS == ("intensity", "ri", "latent", "consistency", "reliability", "uncertainty")
    lc = C.LossConfig()
    terms = {k: torch.tensor(float(i + 1)) for i, k in enumerate(TERMS)}
    assert weighted_total(terms, lc) == 21
    lc.lambda_latent = 0.0
    assert weighted_total(terms, lc) == 18
    with pytest.raises(ValueError):
        weighted_total({k: v for k, v in terms.items() if k != "ri"}, lc)


@pytest.mark.parametrize("op", DEGRADATION_OPS)
def test_compute_loss_backward(op):
    cfg = small_cfg()
    m = RMPSModel(cfg.model, 1)
    out = compute_loss(m, make_batch(), cfg, torch.Generator().manual_seed(0), force_op=op)
    assert set(out["terms"]) == set(TERMS)
    assert torch.isfinite(out["loss"]) and all(torch.isfinite(v) for v in out["terms"].values())
    out["loss"].backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert out["n_reliability_labels"] > 0
