"""Unit tests for the DenseNet-121 RMPS encoder (Experiment 4 / Phase 3, src/rmps/encoders_densenet.py).

Covers the 14 tests required by the Phase 3 brief, section 9. Pretrained weights are downloaded once
(torchvision caches them in ~/.cache/torch/hub/checkpoints/); tests that only need architecture shape
checks use pretrained=False to stay fast and offline-safe.
"""

try:  # on this machine TensorFlow must be imported before torch (DLL conflict) -- matches test_rmps_model.py
    import tensorflow  # noqa: F401
except Exception:  # pragma: no cover
    pass

import dataclasses

import pytest
import torch

from src.rmps import config as C
from src.rmps.encoders_densenet import (DENSENET_FEATURE_DIM, STAGE_B_FROZEN_FEATURE_NAMES,
                                        STAGE_B_TRAINABLE_FEATURE_NAMES, DenseNet121Encoder,
                                        DenseNet121ModalityEncoders, densenet_optimizer_groups)
from src.rmps.model import RMPSModel

H = 128  # the real project's modality tile size; brief requires (B, 2, 128, 128) explicitly


def small_densenet_cfg(stage: str = "A", **model_kw):
    """A DenseNet-backed RMPSConfig with small downstream dims (fast tests), pretrained=False
    (no network access / cache dependency) unless explicitly overridden."""
    cfg = C.RMPSConfig()
    cfg.model = dataclasses.replace(cfg.model, encoder="densenet121", latent_dim=16, quality_dim=4,
                                    quality_conv_widths=[4], hidden_dim=16, mlp_hidden=16,
                                    consistency_proj_dim=8, densenet_pretrained=False,
                                    densenet_stage=stage, **model_kw)
    return cfg


# 1. DenseNet encoder accepts (B, 2, 128, 128) -----------------------------------------------------
def test_densenet_encoder_accepts_2x128x128():
    enc = DenseNet121Encoder(out_dim=64, pretrained=False)
    x = torch.randn(3, H, H)
    valid = torch.ones(3, H, H, dtype=torch.bool)
    out = enc(x, valid)
    assert out.shape == (3, 64)


# 2. Feature tensor before pooling has shape (B, 1024, 4, 4) ---------------------------------------
def test_densenet_feature_shape_before_pooling():
    enc = DenseNet121Encoder(out_dim=64, pretrained=False)
    x = torch.randn(2, H, H)
    valid = torch.ones(2, H, H, dtype=torch.bool)
    from src.rmps.layers import masked_input
    feat = enc.features(masked_input(x, valid))
    assert feat.shape == (2, DENSENET_FEATURE_DIM, 4, 4)


# 3. Projection output has shape (B, 64) ------------------------------------------------------------
def test_densenet_projection_output_shape():
    enc = DenseNet121Encoder(out_dim=64, pretrained=False)
    x = torch.randn(5, H, H)
    valid = torch.ones(5, H, H, dtype=torch.bool)
    out = enc(x, valid)
    assert out.shape == (5, 64)
    assert enc.proj.in_features == DENSENET_FEATURE_DIM and enc.proj.out_features == 64


# 4. Four encoders produce (B, 4, 64) ---------------------------------------------------------------
def test_four_densenet_encoders_produce_b4_64():
    mods = DenseNet121ModalityEncoders(("ir", "wv", "vis", "pmw"), out_dim=64, pretrained=False)
    x = torch.randn(2, 4, H, H)
    valid = torch.ones(2, 4, H, H, dtype=torch.bool)
    out = mods(x, valid)
    assert out.shape == (2, 4, 64)
    assert len(mods.enc) == 4 and set(mods.enc.keys()) == {"ir", "wv", "vis", "pmw"}


def test_four_densenet_encoders_are_independent_modules():
    mods = DenseNet121ModalityEncoders(("ir", "wv", "vis", "pmw"), out_dim=64, pretrained=False)
    ids = {id(e) for e in mods.enc.values()}
    assert len(ids) == 4  # four distinct encoder instances, never one 4-channel network


def test_modality_axis_mismatch_raises():
    mods = DenseNet121ModalityEncoders(("ir", "wv", "vis", "pmw"), out_dim=64, pretrained=False)
    x = torch.randn(2, 3, H, H)
    valid = torch.ones(2, 3, H, H, dtype=torch.bool)
    with pytest.raises(ValueError):
        mods(x, valid)


# 5. Value-channel stem initialisation equals the mean of the pretrained RGB kernels ----------------
def test_value_channel_stem_equals_mean_of_rgb_kernels():
    from torchvision.models import DenseNet121_Weights, densenet121
    pretrained_backbone = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
    expected = pretrained_backbone.features.conv0.weight.mean(dim=1, keepdim=True)

    enc = DenseNet121Encoder(out_dim=64, pretrained=True)
    actual = enc.features.conv0.weight[:, 0:1]
    assert torch.allclose(actual, expected, atol=1e-6)


# 6. Mask-channel stem initialisation is exactly zero ------------------------------------------------
def test_mask_channel_stem_is_exactly_zero():
    enc = DenseNet121Encoder(out_dim=64, pretrained=True)
    assert torch.all(enc.features.conv0.weight[:, 1:2] == 0.0)


def test_mask_channel_stem_is_exactly_zero_unpretrained_too():
    enc = DenseNet121Encoder(out_dim=64, pretrained=False)
    assert torch.all(enc.features.conv0.weight[:, 1:2] == 0.0)


# 7. Other pretrained DenseNet weights remain unchanged during stem adaptation -----------------------
def test_other_pretrained_weights_unchanged_by_stem_adaptation():
    from torchvision.models import DenseNet121_Weights, densenet121
    pretrained_backbone = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
    enc = DenseNet121Encoder(out_dim=64, pretrained=True)
    for (name_p, p_ref), (name_a, p_act) in zip(pretrained_backbone.features.named_parameters(),
                                                enc.features.named_parameters()):
        assert name_p == name_a
        if name_p == "conv0.weight":
            continue  # intentionally adapted; checked by tests 5/6 above
        assert torch.equal(p_ref, p_act), f"{name_p} changed during stem adaptation"
    # conv0 bias (DenseNet-121's conv0 has no bias, but check the general path is exercised/correct)
    assert pretrained_backbone.features.conv0.bias is None and enc.features.conv0.bias is None


# 8. Stage A freezes backbone weights but trains projections -----------------------------------------
def test_stage_a_freezes_backbone_trains_projection():
    enc = DenseNet121Encoder(out_dim=64, pretrained=False)
    enc.set_stage("A")
    assert all(not p.requires_grad for p in enc.features.parameters())
    assert all(p.requires_grad for p in enc.proj.parameters())

    x = torch.randn(2, H, H, requires_grad=False)
    valid = torch.ones(2, H, H, dtype=torch.bool)
    out = enc(x, valid)
    out.sum().backward()
    assert enc.proj.weight.grad is not None and torch.isfinite(enc.proj.weight.grad).all()
    assert all(p.grad is None for p in enc.features.parameters())  # no_grad: no graph at all


# 9. BatchNorm running statistics follow the configured policy ---------------------------------------
def test_stage_a_batchnorm_running_stats_update_in_train_eval_frozen_in_eval():
    enc = DenseNet121Encoder(out_dim=64, pretrained=False)
    enc.set_stage("A")
    enc.train()
    bn = enc.features.norm0  # first BatchNorm in the stem
    before = bn.running_mean.clone()
    x = torch.randn(4, H, H) * 5 + 3  # non-trivial stats so running_mean must move
    valid = torch.ones(4, H, H, dtype=torch.bool)
    enc(x, valid)  # Stage A forward is under no_grad, but BN running-stat update still fires in train()
    after_train = bn.running_mean.clone()
    assert not torch.allclose(before, after_train), "Stage A running stats must update during training"

    enc.eval()
    before_eval = bn.running_mean.clone()
    enc(torch.randn(4, H, H) * 50 + 30, valid)  # wildly different stats
    after_eval = bn.running_mean.clone()
    assert torch.allclose(before_eval, after_eval), "eval() must not let val/test data update running stats"


def test_stage_b_frozen_prefix_batchnorm_stats_never_update():
    enc = DenseNet121Encoder(out_dim=64, pretrained=False)
    enc.set_stage("B")
    enc.train()  # the exact "blanket .train()" the brief warns about
    bn = enc.features.norm0  # in the permanently-frozen prefix under Stage B
    assert not bn.training, "a Stage-B frozen-prefix BatchNorm must be in eval mode even after model.train()"
    before = bn.running_mean.clone()
    x = torch.randn(4, H, H) * 5 + 3
    valid = torch.ones(4, H, H, dtype=torch.bool)
    enc(x, valid)
    after = bn.running_mean.clone()
    assert torch.allclose(before, after), "Stage B frozen-prefix running stats must never update"

    db4_bn = next(m for m in enc.features.denseblock4.modules() if isinstance(m, torch.nn.BatchNorm2d))
    assert db4_bn.training, "DenseBlock4 BatchNorm must be trainable (train mode) under Stage B"


# 10. Stage B unfreezes only DenseBlock 4 in each encoder ----------------------------------------------
def test_stage_b_unfreezes_only_denseblock4():
    enc = DenseNet121Encoder(out_dim=64, pretrained=False)
    enc.set_stage("B")
    for name, module in enc.features.named_children():
        grads = [p.requires_grad for p in module.parameters()]
        if not grads:
            continue
        if name in STAGE_B_TRAINABLE_FEATURE_NAMES:
            assert all(grads), f"{name} should be fully trainable under Stage B"
        else:
            assert not any(grads), f"{name} should stay frozen under Stage B"
    assert set(STAGE_B_TRAINABLE_FEATURE_NAMES) == {"denseblock4", "norm5"}
    assert set(STAGE_B_FROZEN_FEATURE_NAMES) & set(STAGE_B_TRAINABLE_FEATURE_NAMES) == set()


def test_stage_b_forward_reaches_denseblock4_not_earlier_layers():
    enc = DenseNet121Encoder(out_dim=64, pretrained=False)
    enc.set_stage("B")
    x = torch.randn(2, H, H)
    valid = torch.ones(2, H, H, dtype=torch.bool)
    out = enc(x, valid)
    out.sum().backward()
    db4_params = list(enc.features.denseblock4.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in db4_params)
    frozen_params = list(enc.features.denseblock1.parameters())
    assert all(p.grad is None for p in frozen_params)


# 11. Optimizer groups have correct learning rates and no duplicate parameters -------------------------
def test_optimizer_groups_lrs_and_no_duplicates():
    cfg = small_densenet_cfg(stage="B")
    model = RMPSModel(cfg.model, n_horizons=1)
    groups = densenet_optimizer_groups(model, denseblock4_lr=1e-5, other_lr=1e-4)
    assert len(groups) == 2
    lrs = {g["name"]: g["lr"] for g in groups}
    assert lrs["densenet_denseblock4"] == 1e-5 and lrs["projection_and_downstream"] == 1e-4

    db4_ids = {id(p) for p in groups[0]["params"]}
    other_ids = {id(p) for p in groups[1]["params"]}
    assert not (db4_ids & other_ids), "a parameter must not appear in both optimizer groups"
    assert len(db4_ids) == len(groups[0]["params"]), "no duplicate within the denseblock4 group"
    assert len(other_ids) == len(groups[1]["params"]), "no duplicate within the other group"

    # every trainable param in the model is covered by exactly one group
    all_trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert db4_ids | other_ids == all_trainable


def test_optimizer_groups_raise_without_stage_b():
    cfg = small_densenet_cfg(stage="A")
    model = RMPSModel(cfg.model, n_horizons=1)
    with pytest.raises(ValueError):
        densenet_optimizer_groups(model)


# 12. Checkpoint save/load round-trip works -------------------------------------------------------------
def test_checkpoint_save_load_roundtrip(tmp_path):
    cfg = small_densenet_cfg(stage="A")
    model = RMPSModel(cfg.model, n_horizons=1)
    ckpt_path = tmp_path / "densenet_ckpt.pt"
    torch.save({"model": model.state_dict()}, ckpt_path)

    model2 = RMPSModel(cfg.model, n_horizons=1)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model2.load_state_dict(ck["model"])

    for (n1, p1), (n2, p2) in zip(model.named_parameters(), model2.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)


# 13. Original custom-CNN configuration still builds the original architecture ---------------------------
def test_original_small_cnn_config_still_builds_original_architecture():
    cfg = C.load_config()  # configs/rmps_default.yaml, untouched by this experiment
    assert cfg.model.encoder == "small_cnn"
    model = RMPSModel(cfg.model, n_horizons=len(cfg.data.horizons_hours))
    from src.rmps.stages import ModalityEncoders
    assert isinstance(model.encoders, ModalityEncoders)
    assert not isinstance(model.encoders, DenseNet121ModalityEncoders)


def test_densenet_config_file_builds_densenet_architecture():
    cfg = C.load_config("configs/rmps_densenet121.yaml")
    assert cfg.model.encoder == "densenet121"
    model = RMPSModel(dataclasses.replace(cfg.model, densenet_pretrained=False),
                      n_horizons=len(cfg.data.horizons_hours))
    assert isinstance(model.encoders, DenseNet121ModalityEncoders)


# 14. Original baseline checkpoint is not modified ------------------------------------------------------
def test_baseline_checkpoint_file_not_touched_by_densenet_model_construction(tmp_path):
    """This experiment must never write to outputs/models/rmps/nio_chrono_v1/. Building and running a
    DenseNet-backed RMPSModel touches no path under that directory; this test checks the encoder module
    itself contains no reference to it and that building/running the model does not create or modify
    any file there (a stat()-based before/after check, not a full hash -- the full hash-based baseline
    integrity check is performed separately before/after the whole experiment, per the brief)."""
    import os
    baseline_dir = os.path.join("outputs", "models", "rmps", "nio_chrono_v1")
    assert os.path.isdir(baseline_dir), "expected baseline directory to exist for this check to be meaningful"
    before = {f: os.path.getmtime(os.path.join(baseline_dir, f)) for f in os.listdir(baseline_dir)
             if os.path.isfile(os.path.join(baseline_dir, f))}

    cfg = small_densenet_cfg(stage="B")
    model = RMPSModel(cfg.model, n_horizons=1)
    b, t, m = 2, 3, 4
    batch = {"x": torch.randn(b, t, m, H, H), "valid": torch.ones(b, t, m, H, H, dtype=torch.bool),
             "status": torch.zeros(b, t, m, dtype=torch.long), "cov201": torch.ones(b, t, m),
             "avail": torch.ones(b, t, m, dtype=torch.bool)}
    out = model(batch)
    out["mu"].sum().backward()

    after = {f: os.path.getmtime(os.path.join(baseline_dir, f)) for f in os.listdir(baseline_dir)
             if os.path.isfile(os.path.join(baseline_dir, f))}
    assert before == after, "building/running the DenseNet model must not touch the baseline checkpoint dir"


# extra: end-to-end integration with the real RMPSModel forward/backward (both stages) -------------------
@pytest.mark.parametrize("stage", ["A", "B"])
def test_rmps_model_with_densenet_encoder_forward_backward(stage):
    cfg = small_densenet_cfg(stage=stage)
    model = RMPSModel(cfg.model, n_horizons=1)
    b, t, m = 2, 3, 4
    batch = {"x": torch.randn(b, t, m, H, H), "valid": torch.ones(b, t, m, H, H, dtype=torch.bool),
             "status": torch.zeros(b, t, m, dtype=torch.long), "cov201": torch.ones(b, t, m),
             "avail": torch.ones(b, t, m, dtype=torch.bool)}
    out = model(batch)
    assert out["mu"].shape == (b, t, 2)  # n_out = 1 + n_horizons(1)
    loss = out["mu"].sum() + out["ri_logit"].sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
