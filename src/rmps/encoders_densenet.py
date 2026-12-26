"""Experiment 4 (Phase 3): pretrained torchvision DenseNet-121 modality encoders.

This module is a drop-in alternative to ``SmallCNNEncoder`` / ``ModalityEncoders`` in
``stages.py`` for patent stage 1 (``z_m = E_m(x_m)``, p15-16). It does not touch
``stages.py``, ``model.py``'s downstream wiring, or any of quality/consistency/reliability/
fusion/reconstruction/temporal/heads -- only the encoder is replaced, selected through
``cfg.model.encoder == "densenet121"`` (see ``config.py``, ``model.py``).

Required encoder flow (brief §2): DenseNet-121 features -> Global Average Pooling ->
Linear(1024, 64). Each of the four modalities (IR, WV, VIS, PMW) gets its own independent
encoder instance; they are never combined into one four-channel network.

## Pretrained stem initialisation (brief §3, "Option A")

``DenseNet121_Weights.IMAGENET1K_V1`` is a 3-channel (RGB) network. The project's modality
input is 2-channel: [standardised physical value with invalid pixels zeroed, validity
mask] (the same convention as ``layers.masked_input``), so ``conv0`` is rebuilt with 2
input channels:

- Channel 0 (value) <- the **mean** of the three pretrained R, G, B kernel slices.
- Channel 1 (mask) <- **zero**.
- The bias, if the pretrained conv had one, is copied unchanged.

Averaging the three RGB kernel slices into one is a lossy, documented approximation: the
new single kernel reacts to the *average* of whatever the three colour-selective filters
reacted to, not to each of them independently. Colour-specific information coded by the
difference between the R, G and B slices (e.g. a filter that fires on "reddish edges" and
is silent on identical-brightness blue edges) is discarded by this averaging. This
implementation does **not** claim that the original RGB filters are preserved; only their
per-output-channel mean is.

No ImageNet RGB mean/std normalisation is applied anywhere in this module: the two input
channels are not RGB pixels, and are already standardised by the project's own data
pipeline (``dataset.py``). All pretrained convolutional weights other than ``conv0``, and
the whole pretrained BatchNorm pipeline, are copied unchanged from torchvision's
``IMAGENET1K_V1`` weights. The original classifier head is dropped entirely (never
constructed).

## BatchNorm policy

The input domain (standardised brightness-temperature / rain-rate / reflectance fields,
plus a binary mask) differs from ImageNet RGB photographs, so an explicit, testable
BatchNorm policy is required rather than relying on an implicit train()/eval() toggle on
the whole model. Two configurable stages exist, selected per encoder (and driven from
``cfg.model.densenet_stage`` via ``DenseNet121ModalityEncoders.set_stage``):

**Stage A** (default; frozen backbone):
- Every pretrained convolutional weight has ``requires_grad=False``.
- Every pretrained BatchNorm's affine parameters (``weight``, ``bias``) have
  ``requires_grad=False``.
- BatchNorm **running statistics are allowed to update** using training-split data, because
  running-stat updates happen as a direct in-place forward-pass side effect (governed by
  ``module.training``, not by ``requires_grad``) -- freezing the affine parameters does not
  freeze the running statistics, and the brief explicitly wants the latter to adapt to the
  new input domain.
- Only the projection (``Linear(1024, 64)``) and everything downstream of it receives
  gradients. The backbone forward pass is wrapped in ``torch.no_grad()``; the projection
  call is not, so gradients reach ``proj`` but never the backbone (whose parameters are
  frozen anyway).
- Calling the encoder's (or the whole model's) ``.train()`` before a training step, and
  ``.eval()`` before validation/test, is sufficient and correct in Stage A: ``.eval()``
  switches every BatchNorm (including the frozen backbone's) to use its running statistics
  without updating them, which is exactly "prevent validation/test data from influencing
  running statistics".

**Stage B** (opt-in; partial fine-tuning of DenseBlock 4):
- ``denseblock1``, ``transition1``, ``denseblock2``, ``transition2``, ``denseblock3``,
  ``transition3`` (and the stem: ``conv0``, ``norm0``, ``relu0``, ``pool0``) stay frozen
  exactly as in Stage A, including their BatchNorm running statistics: they must **not**
  resume updating merely because the rest of the model is now training.
- ``denseblock4`` and the trailing ``norm5`` become fully trainable (weights, BatchNorm
  affine parameters, and BatchNorm running statistics all update normally in train mode).
- The brief warns against "blindly" calling ``.train()`` on the whole model after manually
  putting some BatchNorm layers into eval mode, because a later blanket ``model.train()``
  (as an ordinary training loop calls every epoch) would silently undo that and resume
  updating the frozen layers' running statistics. The reliable mechanism implemented here is
  an **override of ``nn.Module.train()``** on ``DenseNet121Encoder`` itself: after the normal
  recursive ``super().train(mode)`` call, it re-applies ``.eval()`` to the Stage-B-frozen
  submodules. Because this override lives on the module itself, it fires correctly no matter
  how naively an external training loop calls ``model.train()`` -- there is no reliance on the
  training loop remembering to special-case this encoder.
- The forward pass is **not** wrapped in ``torch.no_grad()`` in Stage B, so DenseBlock 4
  receives gradients; the frozen prefix still receives none, both because its parameters have
  ``requires_grad=False`` (autograd does not build a graph for a subtree whose tensors and
  parameters are all non-differentiable) and, independently, because it is held in eval mode.

## Known limitation

``conv0``'s mask-channel kernel is initialised to all zeros (§3). In Stage A it never
changes (the whole stem is frozen), so the model's encoder literally ignores the validity
mask at the pixel level for the entire Stage-A run -- unlike the baseline ``SmallCNNEncoder``,
whose conv stack is trained from scratch and can learn to use the mask channel immediately.
This is a direct, expected consequence of freezing a zero-initialised kernel, not a bug; it
is one of the documented differences stemming from pretrained initialisation and is
discussed in the Phase 3 implementation report.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import DenseNet121_Weights, densenet121

from src.rmps.layers import masked_input

DENSENET_FEATURE_DIM = 1024          # DenseNet-121's final feature channel count (norm5 output)
DENSENET_LATENT_DIM_DEFAULT = 64     # z_m size required by the brief / RMPS downstream stages

# features.named_children() names that Stage B keeps permanently frozen: both weights and
# BatchNorm running statistics stay fixed regardless of any later model.train() call.
STAGE_B_FROZEN_FEATURE_NAMES = ("conv0", "norm0", "relu0", "pool0",
                               "denseblock1", "transition1",
                               "denseblock2", "transition2",
                               "denseblock3", "transition3")
# features.named_children() names that Stage B makes trainable.
STAGE_B_TRAINABLE_FEATURE_NAMES = ("denseblock4", "norm5")
STAGES = ("A", "B")


def _adapt_stem(conv0: nn.Conv2d) -> nn.Conv2d:
    """Build the 2-channel replacement conv0. See the module docstring, "Pretrained stem
    initialisation", for exactly what this does and does not preserve."""
    new_conv = nn.Conv2d(2, conv0.out_channels, kernel_size=conv0.kernel_size, stride=conv0.stride,
                         padding=conv0.padding, bias=conv0.bias is not None)
    with torch.no_grad():
        value_kernel = conv0.weight.mean(dim=1, keepdim=True)   # (out_ch, 1, kh, kw): mean of R,G,B slices
        new_conv.weight[:, 0:1].copy_(value_kernel)
        new_conv.weight[:, 1:2].zero_()
        if conv0.bias is not None:
            new_conv.bias.copy_(conv0.bias)
    return new_conv


class DenseNet121Encoder(nn.Module):
    """One modality's encoder. Input (B, 2, H, W) -> DenseNet-121 features -> GAP -> Linear(1024, out_dim).

    ``x``, ``valid`` follow the same convention as ``SmallCNNEncoder.forward``
    (``stages.py``): ``x`` is the standardised physical value (invalid pixels arbitrary),
    ``valid`` is the per-pixel boolean mask. This module builds ``[x with invalid pixels
    zeroed, valid]`` internally via the shared ``masked_input`` helper, exactly as
    ``SmallCNNEncoder`` does, so the two encoder families are interchangeable from the
    caller's point of view.
    """

    def __init__(self, out_dim: int = DENSENET_LATENT_DIM_DEFAULT, pretrained: bool = True,
                memory_efficient: bool = False):
        super().__init__()
        weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = densenet121(weights=weights, memory_efficient=memory_efficient)
        backbone.features.conv0 = _adapt_stem(backbone.features.conv0)
        self.features = backbone.features            # classifier intentionally never copied / built
        self.proj = nn.Linear(DENSENET_FEATURE_DIM, out_dim)
        self._stage = "A"
        self.set_stage("A")

    # ---- stage control --------------------------------------------------------------------
    def set_stage(self, stage: str) -> None:
        """'A': freeze the whole backbone (requires_grad=False everywhere in `features`).
        'B': additionally unfreeze denseblock4 + norm5 (requires_grad=True)."""
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
        self._stage = stage
        trainable = set(STAGE_B_TRAINABLE_FEATURE_NAMES) if stage == "B" else set()
        for name, module in self.features.named_children():
            train_this = name in trainable
            for p in module.parameters():
                p.requires_grad_(train_this)

    @property
    def stage(self) -> str:
        return self._stage

    def frozen_feature_modules(self) -> list[nn.Module]:
        """`features` submodules that must stay in eval() permanently under the current
        stage's policy, regardless of a blanket `.train()` call. Empty in Stage A because
        Stage A's policy explicitly wants the (frozen-weight) backbone's BatchNorm running
        statistics to keep updating in train mode -- there is nothing to force to eval()."""
        if self._stage != "B":
            return []
        return [m for name, m in self.features.named_children() if name in STAGE_B_FROZEN_FEATURE_NAMES]

    def train(self, mode: bool = True) -> "DenseNet121Encoder":
        """See the module docstring, "BatchNorm policy", for why this override exists:
        it is the reliable mode-setting mechanism the brief asks for, so that an external
        training loop's ordinary `model.train()` cannot silently resume updating Stage B's
        frozen-prefix BatchNorm running statistics."""
        super().train(mode)
        for m in self.frozen_feature_modules():
            m.eval()
        return self

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        inp = masked_input(x, valid)                 # (N, 2, H, W)
        if self._stage == "A":
            with torch.no_grad():
                feat = self.features(inp)             # (N, 1024, 4, 4); no grad reaches the backbone
        else:
            feat = self.features(inp)                 # DenseBlock4 (+norm5) receive gradients
        pooled = feat.mean(dim=(2, 3))                # global average pool -> (N, 1024)
        return self.proj(pooled)                      # (N, out_dim); always receives gradients


class DenseNet121ModalityEncoders(nn.Module):
    """Stage 1, DenseNet-121 variant of `stages.ModalityEncoders`: one independent pretrained
    encoder per modality, stacked into the same (B, M, D) format the rest of the RMPS model
    (quality, consistency, reliability, fusion, reconstruction, temporal, heads) already
    expects from `ModalityEncoders.forward`. Modalities are never combined into one encoder."""

    def __init__(self, keys, out_dim: int = DENSENET_LATENT_DIM_DEFAULT, pretrained: bool = True,
                memory_efficient: bool = False):
        super().__init__()
        self.keys = tuple(keys)
        self.enc = nn.ModuleDict({k: DenseNet121Encoder(out_dim, pretrained, memory_efficient)
                                  for k in self.keys})

    def set_stage(self, stage: str) -> None:
        for e in self.enc.values():
            e.set_stage(stage)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:  # (N, M, H, W) -> (N, M, D)
        if x.shape[1] != len(self.keys):
            raise ValueError(f"expected {len(self.keys)} modalities, got {x.shape[1]}")
        return torch.stack([self.enc[k](x[:, i], valid[:, i]) for i, k in enumerate(self.keys)], 1)


def densenet_optimizer_groups(model: nn.Module, denseblock4_lr: float = 1e-5,
                              other_lr: float = 1e-4) -> list[dict]:
    """Stage B optimiser parameter groups for an `RMPSModel` whose `model.encoders` is a
    `DenseNet121ModalityEncoders` already set to stage 'B' (brief §6).

    Group 1 ("densenet_denseblock4"): every encoder's DenseBlock4 + norm5 parameters, at
    `denseblock4_lr` (default 1e-5).
    Group 2 ("projection_and_downstream"): every other trainable parameter in the whole
    model -- the four 1024->64 projections, and all downstream RMPS stages (quality,
    consistency, reliability, fusion, reconstruction, temporal, heads) -- at `other_lr`
    (default 1e-4).

    Raises ValueError if no DenseBlock4 parameter is trainable (i.e. `set_stage('B')` was
    not called first), or if a parameter would land in both groups.
    """
    encoders = getattr(model, "encoders", model)
    if not isinstance(encoders, DenseNet121ModalityEncoders):
        raise TypeError("model.encoders is not a DenseNet121ModalityEncoders")
    db4_ids: set[int] = set()
    db4_params: list[nn.Parameter] = []
    for enc in encoders.enc.values():
        for name, module in enc.features.named_children():
            if name in STAGE_B_TRAINABLE_FEATURE_NAMES:
                for p in module.parameters():
                    if p.requires_grad and id(p) not in db4_ids:
                        db4_ids.add(id(p))
                        db4_params.append(p)
    if not db4_params:
        raise ValueError("no trainable DenseBlock4 parameters found; call "
                         "encoders.set_stage('B') before building optimizer groups")
    other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in db4_ids]
    if db4_ids & {id(p) for p in other_params}:
        raise ValueError("a parameter appears in both optimizer groups")
    return [{"params": db4_params, "lr": denseblock4_lr, "name": "densenet_denseblock4"},
            {"params": other_params, "lr": other_lr, "name": "projection_and_downstream"}]
