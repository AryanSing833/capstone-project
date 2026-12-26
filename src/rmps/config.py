"""RMPS configuration. Every field records where its value comes from.

The patent (Patent.pdf) fixes:
- the eight core stages (key-formula table, p15-16);
- the six loss terms (p12);
- controlled degradation and reliability pseudo-labelling (p12, p15).

It leaves these open:
- the network family ("family-independent", p9);
- dimensions;
- the forms of the loss terms ("details of the loss terms will vary", p12);
- the loss weights lambda1..lambda6;
- every training hyper-parameter.

Each field is tagged with one of the ``KINDS`` below, so nothing is silently invented. The fixed internals of a
choice (for example kernel size inside the small CNN) are stated in that choice's note.

``python -m src.rmps.config`` prints the full table.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

KINDS = {
    "patent": "specified by the patent",
    "patent_optional": "optional embodiment named by the patent; enabling it is a choice",
    "choice": "NOT specified by the patent; implementation choice, open to change",
    "decision": "NOT specified; project-owner decision pending",
    "interpretation": "patent formula is ambiguous; this is the reading implemented",
    "data_limitation": "specified by the patent, but the prepared data cannot supply it",
    "path": "input file (prepared data, opened read-only)",
}
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "rmps_default.yaml"
DEGRADATION_OPS = ("remove", "mask_region", "noise", "contamination", "blur", "time_shift", "drop_frames", "invert")


def _f(default: Any, kind: str, ref: str, note: str):
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    meta = {"kind": kind, "ref": ref, "note": note}
    if isinstance(default, (dict, list)):
        return field(default_factory=lambda d=default: type(d)(d), metadata=meta)
    return field(default=default, metadata=meta)


@dataclass
class DataConfig:
    h5_path: str = _f("data/processed/nio_tcir/nio_tcir_128.h5", "path", "FINAL_DATA_PREPARATION_REPORT §3", "")
    labels_csv: str = _f("data/processed/nio_tcir/nio_tcir_labels.csv", "path", "same", "")
    prep_report: str = _f("outputs/inspection/nio_tcir/nio_tcir_preparation_report.json", "path", "same",
                          "source of the train-split-only channel mean/std")
    seq_len: int = _f(8, "choice", "p12 h_t", "frames per sequence fed to the temporal model T")
    stride: int = _f(1, "choice", "-", "step between sequence start frames")
    max_gap_hours: float = _f(3.0, "choice", "-",
                              "a sequence never spans a gap longer than this (TCIR frames are 3-hourly)")
    horizons_hours: list = _f([24], "decision", "p4 'future intensity'", "forecast horizons; patent gives none")
    ri_window_hours: float = _f(24.0, "decision", "p4 'rapid intensification'", "RI window; patent gives none")
    ri_threshold_kt: float = _f(30.0, "decision", "p4", "RI threshold (common 30 kt / 24 h); patent gives none")
    constant_channel_policy: str = _f("unavailable", "decision", "FINAL_DATA_PREPARATION_REPORT §2.2",
                                      "status-3 (finite but constant, e.g. night VIS): 'unavailable' or 'observed'")
    target_standardisation: str = _f("train_vmax_mean_std", "choice", "-",
                                     "Vmax targets (now and horizons) standardised with the train-split Vmax "
                                     "mean/std computed from the labels CSV")


@dataclass
class ModelConfig:
    encoder: str = _f("small_cnn", "choice", "p9 'family-independent'",
                      "E_m: conv3x3 stride 2 + GroupNorm + GELU per width, global mean pool, linear. "
                      "Input = [observation with invalid pixels zeroed, validity mask]. 'densenet121' "
                      "selects a pretrained torchvision DenseNet-121 per modality instead "
                      "(src/rmps/encoders_densenet.py); see configs/rmps_densenet121.yaml")
    encoder_widths: list = _f([16, 32, 64, 64], "choice", "p9",
                              "channels of the encoder conv stages (small_cnn only; ignored by densenet121)")
    densenet_pretrained: bool = _f(True, "choice", "-",
                                   "densenet121 encoder only: load DenseNet121_Weights.IMAGENET1K_V1 "
                                   "(Option A stem adaptation) instead of random init")
    densenet_stage: str = _f("A", "choice", "-",
                             "densenet121 encoder only: 'A' = frozen backbone + trainable 1024->64 "
                             "projection; 'B' = additionally unfreezes denseblock4 (partial fine-tuning). "
                             "Ignored by small_cnn")
    densenet_memory_efficient: bool = _f(False, "choice", "-",
                                         "densenet121 encoder only: torchvision's memory_efficient flag "
                                         "(checkpointing) for the DenseNet feature extractor")
    latent_dim: int = _f(64, "choice", "-", "size of z_m and z_F")
    quality_dim: int = _f(16, "choice", "-", "size of q_m")
    quality_conv_widths: list = _f([8, 16], "choice", "p9 'quality features ... extracted directly from the "
                                   "observation'", "small conv feature extractor inside Q_m")
    hidden_dim: int = _f(64, "choice", "-", "size of the temporal state h_t")
    mlp_hidden: int = _f(64, "choice", "-", "hidden width of every 2-layer GELU MLP (Q, R, F, G, heads)")
    use_age: bool = _f(False, "data_limitation", "p9 q_age,m = exp(-lambda_m a_m)",
                       "implemented, but the data has one time per frame and no per-modality age; the NIO "
                       "dataset refuses use_age=True")
    consistency: str = _f("cosine", "choice", "p9 (cosine, distance, learned, ... all allowed)",
                          "C(z_i, z_j) on per-modality linear projections; 'cosine' or 'euclidean' "
                          "(c = exp(-||p_i - p_j||^2))")
    consistency_proj_dim: int = _f(32, "choice", "-", "projection size used inside C")
    disagreement_weights: str = _f("learned_softmax", "choice", "p9 d_i = sum alpha_ij d_ij",
                                   "alpha_ij = softmax over available partners of a learned M x M matrix")
    reliability_form: str = _f("scalar_sigmoid", "choice", "p10 (scalar, distribution, vector, ... allowed)",
                               "r_m in [0, 1]")
    reliability_star_head: str = _f("separate", "choice", "p11 'a reliability ... r*_m'",
                                    "r*_m of a reconstructed latent comes from a separate head with R's inputs")
    fusion: str = _f("normalized", "patent", "p10 / formula 6; alternatives p11",
                     "'normalized' (w~ = w / sum w, z_F = sum w~ z), 'multiplicative' (z_F = sum r w z), "
                     "'softmax' (w = softmax f(z, r, c, h))")
    weight_activation: str = _f("softplus", "choice", "-", "keeps w_m >= 0 so the normalisation is valid")
    reconstruction: bool = _f(True, "patent_optional", "p11 / formula 7", "missing-modality latent G_m")
    reconstruction_min_observed: int = _f(1, "choice", "-",
                                          "G_m is used only if at least this many other modalities are observed")
    temporal: str = _f("gru", "choice", "p12 (Transformer, ConvLSTM, RNN, TCN, SSM allowed)",
                       "recurrent cell matching h_t = T(z_F,t, h_{t-1}); 'gru' or 'lstm'; zero initial state")
    temporal_dt_input: bool = _f(False, "choice", "p4 'temporal information'",
                                 "if True, hours since the previous frame are appended to z_F,t")
    context_for_R_F_G: str = _f("h_prev", "interpretation", "formulas 4, 5, 7 use h_t; formula 8 makes h_t "
                                "depend on z_F,t", "R, F and G read h_{t-1}: h_t cannot be an input of the "
                                "fusion that produces it")
    uncertainty: bool = _f(True, "patent_optional", "p4, p8 uncertainty estimation", "log-variance heads")
    track_head: bool = _f(False, "decision", "p4 lists track as an output; p12 has no track loss term",
                          "off: training it needs a 7th loss term, which is not in the patent's L")


@dataclass
class LossConfig:
    lambda_intensity: float = _f(1.0, "choice", "p12 lambda1", "placeholder: value not specified")
    lambda_ri: float = _f(1.0, "choice", "p12 lambda2", "placeholder: value not specified")
    lambda_latent: float = _f(1.0, "choice", "p12 lambda3", "placeholder: value not specified")
    lambda_consistency: float = _f(1.0, "choice", "p12 lambda4", "placeholder: value not specified")
    lambda_reliability: float = _f(1.0, "choice", "p12 lambda5", "placeholder: value not specified")
    lambda_uncertainty: float = _f(1.0, "choice", "p12 lambda6", "placeholder: value not specified")
    intensity_kind: str = _f("l1", "choice", "p12 L_intensity", "'l1' or 'mse' on standardised Vmax (now + horizons)")
    ri_kind: str = _f("bce", "choice", "p12 L_RI", "binary cross-entropy on the RI logit")
    latent_detach_target: bool = _f(True, "choice", "p11 L_latent = ||z_m - z^_m||^2",
                                    "stop-gradient on the observed z_m target")
    consistency_form: str = _f("clean_agreement_plus_degraded_margin", "choice", "p12 L_consistency (form not given)",
                               "mean d_ij over observed pairs of the clean pass + weight * mean relu(margin - d_ij) "
                               "over pairs containing the degraded modality")
    consistency_margin: float = _f(0.5, "choice", "-", "margin of the degraded-pair term")
    consistency_degraded_weight: float = _f(1.0, "choice", "-", "weight of the degraded-pair term")
    reliability_kind: str = _f("bce", "choice", "p12 L_reliability", "'bce' or 'mse' between r_m and the pseudo-label")
    uncertainty_form: str = _f("gaussian_nll", "choice", "p12 L_uncertainty",
                               "0.5 * (log var + err^2 / var) on the intensity outputs")
    logvar_clamp: float = _f(10.0, "choice", "-", "log-variance clamped to [-c, c] for stability")
    supervised_passes: list = _f(["clean", "degraded"], "choice", "p12 robustness training",
                                 "passes on which L_intensity, L_RI, L_latent and L_uncertainty are applied")
    supervise_steps: str = _f("all", "choice", "-", "intensity / RI / uncertainty supervised at 'all' labelled "
                              "timesteps of a sequence or only the 'last'")


@dataclass
class DegradationConfig:
    p_degrade: float = _f(0.5, "choice", "p12, p15", "probability that a sample is degraded")
    max_modalities_per_sample: int = _f(1, "patent", "p15 'only degrade one modality'", "")
    op_weights: dict = _f({k: 1.0 for k in DEGRADATION_OPS}, "choice",
                          "ops listed p12, p15; their sampling weights are not",
                          "invert is the reading of 'adding the exact opposites of observations' (p12): "
                          "sign flip of the standardised field")
    severity_min: float = _f(0.2, "choice", "-", "severity is drawn uniformly in [min, max]")
    severity_max: float = _f(1.0, "choice", "-", "")
    noise_sigma: float = _f(1.0, "choice", "-", "Gaussian noise std at severity 1 (standardised units)")
    contamination_amplitude: float = _f(3.0, "choice", "-", "amplitude of an additive Gaussian blob at severity 1")
    contamination_radius_frac: float = _f(0.125, "choice", "-", "blob radius / image size")
    mask_max_frac: float = _f(0.5, "choice", "-", "side of the masked square / image size at severity 1")
    blur_max_factor: int = _f(8, "choice", "-", "spatial degradation: block-average factor at severity 1")
    time_shift_max_steps: int = _f(4, "choice", "-", "stale observation: frame t replaced by t - k at severity 1")
    drop_frames_max_frac: float = _f(0.5, "choice", "-",
                                     "fraction of the sequence's frames of the modality dropped at severity 1")


@dataclass
class PseudoLabelConfig:
    error_measure: str = _f("prediction_shift", "choice", "p12 'higher prediction error in a prediction "
                            "consistency measure'", "'prediction_shift' |mu_deg - mu_clean| or "
                            "'target_error_increase' relu(|mu_deg - y| - |mu_clean - y|), standardised units")
    error_scale: float = _f(1.0, "choice", "-", "a in the mapping")
    disagreement_scale: float = _f(1.0, "choice", "p12 'or higher cross-modal disagreement'",
                                   "b in the mapping, on relu(d_deg - d_clean)")
    mapping: str = _f("exp", "choice", "-", "r~ = clean_target * exp(-(a * err + b * dd))")
    clean_target: float = _f(1.0, "choice", "-", "label of an undegraded observed modality")
    label_undegraded: bool = _f(True, "choice", "-", "whether undegraded observed modalities are labelled")


SECTION_CLASSES = {"data": DataConfig, "model": ModelConfig, "loss": LossConfig,
                   "degradation": DegradationConfig, "pseudo_label": PseudoLabelConfig}


@dataclass
class RMPSConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    degradation: DegradationConfig = field(default_factory=DegradationConfig)
    pseudo_label: PseudoLabelConfig = field(default_factory=PseudoLabelConfig)


_ENUMS = {
    ("data", "constant_channel_policy"): {"unavailable", "observed"},
    ("data", "target_standardisation"): {"train_vmax_mean_std"},
    ("model", "encoder"): {"small_cnn", "densenet121"},
    ("model", "densenet_stage"): {"A", "B"},
    ("model", "consistency"): {"cosine", "euclidean"},
    ("model", "disagreement_weights"): {"learned_softmax"},
    ("model", "reliability_form"): {"scalar_sigmoid"},
    ("model", "reliability_star_head"): {"separate"},
    ("model", "fusion"): {"normalized", "multiplicative", "softmax"},
    ("model", "weight_activation"): {"softplus"},
    ("model", "temporal"): {"gru", "lstm"},
    ("model", "context_for_R_F_G"): {"h_prev"},
    ("loss", "intensity_kind"): {"l1", "mse"},
    ("loss", "ri_kind"): {"bce"},
    ("loss", "consistency_form"): {"clean_agreement_plus_degraded_margin"},
    ("loss", "reliability_kind"): {"bce", "mse"},
    ("loss", "uncertainty_form"): {"gaussian_nll"},
    ("loss", "supervise_steps"): {"all", "last"},
    ("pseudo_label", "error_measure"): {"prediction_shift", "target_error_increase"},
    ("pseudo_label", "mapping"): {"exp"},
}


def validate(cfg: RMPSConfig) -> RMPSConfig:
    for (sec, name), allowed in _ENUMS.items():
        v = getattr(getattr(cfg, sec), name)
        if v not in allowed:
            raise ValueError(f"{sec}.{name}={v!r}; implemented: {sorted(allowed)}")
    d, g = cfg.data, cfg.degradation
    if d.seq_len < 1 or d.stride < 1 or not d.horizons_hours:
        raise ValueError("seq_len, stride >= 1 and at least one horizon are required")
    if g.max_modalities_per_sample != 1:
        raise ValueError("the patent prototype degrades one modality at a time (p15)")
    if not 0 <= g.p_degrade <= 1 or not 0 < g.severity_min <= g.severity_max <= 1:
        raise ValueError("invalid degradation probability / severities")
    unknown = set(g.op_weights) - set(DEGRADATION_OPS)
    if unknown or any(w < 0 for w in g.op_weights.values()) or sum(g.op_weights.values()) <= 0:
        raise ValueError(f"invalid degradation op weights (unknown: {sorted(unknown)})")
    if set(cfg.loss.supervised_passes) - {"clean", "degraded"} or not cfg.loss.supervised_passes:
        raise ValueError("supervised_passes must be a non-empty subset of {clean, degraded}")
    return cfg


def from_dict(d: dict | None) -> RMPSConfig:
    d = d or {}
    unknown = set(d) - set(SECTION_CLASSES)
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    parts = {}
    for sec, cls in SECTION_CLASSES.items():
        sub = d.get(sec) or {}
        bad = set(sub) - {f.name for f in fields(cls)}
        if bad:
            raise ValueError(f"unknown keys in {sec}: {sorted(bad)}")
        parts[sec] = cls(**sub)
    return validate(RMPSConfig(**parts))


def load_config(path: Path | str = DEFAULT_CONFIG) -> RMPSConfig:
    with open(path, encoding="utf-8") as fh:
        return from_dict(yaml.safe_load(fh))


def to_dict(cfg: RMPSConfig) -> dict:
    return asdict(cfg)


def registry(cfg: RMPSConfig | None = None) -> list[dict[str, Any]]:
    cfg = cfg or RMPSConfig()
    rows = []
    for sec, cls in SECTION_CLASSES.items():
        for f in fields(cls):
            rows.append({"path": f"{sec}.{f.name}", "value": getattr(getattr(cfg, sec), f.name), **f.metadata})
    return rows


def markdown_table(cfg: RMPSConfig | None = None, kinds: set[str] | None = None) -> str:
    out = ["| Field | Value | Kind | Patent reference | Note |", "|---|---|---|---|---|"]
    for r in registry(cfg):
        if kinds is None or r["kind"] in kinds:
            out.append(f"| `{r['path']}` | `{r['value']}` | {r['kind']} | {r['ref']} | {r['note']} |")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description="Print the RMPS configuration registry")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--kinds", nargs="*", default=None)
    a = p.parse_args()
    print(markdown_table(load_config(a.config), set(a.kinds) if a.kinds else None))


if __name__ == "__main__":
    main()
