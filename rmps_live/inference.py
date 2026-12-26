"""Unified read-only PyTorch inference pipeline for all three trained RMPS checkpoints.

Nothing in this module trains, retrains, or modifies a checkpoint, a config file, or any
file under outputs/models/, configs/, data/, dashboard/ or dashboard_rmps/. Every h5/CSV
input is opened read-only via the existing src.rmps.dataset.NIOSequenceDataset.

Why PyTorch, not ONNX, for all three models (per the "do not export ONNX unless
technically necessary" instruction):
- Only nio_chrono_v1 has an existing ONNX export (outputs/models/rmps/nio_chrono_v1/best.onnx).
  nio_densenet121_v1 and nio_densenet121_v2 have none, so an ONNX-only pipeline could not
  cover them without a new export per model.
- src.rmps.export_onnx.PredictionExport exposes only (mu, logvar, ri_logit). The brief asks
  for "modality reliability and fusion-weight visualization" and "robustness testing using
  the actual supported degradation operations" -- these need the model's internal
  dict (r, w_hat, z_hat, avail, usable, ...), which RMPSModel.forward already returns and
  which the ONNX graph does not expose.
- Loading the real nn.Module directly keeps all three models on one identical code path
  (RMPSModel.forward), which is the most consistent-preprocessing option the instruction
  asks for.
Conclusion: no new ONNX export is performed anywhere in this package.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

RMPS_LIVE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = RMPS_LIVE_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rmps import config as rmps_config
from src.rmps.dataset import NIOSequenceDataset, channel_stats
from src.rmps.degradation import degrade
from src.rmps.model import RMPSModel
from src.rmps.modalities import N_MODALITIES, PRESENT_KEYS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------------------------
# Model registry -- paths only, nothing here is written to.
# ---------------------------------------------------------------------------------------------

MODELS = {
    "nio_chrono_v1": {
        "label": "SmallCNN baseline (nio_chrono_v1)",
        "config_path": PROJECT_ROOT / "configs" / "rmps_default.yaml",
        "checkpoint_path": PROJECT_ROOT / "outputs" / "models" / "rmps" / "nio_chrono_v1" / "best.pt",
    },
    "nio_densenet121_v1": {
        "label": "DenseNet-121 v1, lambda_latent=1.0 (nio_densenet121_v1)",
        "config_path": PROJECT_ROOT / "configs" / "rmps_densenet121.yaml",
        "checkpoint_path": PROJECT_ROOT / "outputs" / "models" / "rmps" / "nio_densenet121_v1" / "best.pt",
    },
    "nio_densenet121_v2": {
        "label": "DenseNet-121 v2, lambda_latent=0.05 ablation (nio_densenet121_v2)",
        "config_path": PROJECT_ROOT / "configs" / "rmps_densenet121_v2.yaml",
        "checkpoint_path": PROJECT_ROOT / "outputs" / "models" / "rmps" / "nio_densenet121_v2" / "best.pt",
    },
}

_model_cache: dict[str, tuple[RMPSModel, rmps_config.RMPSConfig]] = {}


def list_models() -> list[dict]:
    return [{"id": k, "label": v["label"]} for k, v in MODELS.items()]


def load_model(model_id: str) -> tuple[RMPSModel, rmps_config.RMPSConfig]:
    """Load (once) a trained RMPSModel + its RMPSConfig. Read-only: opens best.pt with
    torch.load and calls load_state_dict(strict=True); never writes to the checkpoint.

    densenet_pretrained is forced False when *building* the densenet121 architecture before
    the strict state_dict load -- this has zero effect on the final weights (every weight,
    including the backbone, is overwritten by the checkpoint's own trained values under
    strict=True) and avoids an unnecessary network fetch of ImageNet weights at inference
    time. This mirrors the pattern already used by tests/test_rmps_densenet.py.
    """
    if model_id not in MODELS:
        raise ValueError(f"unknown model_id {model_id!r}; choices: {sorted(MODELS)}")
    if model_id in _model_cache:
        return _model_cache[model_id]

    entry = MODELS[model_id]
    cfg = rmps_config.load_config(entry["config_path"])
    model_cfg = cfg.model
    if model_cfg.encoder == "densenet121":
        import dataclasses
        model_cfg = dataclasses.replace(model_cfg, densenet_pretrained=False)

    model = RMPSModel(model_cfg, n_horizons=len(cfg.data.horizons_hours))
    ckpt = torch.load(entry["checkpoint_path"], map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    model.to(DEVICE)

    _model_cache[model_id] = (model, cfg)
    return model, cfg


# ---------------------------------------------------------------------------------------------
# Held-out dataset access (read-only; data config is identical across all three models).
# ---------------------------------------------------------------------------------------------

_dataset_cache: dict[str, NIOSequenceDataset] = {}


def get_dataset(split: str) -> NIOSequenceDataset:
    """One NIOSequenceDataset per split, built from configs/rmps_default.yaml's data section
    (byte-identical to the other two configs' data sections). Opens the h5 in mode 'r'."""
    if split not in _dataset_cache:
        cfg = rmps_config.load_config(MODELS["nio_chrono_v1"]["config_path"])
        _dataset_cache[split] = NIOSequenceDataset(cfg, split)
    return _dataset_cache[split]


def list_test_samples(split: str = "test", limit: int = 200) -> list[dict]:
    ds = get_dataset(split)
    out = []
    for k in range(min(len(ds), limit)):
        idx = ds.windows[k]
        last = int(idx[-1])
        out.append({
            "sample_index": k,
            "storm_id": str(ds.y_raw is not None and _storm_at(ds, last)),
            "time": str(ds.times[last]),
            "n_frames": len(idx),
        })
    return out


def _storm_at(ds: NIOSequenceDataset, row: int) -> str:
    # storm ids were not retained as an attribute array on the dataset; re-derive via h5 lazily.
    f = ds._file()
    return f["storm_id"][row].decode()


def get_test_sample_batch(split: str, sample_index: int) -> dict:
    """One window's model inputs (no y, no ri) plus the raw ground truth for display only.
    Ground truth is returned separately and is NEVER passed to the model."""
    ds = get_dataset(split)
    item = ds[sample_index]
    batch = {k: item[k].unsqueeze(0).to(DEVICE) for k in ("x", "valid", "status", "cov201", "avail")}
    y_std = item["y"].numpy()
    y_kt = y_std * ds.y_std + ds.y_mean
    ri = item["ri"].numpy()
    idx = item["index"].numpy()
    last = int(idx[-1])
    meta = {
        "storm_id": _storm_at(ds, last),
        "time": str(ds.times[last]),
        "ground_truth_vmax_now_kt": float(y_kt[-1, 0]),
        "ground_truth_vmax_plus24h_kt": float(y_kt[-1, 1]) if y_kt.shape[1] > 1 and np.isfinite(y_kt[-1, 1]) else None,
        "ground_truth_ri_24h": (float(ri[-1]) if np.isfinite(ri[-1]) else None),
        "frame_times": [str(ds.times[i]) for i in idx],
    }
    return {"batch": batch, "meta": meta, "y_mean": ds.y_mean, "y_std": ds.y_std}


# ---------------------------------------------------------------------------------------------
# Custom upload: validation + preprocessing, reusing the exact dataset-side logic.
# ---------------------------------------------------------------------------------------------

SEQ_LEN = 8  # identical across all three configs' data.seq_len
REQUIRED_KEYS = ("images", "valid_mask", "channel_status", "valid_fraction_201")


class UploadValidationError(ValueError):
    pass


def _prep_report_path() -> Path:
    return PROJECT_ROOT / "outputs" / "inspection" / "nio_tcir" / "nio_tcir_preparation_report.json"


def validate_and_preprocess_upload(npz: dict) -> dict:
    """Validate a user-uploaded .npz payload against the documented format (see
    UPLOAD_FORMAT.md) and preprocess it exactly as src.rmps.dataset.NIOSequenceDataset does.
    Raises UploadValidationError with a specific reason on any problem. Never substitutes
    missing data and never invents a preprocessing step not already in dataset.py."""
    missing = [k for k in REQUIRED_KEYS if k not in npz]
    if missing:
        raise UploadValidationError(f"missing required array(s): {missing}")

    images = np.asarray(npz["images"])
    valid_mask = np.asarray(npz["valid_mask"])
    status = np.asarray(npz["channel_status"])
    cov201 = np.asarray(npz["valid_fraction_201"])

    expected_img_shape = (SEQ_LEN, 128, 128, N_MODALITIES)
    if images.shape != expected_img_shape:
        raise UploadValidationError(f"images must have shape {expected_img_shape}, got {images.shape}")
    if valid_mask.shape != expected_img_shape:
        raise UploadValidationError(f"valid_mask must have shape {expected_img_shape}, got {valid_mask.shape}")
    if status.shape != (SEQ_LEN, N_MODALITIES):
        raise UploadValidationError(f"channel_status must have shape {(SEQ_LEN, N_MODALITIES)}, got {status.shape}")
    if cov201.shape != (SEQ_LEN, N_MODALITIES):
        raise UploadValidationError(
            f"valid_fraction_201 must have shape {(SEQ_LEN, N_MODALITIES)}, got {cov201.shape}")

    try:
        images = images.astype(np.float32)
    except (TypeError, ValueError) as e:
        raise UploadValidationError(f"images not castable to float32: {e}") from e
    if valid_mask.dtype != np.bool_:
        if not np.isin(valid_mask, [0, 1]).all():
            raise UploadValidationError("valid_mask must be boolean (or strictly 0/1)")
        valid_mask = valid_mask.astype(bool)
    status_int = status.astype(np.int64) if np.issubdtype(status.dtype, np.number) else None
    if status_int is None or not np.array_equal(status_int, status):
        raise UploadValidationError("channel_status must be integer-valued")
    if not np.isin(status_int, [0, 1, 2, 3]).all():
        raise UploadValidationError("channel_status values must be in {0,1,2,3} (ok/partial/unavailable/constant)")
    cov201 = cov201.astype(np.float32)
    if not np.isfinite(cov201).all() or (cov201 < 0).any() or (cov201 > 1).any():
        raise UploadValidationError("valid_fraction_201 must be finite and within [0, 1]")

    finite_mask = np.isfinite(images)
    if valid_mask.any() and not finite_mask[valid_mask].all():
        raise UploadValidationError("images contains non-finite values at pixels marked valid")
    valid_mask = valid_mask & finite_mask

    mean, std = channel_stats(_prep_report_path())  # the exact train-split stats used in training

    img_mhw = np.moveaxis(images, -1, 1)          # (T, M, H, W)
    vm_mhw = np.moveaxis(valid_mask, -1, 1)

    valid_any = vm_mhw.any((-2, -1))               # (T, M)
    avail = NIOSequenceDataset.frame_avail(_ConstantPolicyShim(), status_int, valid_any)
    vm_mhw = vm_mhw & avail[..., None, None]

    x = (img_mhw - mean[None, :, None, None]) / std[None, :, None, None]
    x = np.where(vm_mhw, x, 0.0).astype(np.float32)

    warnings = []
    if not avail.any(-1).any():
        warnings.append("no modality is available/usable in any frame of this sequence; "
                         "the model will carry its zero initial state through unchanged and the "
                         "prediction will not reflect any real observation.")
    elif not avail.any(-1)[-1]:
        warnings.append("no modality is available in the final frame; the prediction uses the "
                         "carried-forward state from the last usable frame instead.")

    batch = {
        "x": torch.from_numpy(x).unsqueeze(0).to(DEVICE),
        "valid": torch.from_numpy(vm_mhw).unsqueeze(0).to(DEVICE),
        "status": torch.from_numpy(status_int).unsqueeze(0).to(DEVICE),
        "cov201": torch.from_numpy(cov201).unsqueeze(0).to(DEVICE),
        "avail": torch.from_numpy(avail).unsqueeze(0).to(DEVICE),
    }
    return {"batch": batch, "warnings": warnings}


class _DataSection:
    constant_channel_policy = "unavailable"


class _ShimConfig:
    data = _DataSection()


class _ConstantPolicyShim:
    """frame_avail is an instance method that only reads self.cfg.data.constant_channel_policy.
    All three shipped configs set this to 'unavailable', so a tiny shim avoids constructing a
    full NIOSequenceDataset (which requires a real h5 file) just to reuse that one rule."""
    cfg = _ShimConfig()


def export_test_sample_to_npz(split: str, sample_index: int, out_path: Path) -> Path:
    """Round-trip helper used for verification: dump one real held-out window to the exact
    upload format, so the upload path can be exercised with genuine recorded data (not a
    synthetic/mock array) and compared against the direct dataset path."""
    ds = get_dataset(split)
    idx = np.asarray(ds.windows[sample_index])
    f = ds._file()
    lo, hi = int(idx.min()), int(idx.max()) + 1
    img = f["images"][lo:hi][idx - lo]            # (T, H, W, M) raw physical units
    vm = f["valid_mask"][lo:hi][idx - lo]
    status = ds.status[idx]
    cov201 = ds.cov201[idx]
    np.savez(out_path, images=img.astype(np.float32), valid_mask=vm.astype(bool),
             channel_status=status.astype(np.int64), valid_fraction_201=cov201.astype(np.float32))
    return out_path


# ---------------------------------------------------------------------------------------------
# Inference + diagnostics extraction
# ---------------------------------------------------------------------------------------------

@dataclass
class PredictionResult:
    vmax_now_kt: float
    vmax_now_sigma_kt: Optional[float]
    vmax_plus24h_kt: Optional[float]
    vmax_plus24h_sigma_kt: Optional[float]
    ri_24h_probability: Optional[float]
    reliability_by_modality: dict
    fusion_weight_by_modality: dict
    availability_by_modality: dict
    reconstructed_by_modality: dict
    fused_ok_last_frame: bool
    raw: dict


def run_inference(model_id: str, batch: dict) -> PredictionResult:
    model, cfg = load_model(model_id)
    with torch.inference_mode():
        out = model(batch)

    y_mean, y_std = _train_split_vmax_stats()
    mu = out["mu"][0, -1].cpu().numpy()            # (n_out,) last frame, standardized
    vmax_now = float(mu[0]) * y_std + y_mean
    vmax_plus24h = float(mu[1]) * y_std + y_mean if mu.shape[0] > 1 else None

    sigma_now = sigma_24h = None
    if out["logvar"] is not None:
        logvar = out["logvar"][0, -1].cpu().numpy()
        sigma = np.exp(0.5 * logvar) * y_std
        sigma_now = float(sigma[0])
        sigma_24h = float(sigma[1]) if sigma.shape[0] > 1 else None

    ri_prob = float(torch.sigmoid(out["ri_logit"][0, -1]).item())

    keys = PRESENT_KEYS
    r_last = out["r"][0, -1].cpu().numpy()
    w_last = out["w_hat"][0, -1].cpu().numpy()
    avail_last = out["avail"][0, -1].cpu().numpy()
    recon_last = out["recon"][0, -1].cpu().numpy() if out["recon"] is not None else np.zeros(len(keys), dtype=bool)
    fused_ok_last = bool(out["fused_ok"][0, -1].item())

    return PredictionResult(
        vmax_now_kt=vmax_now,
        vmax_now_sigma_kt=sigma_now,
        vmax_plus24h_kt=vmax_plus24h,
        vmax_plus24h_sigma_kt=sigma_24h,
        ri_24h_probability=ri_prob,
        reliability_by_modality={k: float(r_last[i]) for i, k in enumerate(keys)},
        fusion_weight_by_modality={k: float(w_last[i]) for i, k in enumerate(keys)},
        availability_by_modality={k: bool(avail_last[i]) for i, k in enumerate(keys)},
        reconstructed_by_modality={k: bool(recon_last[i]) for i, k in enumerate(keys)},
        fused_ok_last_frame=fused_ok_last,
        raw={"mu": mu.tolist(), "ri_logit": float(out["ri_logit"][0, -1].item())},
    )


_vmax_stats_cache: Optional[tuple[float, float]] = None


def _train_split_vmax_stats() -> tuple[float, float]:
    global _vmax_stats_cache
    if _vmax_stats_cache is None:
        ds = get_dataset("train")
        _vmax_stats_cache = (ds.y_mean, ds.y_std)
    return _vmax_stats_cache


def run_degradation(model_id: str, batch: dict, op: str, modality: str, seed: int = 0) -> dict:
    """Apply one real degradation.degrade() operation (forced op + modality, as the patent's
    controlled-degradation stress tests already do in src/rmps/train.py) and run inference on
    both the clean and degraded copies for a side-by-side comparison."""
    from src.rmps.config import DEGRADATION_OPS
    if op not in DEGRADATION_OPS:
        raise ValueError(f"unknown degradation op {op!r}; choices: {DEGRADATION_OPS}")
    if modality not in PRESENT_KEYS:
        raise ValueError(f"unknown modality {modality!r}; choices: {PRESENT_KEYS}")

    _, cfg = load_model(model_id)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    mod_idx = PRESENT_KEYS.index(modality)
    deg_batch, info = degrade({k: v.cpu() for k, v in batch.items()}, cfg.degradation, generator,
                              force_op=op, force_modality=mod_idx)
    deg_batch = {k: v.to(DEVICE) for k, v in deg_batch.items()}

    clean_pred = run_inference(model_id, batch)
    degraded_pred = run_inference(model_id, deg_batch)
    return {
        "clean": clean_pred.__dict__,
        "degraded": degraded_pred.__dict__,
        "applied": bool(info.degraded[0].item()),
        "op": op,
        "modality": modality,
    }
