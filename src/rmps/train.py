"""Train and evaluate the RMPS model on the chronological NIO split (Phase 3).

    python -m src.rmps.train --out outputs/models/rmps/<run>            # full run (GPU)
    python -m src.rmps.train --out outputs/models/rmps/smoke --smoke    # 1 short epoch, few segments

What is patent, and what is not:
- The model (8 stages), the six-term loss, one-modality-at-a-time controlled degradation and the reliability
  pseudo-labels are the existing ``src.rmps`` modules, used unchanged through ``compute_loss``.
- Optimiser, learning rate, schedule, batch size, epoch budget, early stopping, gradient clipping and seed are NOT
  specified by Patent.pdf (plan §1.4). They are ``TrainChoices`` and are written to ``train_config.json``.

Protocol:
- Train windows come from the train split only (2003-2012). Model selection (early stopping, LR schedule) uses the
  validation split only (2013-2014). The test split (2015-2016) is evaluated once, after training, with the
  best-validation checkpoint.
- Evaluation is causal and covers every frame: each storm's frames in the split are cut into contiguous segments
  (same gap rule as the training windows), and the recurrent model runs over each whole segment from a zero state.
  The prediction for frame t uses frames <= t of that segment only.
- Metrics are in kt against the real ``vmax_kt`` / ``vmax_t_plus_24h_kt`` labels. Missing labels are skipped,
  never filled.
- The inputs are opened read-only; their size and mtime are recorded before and after the run.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.rmps.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config, to_dict
from src.rmps.dataset import NIOSequenceDataset, _abs, parse_time
from src.rmps.degradation import degrade
from src.rmps.losses import TERMS
from src.rmps.modalities import PRESENT_KEYS
from src.rmps.model import RMPSModel
from src.rmps.training import compute_loss

STRESS_OPS = ("remove", "noise", "contamination", "blur", "invert")


@dataclass
class TrainChoices:
    """Training hyper-parameters. None of these is specified by Patent.pdf (kind: choice)."""
    epochs: int = 60
    patience: int = 12
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lr_factor: float = 0.5
    lr_patience: int = 4
    grad_clip: float = 1.0
    seed: int = 20261127
    selection_metric: str = "validation MAE of vmax at t (kt), clean inputs"
    max_train_batches: int = 0   # 0 = all; the smoke test uses a small number
    max_eval_segments: int = 0   # 0 = all


# ---------------------------------------------------------------- helpers

def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_dev(b: dict, dev) -> dict:
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def file_stamp(p: Path) -> dict:
    s = p.stat()
    return {"path": str(p), "size_bytes": s.st_size, "mtime_ns": s.st_mtime_ns}


def split_segments(labels: pd.DataFrame, times: np.ndarray, split: str, max_gap_h: float) -> list[np.ndarray]:
    """Contiguous, time-ordered runs of one storm inside one split. Every frame of the split is in exactly one."""
    sel = np.flatnonzero(labels["split"].to_numpy() == split)
    df = pd.DataFrame({"i": sel, "s": labels["storm_id"].astype(str).to_numpy()[sel], "t": times[sel]})
    segs = []
    for _, g in df.sort_values(["s", "t", "i"]).groupby("s", sort=False):
        idx = g["i"].to_numpy()
        gap = np.diff(g["t"].to_numpy()).astype("timedelta64[s]").astype(float) / 3600.0
        breaks = np.flatnonzero((gap > max_gap_h) | (gap <= 0)) + 1
        segs += [s for s in np.split(idx, breaks) if len(s)]
    covered = np.sort(np.concatenate(segs)) if segs else np.array([], dtype=int)
    if not np.array_equal(covered, np.sort(sel)):
        raise RuntimeError(f"segments do not cover the {split} split exactly")
    return segs


def preload(ds_list, h5_path) -> None:
    """Read images and valid_mask once into RAM (read-only h5 open) and share them across datasets.

    The dataset indexes ``f["images"][lo:hi]``; a dict of numpy arrays supports the same slicing, so the
    per-item gzip decompression is avoided without changing the dataset module or the data file.
    """
    import h5py
    with h5py.File(h5_path, "r") as f:
        cache = {"images": f["images"][()], "valid_mask": f["valid_mask"][()]}
    for arr in cache.values():
        arr.setflags(write=False)
    for ds in ds_list:
        ds._h5 = cache


def apply_overrides(d: dict, sets: list[str]) -> dict:
    """``section.key=value`` overrides (value parsed as YAML). Recorded in train_config.json."""
    for s in sets or []:
        path, _, val = s.partition("=")
        sec, _, key = path.partition(".")
        if not key or sec not in d or key not in d[sec]:
            raise SystemExit(f"bad override {s!r}")
        d[sec][key] = yaml.safe_load(val)
    return d


def eval_dataset(cfg, split: str, labels: pd.DataFrame, limit: int = 0) -> NIOSequenceDataset:
    ds = NIOSequenceDataset(cfg, split)
    segs = split_segments(labels, ds.times, split, cfg.data.max_gap_hours)
    ds.windows = segs[:limit] if limit else segs
    return ds


def reg_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m].astype(np.float64), p[m].astype(np.float64)
    if len(y) == 0:
        return {"n": 0}
    e = p - y
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"n": int(len(y)), "mae_kt": float(np.abs(e).mean()), "rmse_kt": float(np.sqrt((e ** 2).mean())),
            "r2": float(1 - (e ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
            "bias_kt": float(e.mean()), "pearson_r": float(np.corrcoef(y, p)[0, 1]) if len(y) > 1 else float("nan")}


def interval_coverage(y, mu, sigma) -> dict:
    m = np.isfinite(y) & np.isfinite(mu) & np.isfinite(sigma)
    if m.sum() == 0:
        return {"n": 0}
    z = np.abs(y[m] - mu[m]) / sigma[m]
    return {"n": int(m.sum()), "within_1sigma": float((z <= 1).mean()), "within_2sigma": float((z <= 2).mean()),
            "gaussian_expected": {"within_1sigma": 0.683, "within_2sigma": 0.954},
            "median_sigma_kt": float(np.median(sigma[m]))}


def ri_metrics(y, prob) -> dict:
    m = np.isfinite(y) & np.isfinite(prob)
    y, prob = y[m], prob[m]
    out = {"n": int(m.sum()), "positives": int(y.sum()) if len(y) else 0}
    if len(y):
        out["brier"] = float(((prob - y) ** 2).mean())
        out["brier_climatology_train_rate"] = None
        if 0 < y.sum() < len(y):
            from sklearn.metrics import roc_auc_score
            out["roc_auc"] = float(roc_auc_score(y, prob))
        pred = prob >= 0.5
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
        out.update({"tp@0.5": tp, "fp@0.5": fp, "fn@0.5": fn,
                    "f1@0.5": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else float("nan")})
    return out


# ---------------------------------------------------------------- train / predict

def train_epoch(model, loader, opt, cfg, gen, dev, tc: TrainChoices) -> dict:
    model.train()
    sums, n = defaultdict(float), 0
    for bi, b in enumerate(loader):
        if tc.max_train_batches and bi >= tc.max_train_batches:
            break
        b = to_dev(b, dev)
        out = compute_loss(model, b, cfg, gen)
        loss = out["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at batch {bi}: { {k: float(v) for k, v in out['terms'].items()} }")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        opt.step()
        sums["loss"] += float(loss)
        for k in TERMS:
            sums[f"term_{k}"] += float(out["terms"][k])
        sums["n_reliability_labels"] += out["n_reliability_labels"]
        sums["frac_degraded"] += float(out["info"].degraded.float().mean())
        n += 1
    return {k: v / max(n, 1) for k, v in sums.items()} | {"batches": n}


@torch.no_grad()
def predict(model, ds, dev, cfg=None, force_op=None, force_modality=None, gen=None) -> tuple[pd.DataFrame, dict]:
    """Per-frame predictions over whole segments (batch size 1, causal). Optional forced degradation."""
    model.eval()
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    rows, extra = [], defaultdict(list)
    ym, ys = ds.y_mean, ds.y_std
    for b in loader:
        b = to_dev(b, dev)
        info = None
        if force_op is not None:
            b, info = degrade(b, cfg.degradation, gen, force_op, force_modality)
        o = model(b)
        idx = b["index"][0].cpu().numpy()
        mu = o["mu"][0].cpu().numpy() * ys + ym
        sig = (np.exp(0.5 * o["logvar"][0].clamp(-cfg.loss.logvar_clamp, cfg.loss.logvar_clamp).cpu().numpy()) * ys
               if o["logvar"] is not None else np.full_like(mu, np.nan))
        p_ri = torch.sigmoid(o["ri_logit"][0]).cpu().numpy()
        avail = o["avail"][0].cpu().numpy()
        r = np.where(avail, o["r"][0].cpu().numpy(), np.nan)
        w = o["w_hat"][0].cpu().numpy()
        usable = o["usable"][0].cpu().numpy()
        recon = o["recon"][0].cpu().numpy()
        r_star = (np.where(recon, o["r_star"][0].cpu().numpy(), np.nan)
                  if o["r_star"] is not None else np.full_like(r, np.nan))
        fused = o["fused_ok"][0].cpu().numpy()
        altered = (info.modality_mask(r.shape[-1])[0].cpu().numpy() if info is not None
                   else np.zeros_like(avail, dtype=bool))
        for t, i in enumerate(idx):
            row = {"row": int(i), "seg_pos": t, "seg_len": len(idx), "pred_vmax_kt": float(mu[t, 0]),
                   "sigma_vmax_kt": float(sig[t, 0]), "p_ri": float(p_ri[t]), "fused_ok": bool(fused[t])}
            for h_i, hh in enumerate(cfg.data.horizons_hours, start=1):
                row[f"pred_vmax_t_plus_{int(hh)}h_kt"] = float(mu[t, h_i])
                row[f"sigma_vmax_t_plus_{int(hh)}h_kt"] = float(sig[t, h_i])
            for m, key in enumerate(PRESENT_KEYS):
                row[f"avail_{key}"] = bool(avail[t, m])
                row[f"recon_{key}"] = bool(recon[t, m])
                row[f"r_{key}"] = float(r[t, m])
                row[f"r_star_{key}"] = float(r_star[t, m])
                row[f"w_{key}"] = float(w[t, m])
                row[f"altered_{key}"] = bool(altered[t, m])
            rows.append(row)
        if info is not None:
            extra["degraded_segments"].append(bool(info.degraded[0]))
    return pd.DataFrame(rows), dict(extra)


def attach_labels(pred: pd.DataFrame, labels: pd.DataFrame, cfg) -> pd.DataFrame:
    cols = ["row", "storm_id", "time", "region", "split", "vmax_kt", "ri_24h_ge30kt", "dv24_kt"]
    cols += [f"vmax_t_plus_{int(h)}h_kt" for h in cfg.data.horizons_hours]
    cols += [c for c in labels.columns if c.endswith("_status")]
    return labels[list(dict.fromkeys(cols))].merge(pred, on="row", how="inner").sort_values("row")


def evaluate(df: pd.DataFrame, cfg, train_mean_kt: float) -> dict:
    out = {"frames": int(len(df)), "storms": int(df["storm_id"].nunique()),
           "vmax_now": reg_metrics(df["vmax_kt"].to_numpy(), df["pred_vmax_kt"].to_numpy()),
           "vmax_now_interval": interval_coverage(df["vmax_kt"].to_numpy(), df["pred_vmax_kt"].to_numpy(),
                                                  df["sigma_vmax_kt"].to_numpy()),
           "reference_train_mean_predictor": reg_metrics(df["vmax_kt"].to_numpy(),
                                                         np.full(len(df), train_mean_kt)),
           "ri_24h": ri_metrics(df["ri_24h_ge30kt"].to_numpy(dtype=float), df["p_ri"].to_numpy())}
    for hh in cfg.data.horizons_hours:
        k = f"vmax_t_plus_{int(hh)}h_kt"
        out[f"vmax_plus_{int(hh)}h"] = reg_metrics(df[k].to_numpy(), df[f"pred_{k}"].to_numpy())
    out["by_region_vmax_now"] = {str(g): reg_metrics(d["vmax_kt"].to_numpy(), d["pred_vmax_kt"].to_numpy())
                                 for g, d in df.groupby("region")}
    out["by_first_frames"] = {
        "seg_pos_lt_7": reg_metrics(*(df.loc[df.seg_pos < 7, c].to_numpy() for c in ("vmax_kt", "pred_vmax_kt"))),
        "seg_pos_ge_7": reg_metrics(*(df.loc[df.seg_pos >= 7, c].to_numpy() for c in ("vmax_kt", "pred_vmax_kt")))}
    out["mean_reliability_clean"] = {k: float(np.nanmean(df[f"r_{k}"])) if df[f"r_{k}"].notna().any() else None
                                     for k in PRESENT_KEYS}
    out["mean_fusion_weight_clean"] = {k: float(df[f"w_{k}"].mean()) for k in PRESENT_KEYS}
    out["availability_rate"] = {k: float(df[f"avail_{k}"].mean()) for k in PRESENT_KEYS}
    out["frames_without_usable_modality"] = int((~df["fused_ok"]).sum())
    return out


def _mean_r_star_when_reconstructed(d: pd.DataFrame, key: str, alt: np.ndarray) -> float | None:
    """Mean r*_m over altered frames only.

    Bug fix (docs/EXPERIMENT_01_RELIABILITY_AUDIT.md Sec 6/8): every sibling ``mean_*_on_altered_frames``
    statistic below is already restricted to ``alt``; this one previously averaged over the whole degraded
    run instead, mixing in frames where this modality's reconstruction reliability had nothing to do with
    the forced op (e.g. a modality already unavailable before the op was applied, so ``degrade()`` skipped it).
    """
    vals = d[f"r_star_{key}"].to_numpy()
    vals = vals[alt] if alt.any() else vals[:0]
    return float(np.nanmean(vals)) if alt.any() and np.isfinite(vals).any() else None


def _validate_stress_match(d_index: pd.Index, clean_index: pd.Index, key: str, op: str) -> None:
    """Every degraded-run row must have exactly one matching clean row at the same ``row`` id (Experiment 1 Task 4)."""
    miss = d_index.difference(clean_index)
    if len(miss):
        raise RuntimeError(f"{key}/{op}: {len(miss)} degraded rows have no matching clean row (row ids "
                            f"{miss[:5].tolist()}{'...' if len(miss) > 5 else ''})")
    dup_clean = clean_index[clean_index.duplicated()]
    dup_deg = d_index[d_index.duplicated()]
    if len(dup_clean) or len(dup_deg):
        raise RuntimeError(f"{key}/{op}: duplicate row id(s) -- clean {dup_clean[:5].tolist()}, "
                            f"degraded {dup_deg[:5].tolist()}")


def _build_stress_frame(d: pd.DataFrame, clean: pd.DataFrame, key: str, op: str, alt: np.ndarray) -> pd.DataFrame:
    """One per-frame row per (modality, op): clean vs degraded prediction/error/reliability/fusion weight for
    every present modality (not only the one being stressed -- fusion can shift the others' weights too),
    plus the known ``altered_{key}`` ground truth, storm id, time and region (Experiment 1 Tasks 3/5/6)."""
    fr = pd.DataFrame(index=d.index)
    fr["modality"], fr["op"] = key, op
    fr["storm_id"], fr["time"], fr["region"], fr["vmax_kt"] = d["storm_id"], d["time"], d["region"], d["vmax_kt"]
    fr[f"altered_{key}"] = alt
    fr["pred_vmax_kt_clean"] = clean.loc[d.index, "pred_vmax_kt"]
    fr["pred_vmax_kt_degraded"] = d["pred_vmax_kt"]
    fr["abs_err_clean"] = (fr["pred_vmax_kt_clean"] - fr["vmax_kt"]).abs()
    fr["abs_err_degraded"] = (fr["pred_vmax_kt_degraded"] - fr["vmax_kt"]).abs()
    fr["delta_abs_err"] = fr["abs_err_degraded"] - fr["abs_err_clean"]
    for k2 in PRESENT_KEYS:
        for col in (f"r_{k2}", f"r_star_{k2}", f"w_{k2}"):
            in_clean, in_degraded = col in clean.columns, col in d.columns
            if in_clean and in_degraded:
                fr[f"{col}_clean"] = clean.loc[d.index, col]
                fr[f"{col}_degraded"] = d[col]
            elif in_clean != in_degraded:
                # Schema-aware handling (docs/EXPERIMENT_01_RELIABILITY_AUDIT.md Sec 6/8): a column present in
                # only one of clean/degraded is a real inconsistency between the two runs -- fail loudly rather
                # than silently dropping or fabricating a value for it.
                raise RuntimeError(
                    f"{key}/{op}: schema mismatch for column '{col}' -- present in "
                    f"{'clean' if in_clean else 'degraded'} run but not the other"
                )
            # else: missing from both runs -- this modality's columns are legitimately absent (e.g. PRESENT_KEYS
            # lists more modalities than the clean/degraded frames carry); skip without inventing a value.
    return fr.reset_index()


def stress_test(model, ds, labels, cfg, dev, seed: int, clean_df: pd.DataFrame,
                 save_frames_dir: Path | None = None) -> list[dict]:
    """Patent p14-style check: degrade one modality, all segments, and see whether r_m and w_m respond.

    ``save_frames_dir`` (Experiment 1, docs/EXPERIMENT_01_RELIABILITY_AUDIT.md) is optional and purely additive:
    when given, every (modality, op) iteration also validates clean/degraded row matching and appends a
    per-frame record, written as one combined CSV at the end. When omitted -- every existing caller, including
    the normal training run -- behaviour is identical to before except that ``mean_r_star_when_reconstructed``
    is now filtered to altered frames like its siblings (bug fix, not gated on save_frames_dir).
    """
    res = []
    clean = clean_df.set_index("row")
    base = reg_metrics(clean["vmax_kt"].to_numpy(), clean["pred_vmax_kt"].to_numpy())
    frame_rows = [] if save_frames_dir is not None else None
    for m, key in enumerate(PRESENT_KEYS):
        for op in STRESS_OPS:
            gen = torch.Generator().manual_seed(seed + 97 * m + STRESS_OPS.index(op))
            pdf, extra = predict(model, ds, dev, cfg, force_op=op, force_modality=m, gen=gen)
            d = attach_labels(pdf, labels, cfg).set_index("row")
            alt = d[f"altered_{key}"].to_numpy()
            c_r = clean.loc[d.index, f"r_{key}"].to_numpy()
            met = reg_metrics(d["vmax_kt"].to_numpy(), d["pred_vmax_kt"].to_numpy())
            res.append({
                "modality": key, "op": op,
                "segments_degraded": int(sum(extra.get("degraded_segments", []))), "segments": len(ds.windows),
                "frames_altered": int(alt.sum()),
                "mae_kt": met.get("mae_kt"), "delta_mae_kt_vs_clean": met.get("mae_kt", np.nan) - base["mae_kt"],
                "rmse_kt": met.get("rmse_kt"), "r2": met.get("r2"),
                "mean_r_clean_on_altered_frames": float(np.nanmean(c_r[alt])) if alt.any() else None,
                "mean_r_degraded_on_altered_frames": (float(np.nanmean(d[f"r_{key}"].to_numpy()[alt]))
                                                      if alt.any() and np.isfinite(d[f"r_{key}"].to_numpy()[alt]).any()
                                                      else None),
                "mean_r_star_when_reconstructed": _mean_r_star_when_reconstructed(d, key, alt),
                "mean_w_clean_on_altered_frames": float(clean.loc[d.index, f"w_{key}"].to_numpy()[alt].mean())
                if alt.any() else None,
                "mean_w_degraded_on_altered_frames": float(d[f"w_{key}"].to_numpy()[alt].mean()) if alt.any() else None,
            })
            print(f"  stress {key:>4} {op:<13} MAE {met.get('mae_kt', float('nan')):6.2f} kt  "
                  f"r {res[-1]['mean_r_clean_on_altered_frames']} -> {res[-1]['mean_r_degraded_on_altered_frames']}",
                  flush=True)
            if frame_rows is not None:
                _validate_stress_match(d.index, clean.index, key, op)
                frame_rows.append(_build_stress_frame(d, clean, key, op, alt))
    if frame_rows is not None:
        save_frames_dir.mkdir(parents=True, exist_ok=True)
        combined = pd.concat(frame_rows, ignore_index=True)
        combined.to_csv(save_frames_dir / "per_frame_stress_audit.csv", index=False)
        print(f"  wrote {len(combined)} per-frame stress rows to "
              f"{save_frames_dir / 'per_frame_stress_audit.csv'}", flush=True)
    return res


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(jsonable(obj), indent=2), encoding="utf-8")


# ---------------------------------------------------------------- main

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--force", action="store_true", help="replace an existing output directory")
    ap.add_argument("--resume", action="store_true",
                     help="continue training in an existing --out dir from its best.pt + history.json; "
                          "never deletes existing files. Optimizer/scheduler state is not in the checkpoint, "
                          "so AdamW/ReduceLROnPlateau are reinitialized fresh at --lr.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-stress", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="config override, e.g. loss.lambda_latent=0.1")
    ap.add_argument("--no-test", action="store_true", help="diagnostic runs: do not touch the test split")
    for f, typ in (("epochs", int), ("patience", int), ("batch_size", int), ("lr", float), ("seed", int),
                   ("max_train_batches", int), ("max_eval_segments", int)):
        ap.add_argument(f"--{f.replace('_', '-')}", type=typ, default=None)
    a = ap.parse_args(argv)

    tc = TrainChoices()
    if a.smoke:
        tc.epochs, tc.max_train_batches, tc.max_eval_segments, tc.batch_size = 2, 4, 6, 4
    for f in ("epochs", "patience", "batch_size", "lr", "seed", "max_train_batches", "max_eval_segments"):
        if getattr(a, f) is not None:
            setattr(tc, f, getattr(a, f))

    out = a.out if a.out.is_absolute() else PROJECT_ROOT / a.out
    resuming = bool(a.resume)
    if resuming:
        if not (out / "best.pt").exists():
            raise SystemExit(f"--resume given but {out} has no best.pt to resume from")
    elif out.exists() and any(out.iterdir()):
        if not a.force:
            raise SystemExit(f"{out} exists and is not empty; pass --force to replace it")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available (check CUDA_VISIBLE_DEVICES for this process)")
    dev = torch.device(a.device)
    from src.rmps.config import from_dict
    # Resuming re-loads the exact config this run dir was created with, so the architecture/data settings
    # cannot silently drift between the interrupted run and the resumed one.
    cfg = from_dict(apply_overrides(to_dict(load_config(out / "rmps_config.yaml" if resuming else a.config)), a.set))
    seed_all(tc.seed)

    inputs = [_abs(cfg.data.h5_path), _abs(cfg.data.labels_csv), _abs(cfg.data.prep_report)]
    stamps_before = [file_stamp(p) for p in inputs]
    labels = pd.read_csv(_abs(cfg.data.labels_csv))

    train_ds = NIOSequenceDataset(cfg, "train")
    val_ds = eval_dataset(cfg, "validation", labels, tc.max_eval_segments)
    test_ds = eval_dataset(cfg, "test", labels, tc.max_eval_segments)
    preload([train_ds, val_ds, test_ds], inputs[0])
    data_summary = {"train_windows": train_ds.summary(), "validation_segments": len(val_ds.windows),
                    "test_segments": len(test_ds.windows),
                    "validation_frames_evaluated": int(sum(len(w) for w in val_ds.windows)),
                    "test_frames_evaluated": int(sum(len(w) for w in test_ds.windows))}
    print(json.dumps(data_summary, indent=1), flush=True)

    model = RMPSModel(cfg.model, n_horizons=len(cfg.data.horizons_hours)).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    if resuming:
        resumed_ckpt = torch.load(out / "best.pt", map_location=dev, weights_only=False)
        model.load_state_dict(resumed_ckpt["model"])
        print(f"resumed weights from {out / 'best.pt'}: checkpoint epoch {resumed_ckpt['epoch']}, "
              f"val MAE {resumed_ckpt['val_mae_vmax_now_kt']:.3f} kt. optimizer/scheduler state was not saved "
              "in that checkpoint, so AdamW/ReduceLROnPlateau are reinitialized fresh.", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=tc.lr_factor, patience=tc.lr_patience)
    loader_gen = torch.Generator().manual_seed(tc.seed)
    deg_gen = torch.Generator().manual_seed(tc.seed + 1)
    train_loader = DataLoader(train_ds, batch_size=tc.batch_size, shuffle=True, num_workers=0, drop_last=False,
                              generator=loader_gen, pin_memory=dev.type == "cuda")

    history, best, best_epoch, bad, start_epoch = [], math.inf, -1, 0, 1
    if resuming and (out / "history.json").exists():
        history = json.loads((out / "history.json").read_text(encoding="utf-8"))
        if history:
            start_epoch = history[-1]["epoch"] + 1
            best_rows = [h for h in history if h.get("best")]
            if best_rows:
                best_row = min(best_rows, key=lambda h: h["val_mae_now_kt"])
                best, best_epoch = best_row["val_mae_now_kt"], best_row["epoch"]
            bad = history[-1]["epoch"] - best_epoch
    if resuming and start_epoch > tc.epochs:
        print(f"nothing to do: resumed at epoch {start_epoch} but --epochs={tc.epochs}; re-evaluating only",
              flush=True)

    if resuming:
        existing_cfg = json.loads((out / "train_config.json").read_text(encoding="utf-8"))
        existing_cfg.setdefault("resume_events", []).append({
            "resumed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "resumed_from_epoch": start_epoch - 1,
            "train_choices": asdict(tc), "device": str(dev),
            "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None, "torch": torch.__version__,
            "inputs_before_resume": stamps_before,
            "note": "optimizer/scheduler state not available in original checkpoint; AdamW/ReduceLROnPlateau "
                    "reinitialized fresh at this train_choices.lr",
        })
        dump(out / "train_config.json", existing_cfg)
    else:
        run_cfg = {"rmps_config": to_dict(cfg), "train_choices": asdict(tc), "device": str(dev),
                   "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
                   "torch": torch.__version__, "n_parameters": n_params, "data": data_summary,
                   "config_file": str(a.config), "overrides": a.set, "smoke": a.smoke, "no_test": a.no_test,
                   "inputs_before": stamps_before, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        dump(out / "train_config.json", run_cfg)
        (out / "rmps_config.yaml").write_text(yaml.safe_dump(to_dict(cfg), sort_keys=False), encoding="utf-8")

    t0 = time.time()
    for ep in range(start_epoch, tc.epochs + 1):
        te = time.time()
        tr = train_epoch(model, train_loader, opt, cfg, deg_gen, dev, tc)
        vp, _ = predict(model, val_ds, dev, cfg)
        vdf = attach_labels(vp, labels, cfg)
        vm = reg_metrics(vdf["vmax_kt"].to_numpy(), vdf["pred_vmax_kt"].to_numpy())
        k24 = f"vmax_t_plus_{int(cfg.data.horizons_hours[0])}h_kt"
        v24 = reg_metrics(vdf[k24].to_numpy(), vdf[f"pred_{k24}"].to_numpy())
        metric = vm["mae_kt"]
        sched.step(metric)
        improved = metric < best - 1e-6
        if improved:
            best, best_epoch, bad = metric, ep, 0
            torch.save({"model": model.state_dict(), "epoch": ep, "val_mae_vmax_now_kt": metric,
                        "rmps_config": to_dict(cfg), "train_choices": asdict(tc),
                        "y_mean_kt": train_ds.y_mean, "y_std_kt": train_ds.y_std,
                        "n_horizons": len(cfg.data.horizons_hours)}, out / "best.pt")
        else:
            bad += 1
        rec = {"epoch": ep, **{f"train_{k}": v for k, v in tr.items()},
               "val_mae_now_kt": vm["mae_kt"], "val_rmse_now_kt": vm["rmse_kt"], "val_r2_now": vm["r2"],
               "val_mae_24h_kt": v24.get("mae_kt"), "val_rmse_24h_kt": v24.get("rmse_kt"), "val_r2_24h": v24.get("r2"),
               "lr": opt.param_groups[0]["lr"], "best": improved, "epoch_seconds": time.time() - te}
        history.append(rec)
        dump(out / "history.json", history)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(f"ep {ep:3d}  loss {tr['loss']:.4f}  val MAE {vm['mae_kt']:.2f} RMSE {vm['rmse_kt']:.2f} "
              f"R2 {vm['r2']:.3f} | +24h MAE {v24.get('mae_kt', float('nan')):.2f}  lr {rec['lr']:.1e}  "
              f"{'*' if improved else ' '} {rec['epoch_seconds']:.0f}s", flush=True)
        if bad >= tc.patience:
            print(f"early stop: no validation improvement for {tc.patience} epochs", flush=True)
            break

    ck = torch.load(out / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    results = {"best_epoch": best_epoch, "epochs_run": len(history), "train_seconds": time.time() - t0}
    evals = (("validation", val_ds),) if a.no_test else (("validation", val_ds), ("test", test_ds))
    for name, ds in evals:
        p, _ = predict(model, ds, dev, cfg)
        df = attach_labels(p, labels, cfg)
        df.to_csv(out / f"predictions_{name}.csv", index=False)
        results[name] = evaluate(df, cfg, train_ds.y_mean)
        if name == "test" and not a.no_stress:
            results["test_stress"] = stress_test(model, ds, labels, cfg, dev, tc.seed + 1000, df)
    stamps_after = [file_stamp(p) for p in inputs]
    results["inputs_unchanged"] = stamps_before == stamps_after
    results["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    dump(out / "metrics.json", results)
    t = results["validation" if a.no_test else "test"]["vmax_now"]
    print(f"{'VAL' if a.no_test else 'TEST'} vmax(t): MAE {t['mae_kt']:.2f} kt  RMSE {t['rmse_kt']:.2f} kt  R2 {t['r2']:.3f}  (n={t['n']})")
    print(f"inputs unchanged: {results['inputs_unchanged']}; outputs in {out}")


if __name__ == "__main__":
    main()
