"""Read-only NIO TCIR sequences for the RMPS model.

Inputs (never modified; the h5 is opened with mode "r"):
- ``nio_tcir_128.h5``: images (N,128,128,4), valid_mask, channel_status (N,4), valid_fraction_201 (N,4),
  storm_id, time;
- ``nio_tcir_labels.csv``: one row per h5 frame (``row`` == h5 index), labels and the chronological split;
- the preparation report: train-split-only channel mean/std.

Rules:
- Modality axis = the four channels, in file order (IR1, WV, VIS, PMW). No SST or environmental tensor is produced.
- Channel status 2 -> modality unavailable in that frame. Status 3 (constant) follows ``constant_channel_policy``.
  Pixel validity = valid_mask & finite. Invalid pixels are zeroed in ``x`` and flagged False in ``valid``.
- Sequences stay inside one storm and one split, are time-ordered, and never span a gap > ``max_gap_hours``.
  Frames not covered by any full-length window are reported in ``uncovered_frames``, never dropped silently.
- Targets come only from real labels. A missing label stays NaN and is masked in the losses.
  Horizon h needs the CSV column ``vmax_t_plus_{h}h_kt``. RI uses ``ri_24h_ge30kt`` (24 h, 30 kt), or
  ``dv24_kt >= threshold`` for another 24 h threshold. Any other window is refused.
- ``use_age=True`` is refused: the data has one timestamp per frame and no per-modality observation age.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.rmps.config import PROJECT_ROOT, RMPSConfig
from src.rmps.modalities import N_MODALITIES, check_modality_axis

UNAVAILABLE, CONSTANT = 2, 3
STATS_KEY = "train_split_normalisation_statistics_tcir_units"


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def parse_time(s) -> datetime:
    s = s.decode() if isinstance(s, bytes) else str(s)
    return datetime.strptime(s, "%Y%m%d%H")


def channel_stats(report_path) -> tuple[np.ndarray, np.ndarray]:
    with open(report_path, encoding="utf-8") as fh:
        st = json.load(fh)[STATS_KEY]
    mean = np.array([float(st[str(i)]["mean"]) for i in range(N_MODALITIES)], dtype=np.float32)
    std = np.array([float(st[str(i)]["std"]) for i in range(N_MODALITIES)], dtype=np.float32)
    if not (np.all(np.isfinite(mean)) and np.all(std > 0)):
        raise ValueError("invalid channel statistics in the preparation report")
    return mean, std


def build_windows(storm, times, split, seq_len: int, stride: int, max_gap_h: float):
    """Index windows of ``seq_len`` consecutive frames of one storm and split, with no gap > max_gap_h."""
    df = pd.DataFrame({"i": np.arange(len(storm)), "s": storm, "t": times, "p": split})
    windows, covered = [], np.zeros(len(storm), dtype=bool)
    for _, g in df.sort_values(["s", "p", "t", "i"]).groupby(["s", "p"], sort=False):
        idx = g["i"].to_numpy()
        gap = np.diff(g["t"].to_numpy()).astype("timedelta64[s]").astype(float) / 3600.0
        breaks = np.flatnonzero((gap > max_gap_h) | (gap <= 0)) + 1
        for seg in np.split(idx, breaks):
            for s0 in range(0, len(seg) - seq_len + 1, stride):
                w = seg[s0:s0 + seq_len]
                windows.append(w)
                covered[w] = True
    return windows, np.flatnonzero(~covered)


class NIOSequenceDataset(Dataset):
    def __init__(self, cfg: RMPSConfig, split: str, h5_path=None, labels_csv=None, prep_report=None):
        if cfg.model.use_age:
            raise ValueError("use_age=True: the NIO data has no per-modality observation age a_m (data limitation)")
        d = cfg.data
        self.cfg, self.split = cfg, split
        self.h5_path = _abs(h5_path or d.h5_path)
        labels = pd.read_csv(_abs(labels_csv or d.labels_csv))
        self.mean, self.std = channel_stats(_abs(prep_report or d.prep_report))
        with h5py.File(self.h5_path, "r") as f:
            n, h, w, c = f["images"].shape
            check_modality_axis(c)
            self.status = f["channel_status"][()].astype(np.int64)
            self.cov201 = f["valid_fraction_201"][()].astype(np.float32)
            storm = np.array([s.decode() for s in f["storm_id"][()]])
            tstr = f["time"][()]
        if len(labels) != n or not np.array_equal(labels["row"].to_numpy(), np.arange(n)):
            raise ValueError("labels CSV rows are not aligned with the h5 frames")
        if not (np.array_equal(labels["storm_id"].astype(str).to_numpy(), storm)
                and np.array_equal(labels["time"].astype(str).to_numpy(),
                                   np.array([t.decode() for t in tstr]))):
            raise ValueError("labels CSV storm_id/time do not match the h5")
        if split not in set(labels["split"]):
            raise ValueError(f"unknown split {split!r}")
        times = np.array([parse_time(t) for t in tstr], dtype="datetime64[s]")
        self.times = times
        self.y_raw = self._targets(labels)
        self.ri = self._ri(labels)
        tr = labels["split"].to_numpy() == "train"
        vm = labels["vmax_kt"].to_numpy(dtype=np.float64)[tr]
        self.y_mean, self.y_std = float(np.nanmean(vm)), float(np.nanstd(vm))
        sel = labels["split"].to_numpy() == split
        all_w, uncovered = build_windows(storm, times, labels["split"].to_numpy(), d.seq_len, d.stride,
                                         d.max_gap_hours)
        self.windows = [w for w in all_w if sel[w[0]]]
        self.uncovered_frames = np.array([i for i in uncovered if sel[i]], dtype=np.int64)
        self.n_frames_in_split = int(sel.sum())
        self._h5 = None

    def _targets(self, labels) -> np.ndarray:
        cols = ["vmax_kt"]
        for hh in self.cfg.data.horizons_hours:
            col = f"vmax_t_plus_{int(hh)}h_kt"
            if float(hh) != int(hh) or col not in labels:
                raise ValueError(f"horizon {hh} h: no real label column {col!r} in the labels CSV")
            cols.append(col)
        return labels[cols].to_numpy(dtype=np.float32)

    def _ri(self, labels) -> np.ndarray:
        d = self.cfg.data
        if d.ri_window_hours != 24.0:
            raise ValueError(f"RI window {d.ri_window_hours} h: only 24 h labels exist in the labels CSV")
        if d.ri_threshold_kt == 30.0:
            return labels["ri_24h_ge30kt"].to_numpy(dtype=np.float32)
        dv = labels["dv24_kt"].to_numpy(dtype=np.float32)
        return np.where(np.isfinite(dv), (dv >= d.ri_threshold_kt).astype(np.float32), np.nan).astype(np.float32)

    def __len__(self) -> int:
        return len(self.windows)

    def _file(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def __getstate__(self):
        s = dict(self.__dict__)
        s["_h5"] = None
        return s

    def frame_avail(self, status: np.ndarray, valid_any: np.ndarray) -> np.ndarray:
        bad = status == UNAVAILABLE
        if self.cfg.data.constant_channel_policy == "unavailable":
            bad = bad | (status == CONSTANT)
        return ~bad & valid_any

    def __getitem__(self, k: int) -> dict:
        idx = np.asarray(self.windows[k])
        f = self._file()
        lo, hi = int(idx.min()), int(idx.max()) + 1
        img = f["images"][lo:hi][idx - lo]          # (T, H, W, M)
        vm = f["valid_mask"][lo:hi][idx - lo]
        img = np.moveaxis(img, -1, 1)               # (T, M, H, W)
        vm = np.moveaxis(vm, -1, 1) & np.isfinite(img)
        status = self.status[idx]
        avail = self.frame_avail(status, vm.any((-2, -1)))
        vm = vm & avail[..., None, None]
        x = (img - self.mean[None, :, None, None]) / self.std[None, :, None, None]
        x = np.where(vm, x, 0.0).astype(np.float32)
        t = self.times[idx]
        dt = np.concatenate([[0.0], np.diff(t).astype("timedelta64[s]").astype(float) / 3600.0]).astype(np.float32)
        y = (self.y_raw[idx] - self.y_mean) / self.y_std
        return {"x": torch.from_numpy(x), "valid": torch.from_numpy(vm), "status": torch.from_numpy(status),
                "cov201": torch.from_numpy(self.cov201[idx]), "avail": torch.from_numpy(avail),
                "dt": torch.from_numpy(dt), "y": torch.from_numpy(y.astype(np.float32)),
                "ri": torch.from_numpy(self.ri[idx]), "index": torch.from_numpy(idx)}

    def summary(self) -> dict:
        return {"split": self.split, "windows": len(self.windows), "frames_in_split": self.n_frames_in_split,
                "frames_not_in_any_window": int(len(self.uncovered_frames)),
                "seq_len": self.cfg.data.seq_len, "vmax_mean_kt": self.y_mean, "vmax_std_kt": self.y_std}
