"""Read-only inspection of the TCIR companion file ``TCIR-CPAC_IO_SH.h5``.

Scope (approved 2026-11-26, option 1):
* HDF5 structure, label (``info``) schema, basins, storm IDs, years, image
  dimensions, channel statistics, missing / corrupted frames;
* North Indian Ocean verification of the ``IO`` subset against IBTrACS NI and
  the IMD best track (same timestamp, nearest fix within 100 km), separated into
  Arabian Sea, Bay of Bengal and other regions using the IBTrACS sub-basin;
* channel comparison with the existing deduplicated local dataset.

Rules followed:
* every input is opened read-only; size, mtime and sha256 are recorded before
  and after the run;
* nothing is resized, normalised, merged, removed, imputed or reordered. The
  central 128 x 128 window of the 201 x 201 grid is used only as an analysis
  window for statistics (index slicing, no resampling) and is never written;
* the pandas ``info`` table is decoded without PyTables. Its string block is a
  pickled numpy object array and is decoded with the project's numpy-only
  unpickler, never with an unrestricted ``pickle.load``;
* channel identities are not assumed. The order documented by the TCIR README
  (IR1, WV, VIS, PMW) is recorded as documentation, and every comparison is
  reported as evidence only;
* unmatched fields are left empty; no ID, time or label is created.

Outputs (``outputs/inspection``; refuses to overwrite unless ``--force``):
    tcir_io_summary.json, tcir_io_storms.csv, tcir_io_channel_statistics.csv,
    tcir_io_frame_matches.csv
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np
import pandas as pd

from src.inspect_cyclone_h5 import _NumpyOnlyUnpickler, file_state, load_object_npy, sha256
from src.preprocessing import nio_coverage_audit as nca
from src.preprocessing import validate_labels as vl

ROOT = vl.PROJECT_ROOT
TCIR_DIR = ROOT / "data" / "external" / "tcir_io"
TCIR_H5 = TCIR_DIR / "extracted" / "TCIR-CPAC_IO_SH.h5"
TCIR_ARCHIVE = TCIR_DIR / "archive" / "TCIR-CPAC_IO_SH.h5.tar.gz"
NIO_STORMS = vl.REPORT_DIR / nca.STORMS_CSV

SUMMARY_NAME = "tcir_io_summary.json"
STORMS_NAME = "tcir_io_storms.csv"
CHANNELS_NAME = "tcir_io_channel_statistics.csv"
FRAMES_NAME = "tcir_io_frame_matches.csv"

DOCUMENTED_CHANNEL_ORDER = ("IR1", "WV", "VIS", "PMW")  # TCIR README; documentation, not verified
STATUS_OK, STATUS_PARTIAL, STATUS_UNAVAILABLE = 0, 1, 2
IO_CODE = "IO"
LOCAL_WIND_COL = 5  # wind column of the local labels (matched to IBTrACS USA_WIND in the NIO audit)
BATCH = 256
QUANTILES = np.arange(1, 100)
REPORT_QUANTILES = (1, 5, 25, 50, 75, 95, 99)
ID_RE = re.compile(r"^(\d{4})(\d{2})([A-Z])$")
NOTABLE = (("GONU", 2007), ("CHAPALA", 2015), ("PHAILIN", 2013), ("SIDR", 2007),
           ("NILOFAR", 2014), ("GIRI", 2010), ("MALA", 2006), ("HUDHUD", 2014),
           ("MEGH", 2015), ("NARGIS", 2008), ("PHET", 2010))
REGIONS = {"AS": "Arabian Sea", "BB": "Bay of Bengal"}


# --------------------------------------------------------------------------- info table
def read_info(f: h5py.File, group: str = "info") -> pd.DataFrame:
    """Decode a pandas 'fixed' HDF5 frame with h5py only, columns in axis0 order."""
    g = f[group]
    cols = [c.decode() for c in g["axis0"][()]]
    index = g["axis1"][()]
    n = len(index)
    data: dict[str, np.ndarray] = {}
    k = 0
    while f"block{k}_items" in g:
        items = [c.decode() for c in g[f"block{k}_items"][()]]
        ds = g[f"block{k}_values"]
        if ds.dtype == object:  # PyTables VLARRAY with one pickled ndarray
            raw = bytes(np.asarray(ds[0], dtype=np.uint8))
            vals = np.asarray(_NumpyOnlyUnpickler(io.BytesIO(raw)).load())
        else:
            vals = ds[()]
        if vals.shape != (n, len(items)):
            raise ValueError(f"block{k}: shape {vals.shape} does not match ({n}, {len(items)})")
        for j, c in enumerate(items):
            data[c] = vals[:, j]
        k += 1
    missing = [c for c in cols if c not in data]
    if missing:
        raise ValueError(f"columns without a data block: {missing}")
    df = pd.DataFrame({c: data[c] for c in cols}, index=index)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str)
    return df


def expected_atcf(tcir_id: str) -> str:
    """JTWC ATCF form of a TCIR ID such as 200501I -> IO012005 (used only as a cross-check)."""
    m = ID_RE.match(tcir_id)
    return f"IO{m.group(2)}{m.group(1)}" if m and m.group(3) == "I" else ""


def lon180(x) -> np.ndarray:
    return ((np.asarray(x, dtype=float) + 180.0) % 360.0) - 180.0


# --------------------------------------------------------------------------- image scan
def centre_window(h: int, size: int = 128) -> slice:
    if h <= size:
        return slice(0, h)
    s = (h - size) // 2
    return slice(s, s + size)


def core_window(h: int, size: int = 21) -> slice:
    s = max(0, (h - size) // 2)
    return slice(s, min(h, s + size))


class ChannelAccumulator:
    def __init__(self) -> None:
        self.n_frames = 0
        self.n_px = self.n_finite = self.n_nan = self.n_posinf = self.n_neginf = 0
        self.n_zero = self.n_integer = self.n_negative = 0
        self.sum = self.sumsq = 0.0
        self.min, self.max = np.inf, -np.inf
        self.samples: list[np.ndarray] = []

    def add(self, block: np.ndarray, sample: np.ndarray) -> None:
        self.n_frames += block.shape[0]
        self.n_px += block.size
        self.n_nan += int(np.isnan(block).sum())
        self.n_posinf += int(np.isposinf(block).sum())
        self.n_neginf += int(np.isneginf(block).sum())
        v = block[np.isfinite(block)].astype(np.float64)
        if v.size:
            self.n_finite += v.size
            self.sum += float(v.sum())
            self.sumsq += float(np.square(v).sum())
            self.min = min(self.min, float(v.min()))
            self.max = max(self.max, float(v.max()))
            self.n_zero += int((v == 0).sum())
            self.n_integer += int((v == np.round(v)).sum())
            self.n_negative += int((v < 0).sum())
        s = sample[np.isfinite(sample)]
        if s.size:
            self.samples.append(s.astype(np.float32))

    @staticmethod
    def merge(accs: list["ChannelAccumulator"]) -> "ChannelAccumulator":
        out = ChannelAccumulator()
        for a in accs:
            for k in ("n_frames", "n_px", "n_finite", "n_nan", "n_posinf", "n_neginf",
                      "n_zero", "n_integer", "n_negative", "sum", "sumsq"):
                setattr(out, k, getattr(out, k) + getattr(a, k))
            out.min, out.max = min(out.min, a.min), max(out.max, a.max)
            out.samples.extend(a.samples)
        return out

    def quantiles(self, qs) -> np.ndarray:
        if not self.samples:
            return np.full(len(qs), np.nan)
        return np.percentile(np.concatenate(self.samples), qs)

    def row(self) -> dict[str, Any]:
        n = self.n_finite
        mean = self.sum / n if n else np.nan
        std = float(np.sqrt(max(self.sumsq / n - mean ** 2, 0.0))) if n else np.nan
        q = self.quantiles(REPORT_QUANTILES)
        r = {"n_frames": self.n_frames, "n_pixels": self.n_px, "n_finite": n, "n_nan": self.n_nan,
             "n_posinf": self.n_posinf, "n_neginf": self.n_neginf,
             "min": self.min if n else np.nan, "max": self.max if n else np.nan,
             "mean": mean, "std": std,
             "zero_fraction": self.n_zero / n if n else np.nan,
             "integer_fraction": self.n_integer / n if n else np.nan,
             "negative_fraction": self.n_negative / n if n else np.nan}
        r.update({f"p{p:02d}_sampled": float(v) for p, v in zip(REPORT_QUANTILES, q)})
        return r


def scan(ds: h5py.Dataset, groups, windows: dict[str, tuple[slice, slice]], *,
         batch: int = BATCH, stride: int = 12,
         progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    """One pass over an (N, H, W, C) dataset. Reads only; returns per-frame and per-group stats."""
    n, h, w, c = ds.shape
    core = core_window(h)
    groups = np.asarray(groups).astype(str)
    status = np.zeros((n, c), np.int8)
    nonfinite = np.zeros((n, c), np.int64)
    constant = np.zeros((n, c), bool)
    core_mean = np.full((n, c), np.nan)
    frame_mean = np.full((n, c), np.nan)
    acc: dict[tuple[str, str, int], ChannelAccumulator] = {}
    for s in range(0, n, batch):
        e = min(n, s + batch)
        X = ds[s:e]
        fin = np.isfinite(X)
        nf = (~fin).sum(axis=(1, 2))
        nonfinite[s:e] = nf
        status[s:e] = np.where(nf == 0, STATUS_OK, np.where(nf == h * w, STATUS_UNAVAILABLE, STATUS_PARTIAL))
        Xn = np.where(fin, X, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            frame_mean[s:e] = np.nanmean(Xn, axis=(1, 2))
            core_mean[s:e] = np.nanmean(Xn[:, core, core, :], axis=(1, 2))
            mx, mn = np.nanmax(Xn, axis=(1, 2)), np.nanmin(Xn, axis=(1, 2))
        constant[s:e] = (status[s:e] != STATUS_UNAVAILABLE) & (mx == mn)
        del Xn, fin
        g = groups[s:e]
        for name in np.unique(g):
            Xg = X[g == name]
            for wname, (rs, cs) in windows.items():
                Xw = Xg[:, rs, cs, :]
                for ch in range(c):
                    acc.setdefault((str(name), wname, ch), ChannelAccumulator()).add(
                        Xw[..., ch], Xw[:, ::stride, ::stride, ch])
        if progress:
            progress(e, n)
    for wname in windows:
        for ch in range(c):
            parts = [a for (g_, w_, c_), a in acc.items() if w_ == wname and c_ == ch]
            acc[("ALL", wname, ch)] = ChannelAccumulator.merge(parts)
    return {"shape": [n, h, w, c], "status": status, "nonfinite": nonfinite, "constant": constant,
            "core_mean": core_mean, "frame_mean": frame_mean, "acc": acc, "groups": groups}


def _spearman(a, b) -> float | None:
    a, b = pd.Series(a, dtype=float), pd.Series(b, dtype=float)
    ok = a.notna() & b.notna()
    if ok.sum() < 3:
        return None
    return float(a[ok].rank().corr(b[ok].rank()))


def behaviour(sc: dict[str, Any], vmax, lst) -> dict[str, Any]:
    """Physical signatures per group: core-vs-intensity rank correlation, day/night means."""
    vmax, lst = np.asarray(vmax, float), np.asarray(lst, float)
    status, groups = sc["status"], sc["groups"]
    out = {}
    for name in ["ALL", *sorted(set(groups))]:
        m = np.ones(len(groups), bool) if name == "ALL" else groups == name
        per = {}
        for ch in range(status.shape[1]):
            ok = m & (status[:, ch] == STATUS_OK)
            day = ok & (lst >= 9) & (lst <= 15)
            night = ok & ((lst <= 3) | (lst >= 21))
            per[ch] = {"frames_ok": int(ok.sum()),
                       "spearman_core_mean_vs_wind": _spearman(sc["core_mean"][ok, ch], vmax[ok]),
                       "frame_mean_day": float(np.mean(sc["frame_mean"][day, ch])) if day.any() else None,
                       "frame_mean_night": float(np.mean(sc["frame_mean"][night, ch])) if night.any() else None,
                       "n_day": int(day.sum()), "n_night": int(night.sum()),
                       "frames_partial": int((m & (status[:, ch] == STATUS_PARTIAL)).sum()),
                       "frames_unavailable": int((m & (status[:, ch] == STATUS_UNAVAILABLE)).sum()),
                       "frames_constant": int((m & sc["constant"][:, ch]).sum())}
            # Night-time partial/unavailable shares show whether a channel depends on daylight.
            all_day = m & (lst >= 9) & (lst <= 15)
            all_night = m & ((lst <= 3) | (lst >= 21))
            per[ch]["share_not_ok_day"] = float((status[all_day, ch] != STATUS_OK).mean()) if all_day.any() else None
            per[ch]["share_not_ok_night"] = float((status[all_night, ch] != STATUS_OK).mean()) if all_night.any() else None
        allok = m & (status == STATUS_OK).all(axis=1)
        corr = np.corrcoef(sc["frame_mean"][allok].T).tolist() if allok.sum() > 2 else None
        out[name] = {"frames": int(m.sum()), "frames_all_channels_ok": int(allok.sum()),
                     "channels": per, "frame_mean_correlation": corr}
    return out


def quantile_comparison(local: dict[int, ChannelAccumulator],
                        tcir: dict[int, ChannelAccumulator]) -> dict[str, Any]:
    """Shape agreement between local channel i and TCIR channel j value distributions.

    Fits local_quantile = a + b * tcir_quantile over percentiles 1..99. The files hold
    different basins, so this is indirect evidence only.
    """
    Lq = {i: a.quantiles(QUANTILES) for i, a in local.items()}
    Tq = {j: a.quantiles(QUANTILES) for j, a in tcir.items()}
    r2, fits = [], {}
    for i in sorted(Lq):
        row = []
        for j in sorted(Tq):
            x, y = Tq[j], Lq[i]
            if np.nanstd(x) == 0 or np.nanstd(y) == 0 or np.isnan(x).any() or np.isnan(y).any():
                row.append(None)
                continue
            b, a = np.polyfit(x, y, 1)
            row.append(float(np.corrcoef(x, y)[0, 1] ** 2))
            fits[f"{i}<-{j}"] = {"slope": float(b), "intercept": float(a),
                                 "tcir_value_at_local_0": float(-a / b) if b else None,
                                 "tcir_value_at_local_255": float((255 - a) / b) if b else None}
        r2.append(row)
    best = {i: (int(np.nanargmax([v if v is not None else np.nan for v in r2[k]]))
                if any(v is not None for v in r2[k]) else None)
            for k, i in enumerate(sorted(Lq))}
    return {"r2_local_i_vs_tcir_j": r2, "best_tcir_channel_for_local": best, "linear_fits": fits,
            "local_quantiles": {i: q.tolist() for i, q in Lq.items()},
            "tcir_quantiles": {j: q.tolist() for j, q in Tq.items()}}


# --------------------------------------------------------------------------- track matching
def match_tracks(info: pd.DataFrame, ibt: pd.DataFrame, imd: pd.DataFrame | None,
                 max_km: float = nca.MATCH_KM) -> pd.DataFrame:
    """Per-frame IBTrACS / IMD matches (same timestamp, nearest fix within max_km)."""
    times = pd.to_datetime(info["time"], format=vl.TIME_FORMAT)
    lat = info["lat"].to_numpy(float)
    lon = lon180(info["lon"])
    ib = nca.nearest_same_time(times, lat, lon, ibt, "time", "LAT", "LON", max_km)
    im = (nca.nearest_same_time(times, lat, lon, imd, "timestamp", "latitude", "longitude", max_km)
          if imd is not None else [None] * len(info))
    rows = []
    for k, (row_index, r) in enumerate(info.iterrows()):
        out = {"tcir_row": int(row_index), "data_set": r["data_set"], "tcir_id": r["ID"], "time": r["time"],
               "lon": float(r["lon"]), "lat": float(r["lat"]), "Vmax": float(r["Vmax"]),
               "R35_4qAVG": float(r["R35_4qAVG"]), "MSLP": float(r["MSLP"])}
        if ib[k] is not None:
            q = ibt.loc[ib[k][0]]
            sub = str(q["SUBBASIN"])
            out.update(ibtracs_sid=q["SID"], ibtracs_name=q["NAME"], ibtracs_basin=q["BASIN"],
                       ibtracs_subbasin=sub, ibtracs_km=round(ib[k][1], 1),
                       ibtracs_usa_atcf_id=q["USA_ATCF_ID"], ibtracs_usa_wind=q["USA_WIND"],
                       ibtracs_wmo_wind=q["WMO_WIND"], ibtracs_usa_pres=q.get("USA_PRES", np.nan),
                       ibtracs_dist2land=q["DIST2LAND"],
                       region=REGIONS.get(sub, f"Other ({q['BASIN']}/{sub})"))
        else:
            out.update(ibtracs_sid="", ibtracs_name="", ibtracs_basin="", ibtracs_subbasin="",
                       ibtracs_km=np.nan, ibtracs_usa_atcf_id="", ibtracs_usa_wind=np.nan,
                       ibtracs_wmo_wind=np.nan, ibtracs_usa_pres=np.nan, ibtracs_dist2land=np.nan,
                       region="Unmatched")
        if im[k] is not None:
            q = imd.loc[im[k][0]]
            out.update(imd_storm_id=q["storm_id"], imd_basin=q["basin"], imd_km=round(im[k][1], 1),
                       imd_wind_kt=q["wind_kt"], imd_grade=q["grade"])
        else:
            out.update(imd_storm_id="", imd_basin="", imd_km=np.nan, imd_wind_kt=np.nan, imd_grade="")
        out["vmax_minus_usa_wind"] = out["Vmax"] - out["ibtracs_usa_wind"]
        out["vmax_minus_wmo_wind"] = out["Vmax"] - out["ibtracs_wmo_wind"]
        out["vmax_minus_imd_wind"] = out["Vmax"] - out["imd_wind_kt"]
        rows.append(out)
    return pd.DataFrame(rows).set_index("tcir_row", drop=False)


def _ibtracs_sid_info(ibt: pd.DataFrame) -> dict[str, dict[str, Any]]:
    out = {}
    for sid, g in ibt.sort_values("time").groupby("SID"):
        first = g.iloc[0]
        out[sid] = {"name": first["NAME"], "genesis_basin": first["BASIN"], "genesis_subbasin": first["SUBBASIN"],
                    "first_time": g["time"].min(), "last_time": g["time"].max(),
                    "usa_wind_max": float(g["USA_WIND"].max()), "wmo_wind_max": float(g["WMO_WIND"].max())}
    return out


def storm_table(info: pd.DataFrame, status: np.ndarray, frames: pd.DataFrame | None,
                ibt: pd.DataFrame | None) -> pd.DataFrame:
    sid_info = _ibtracs_sid_info(ibt) if ibt is not None and frames is not None else {}
    pos = {ix: k for k, ix in enumerate(info.index)}
    rows = []
    for (dset, tid), idx in info.groupby(["data_set", "ID"], sort=True).groups.items():
        sub = info.loc[idx]
        k = np.array([pos[i] for i in idx])
        t = pd.to_datetime(sub["time"], format=vl.TIME_FORMAT)
        r: dict[str, Any] = {"data_set": dset, "tcir_id": tid, "id_pattern_ok": bool(ID_RE.match(tid)),
                             "frames": len(idx), "first_time": t.min().isoformat(), "last_time": t.max().isoformat(),
                             "years": ";".join(sorted(set(sub["time"].str[:4]))),
                             "lon_min": float(sub["lon"].min()), "lon_max": float(sub["lon"].max()),
                             "lat_min": float(sub["lat"].min()), "lat_max": float(sub["lat"].max()),
                             "vmax_max": float(sub["Vmax"].max()), "mslp_min": float(sub["MSLP"].min()),
                             "frames_any_channel_partial": int((status[k] == STATUS_PARTIAL).any(axis=1).sum()),
                             "frames_any_channel_unavailable": int((status[k] == STATUS_UNAVAILABLE).any(axis=1).sum())}
        for ch in range(status.shape[1]):
            r[f"frames_ch{ch}_not_ok"] = int((status[k, ch] != STATUS_OK).sum())
        if frames is not None and dset == IO_CODE:
            fr = frames.loc[idx]
            m = fr[fr["ibtracs_sid"] != ""]
            sids = Counter(m["ibtracs_sid"])
            sid, cnt = sids.most_common(1)[0] if sids else ("", 0)
            si = sid_info.get(sid, {})
            atcf = sorted(set(m.loc[m["ibtracs_sid"] == sid, "ibtracs_usa_atcf_id"]) - {""})
            exp = expected_atcf(tid)
            span_ok = (bool(si) and t.min() >= si["first_time"] and t.max() <= si["last_time"])
            d_usa = m["vmax_minus_usa_wind"].dropna()
            d_imd = fr["vmax_minus_imd_wind"].dropna()
            r.update(ibtracs_sid=sid, ibtracs_sid_share=round(cnt / len(fr), 3), n_ibtracs_sids=len(sids),
                     ibtracs_name=si.get("name", ""), ibtracs_genesis_basin=si.get("genesis_basin", ""),
                     ibtracs_genesis_subbasin=si.get("genesis_subbasin", ""),
                     ibtracs_first_time=si["first_time"].isoformat() if si else "",
                     ibtracs_last_time=si["last_time"].isoformat() if si else "",
                     tcir_times_within_ibtracs_span=span_ok if si else "",
                     ibtracs_usa_wind_max=si.get("usa_wind_max", np.nan),
                     ibtracs_wmo_wind_max=si.get("wmo_wind_max", np.nan),
                     atcf_expected_from_tcir_id=exp, ibtracs_usa_atcf_id=";".join(atcf),
                     atcf_agrees=(exp in atcf) if atcf else "",
                     frames_matched_ibtracs=len(m),
                     frames_arabian_sea=int((fr["region"] == REGIONS["AS"]).sum()),
                     frames_bay_of_bengal=int((fr["region"] == REGIONS["BB"]).sum()),
                     frames_other_region=int(fr["region"].str.startswith("Other").sum()),
                     frames_unmatched=int((fr["region"] == "Unmatched").sum()),
                     km_median=float(m["ibtracs_km"].median()) if len(m) else np.nan,
                     km_max=float(m["ibtracs_km"].max()) if len(m) else np.nan,
                     usa_wind_exact_fraction=float((d_usa == 0).mean()) if len(d_usa) else np.nan,
                     usa_wind_abs_diff_max=float(d_usa.abs().max()) if len(d_usa) else np.nan,
                     frames_matched_imd=int((fr["imd_storm_id"] != "").sum()),
                     imd_storm_ids=";".join(sorted(set(fr["imd_storm_id"]) - {""})),
                     imd_wind_abs_diff_mean=float(d_imd.abs().mean()) if len(d_imd) else np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def coverage(frames: pd.DataFrame, ref_path: Path | None) -> dict[str, Any]:
    if ref_path is None or not Path(ref_path).exists():
        return {"reference": None, "note": "reference list not found"}
    ref = pd.read_csv(ref_path, dtype={"ibtracs_sid": str, "name": str})
    sids = set(frames["ibtracs_sid"]) - {""}
    ref["in_tcir_io"] = ref["ibtracs_sid"].isin(sids)
    no_img = ref[ref.get("has_image_samples", False).astype(str).str.lower() != "true"]
    wmo = pd.to_numeric(no_img.get("nio_wmo_wind_max"), errors="coerce")
    out = {"reference": str(ref_path), "reference_storms": len(ref),
           "reference_storms_without_local_images": len(no_img),
           "covered_by_tcir_io": int(no_img["in_tcir_io"].sum()),
           "covered_reaching_34kt_wmo": int((no_img["in_tcir_io"] & (wmo >= 34)).sum()),
           "reference_reaching_34kt_wmo": int((wmo >= 34).sum()),
           "covered_reaching_64kt_wmo": int((no_img["in_tcir_io"] & (wmo >= 64)).sum()),
           "reference_reaching_64kt_wmo": int((wmo >= 64).sum()),
           "covered_by_genesis_subbasin": {str(k): [int(v.sum()), int(len(v))]
                                           for k, v in no_img.groupby("genesis_subbasin")["in_tcir_io"]},
           "tcir_io_sids_not_in_reference": sorted(sids - set(ref["ibtracs_sid"])),
           "missing_storms_reaching_34kt": no_img.loc[~no_img["in_tcir_io"] & (wmo >= 34),
                                                      ["ibtracs_sid", "name", "season"]].astype(str).values.tolist()}
    notable = {}
    for name, season in NOTABLE:
        hit = ref[(ref["name"].str.upper() == name) & (pd.to_numeric(ref["season"], errors="coerce") == season)]
        notable[f"{name} {season}"] = bool(hit["in_tcir_io"].any()) if len(hit) else "not in reference list"
    out["notable_storms_in_tcir_io"] = notable
    return out


def nio_summary(frames: pd.DataFrame, storms: pd.DataFrame) -> dict[str, Any]:
    io_st = storms[storms["data_set"] == IO_CODE]
    m = frames[frames["ibtracs_sid"] != ""]
    d_usa, d_wmo = m["vmax_minus_usa_wind"].dropna(), m["vmax_minus_wmo_wind"].dropna()
    d_imd = frames["vmax_minus_imd_wind"].dropna()

    def stats(d):
        return {"n": int(len(d)), "exact_fraction": float((d == 0).mean()) if len(d) else None,
                "mean_abs": float(d.abs().mean()) if len(d) else None,
                "mean_signed": float(d.mean()) if len(d) else None,
                "max_abs": float(d.abs().max()) if len(d) else None}

    storms_by_region = {reg: int((frames.groupby("tcir_id")["region"].apply(lambda s: (s == reg).any())).sum())
                        for reg in sorted(set(frames["region"]))}
    atcf = io_st["atcf_agrees"].astype(str)
    return {"frames": int(len(frames)), "storms": int(len(io_st)),
            "frames_by_region": frames["region"].value_counts().to_dict(),
            "storms_with_frames_in_region": storms_by_region,
            "frames_matched_ibtracs": int(len(m)),
            "frames_matched_imd": int((frames["imd_storm_id"] != "").sum()),
            "storms_matched_ibtracs": int((io_st["ibtracs_sid"] != "").sum()),
            "storms_with_more_than_one_sid": int((io_st["n_ibtracs_sids"] > 1).sum()),
            "storms_atcf_agree": int((atcf == "True").sum()),
            "storms_atcf_disagree": io_st.loc[atcf == "False", "tcir_id"].tolist(),
            "storms_times_within_ibtracs_span": int((io_st["tcir_times_within_ibtracs_span"].astype(str) == "True").sum()),
            "storms_with_imd_match": int((io_st["frames_matched_imd"] > 0).sum()),
            "distance_km": {"median": float(m["ibtracs_km"].median()) if len(m) else None,
                            "p95": float(m["ibtracs_km"].quantile(0.95)) if len(m) else None,
                            "max": float(m["ibtracs_km"].max()) if len(m) else None},
            "vmax_vs_ibtracs_usa_wind": stats(d_usa), "vmax_vs_ibtracs_wmo_wind": stats(d_wmo),
            "vmax_vs_imd_wind": stats(d_imd),
            "frames_over_land_dist2land_0": int((m["ibtracs_dist2land"] == 0).sum())}


# --------------------------------------------------------------------------- helpers
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    return o


def _replace(tmp: Path, final: Path) -> None:
    os.replace(tmp, final)


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(_clean(obj), indent=2), encoding="utf-8")
    _replace(tmp, path)


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    tmp = path.with_name(path.name + ".partial")
    df.to_csv(tmp, index=False)
    _replace(tmp, path)


def _read_download_record(archive: Path | None) -> dict[str, str]:
    if archive is None:
        return {}
    rec = Path(archive).parent / "DOWNLOAD_SOURCE.txt"
    if not rec.exists():
        return {}
    out = {}
    for line in rec.read_text(encoding="utf-8").splitlines():
        if ": " in line:
            k, v = line.split(": ", 1)
            out[k.strip()] = v.strip()
    return out


def _state(paths: list[Path], hash_inputs: bool) -> dict[str, dict[str, Any]]:
    return {str(p): {**file_state(p), "sha256": sha256(p) if hash_inputs else None} for p in paths}


def _channel_rows(dataset: str, sc: dict[str, Any], beh: dict[str, Any], documented) -> list[dict[str, Any]]:
    rows = []
    for (g, w, ch), a in sorted(sc["acc"].items(), key=lambda x: (x[0][0] != "ALL", x[0])):
        b = beh.get(g, {}).get("channels", {}).get(ch, {})
        rows.append({"dataset": dataset, "group": g, "window": w, "channel_index": ch,
                     "documented_name": documented[ch] if documented else "",
                     **a.row(),
                     **{k: b.get(k) for k in ("frames_ok", "frames_partial", "frames_unavailable",
                                              "frames_constant", "spearman_core_mean_vs_wind",
                                              "frame_mean_day", "frame_mean_night", "n_day", "n_night",
                                              "share_not_ok_day", "share_not_ok_night")}})
    return rows


# --------------------------------------------------------------------------- run
def run(tcir_h5: Path = TCIR_H5, archive: Path | None = TCIR_ARCHIVE, ibtracs: Path = nca.IBTRACS,
        imd: Path | None = nca.IMD_CSV, nio_storms: Path | None = NIO_STORMS,
        local_images: Path | None = vl.IMAGES_UNIQUE, local_labels: Path | None = vl.LABELS_UNIQUE,
        out_dir: Path = vl.REPORT_DIR, force: bool = False, batch: int = BATCH,
        hash_inputs: bool = True, log: Callable[[str], None] = print) -> dict[str, Any]:
    out_dir = Path(out_dir)
    targets = {k: out_dir / v for k, v in {"summary": SUMMARY_NAME, "storms": STORMS_NAME,
                                           "channels": CHANNELS_NAME, "frames": FRAMES_NAME}.items()}
    existing = [str(p) for p in targets.values() if p.exists()]
    if existing and not force:
        raise FileExistsError(f"outputs exist (use --force): {existing}")
    inputs = [Path(p) for p in (tcir_h5, archive, ibtracs, imd, nio_storms, local_images, local_labels)
              if p is not None and Path(p).exists()]
    log(f"hashing {len(inputs)} inputs (before)")
    before = _state(inputs, hash_inputs)
    record = _read_download_record(archive)

    with h5py.File(tcir_h5, "r") as f:
        from src.preprocessing.tcir_io_structure import walk  # noqa: E402 (same package, read-only)
        structure = walk(str(tcir_h5))
        info = read_info(f)
        mat = f["matrix"]
        n, h, w, c = mat.shape
        cw = centre_window(h)
        windows = {f"full_{h}x{w}": (slice(None), slice(None)), "centre_128x128": (cw, cw)}
        log(f"scanning {n} TCIR frames")
        sc = scan(mat, info["data_set"].to_numpy(), windows, batch=batch, stride=12,
                  progress=lambda e, t: log(f"  tcir {e}/{t}") if e % (batch * 10) < batch or e == t else None)
        matrix_meta = {"shape": list(mat.shape), "dtype": str(mat.dtype), "chunks": mat.chunks,
                       "compression": mat.compression, "attrs": dict(mat.attrs)}

    hours = info["time"].str[8:10].astype(int).to_numpy()
    lst = (hours + info["lon"].to_numpy(float) / 15.0) % 24
    tbeh = behaviour(sc, info["Vmax"].to_numpy(float), lst)

    # ---- label checks
    times = pd.to_datetime(info["time"], format=vl.TIME_FORMAT, errors="coerce")
    ids = info["ID"]
    id_ok = ids.str.match(ID_RE.pattern)
    per_set = {}
    for d, g in info.groupby("data_set"):
        tt = pd.to_datetime(g["time"], format=vl.TIME_FORMAT)
        order = g.assign(t=tt).sort_values(["ID", "t"])
        step = (order.groupby("ID")["t"].diff().dropna().dt.total_seconds() / 3600).astype(int)
        per_set[d] = {"frames": len(g), "storms": int(g["ID"].nunique()),
                      "id_suffixes": dict(Counter(s[-1] for s in set(g["ID"]))),
                      "years": dict(sorted(Counter(g["time"].str[:4]).items())),
                      "lon_range": [float(g["lon"].min()), float(g["lon"].max())],
                      "lat_range": [float(g["lat"].min()), float(g["lat"].max())],
                      "vmax_range": [float(g["Vmax"].min()), float(g["Vmax"].max())],
                      "mslp_range": [float(g["MSLP"].min()), float(g["MSLP"].max())],
                      "r35_range": [float(g["R35_4qAVG"].min()), float(g["R35_4qAVG"].max())],
                      "r35_zero_frames": int((g["R35_4qAVG"] == 0).sum()),
                      "within_storm_step_hours": dict(sorted(Counter(step).items())),
                      "rows_contiguous": bool(np.all(np.diff(np.flatnonzero(info["data_set"].to_numpy() == d)) == 1))}
    numeric = ["lon", "lat", "Vmax", "R35_4qAVG", "MSLP"]
    labels = {"columns": list(info.columns), "dtypes": {k: str(v) for k, v in info.dtypes.items()},
              "rows": len(info), "index_is_0_to_n_minus_1": bool(np.array_equal(info.index, np.arange(len(info)))),
              "numeric_nan_counts": {k: int(info[k].isna().sum()) for k in numeric},
              "time_unparseable": int(times.isna().sum()),
              "hours_utc": dict(sorted(Counter(info["time"].str[8:10]).items())),
              "id_pattern_mismatches": ids[~id_ok].unique().tolist(),
              "id_year_differs_from_time_year": int((ids.str[:4] != info["time"].str[:4]).sum()),
              "duplicate_id_time_rows": int(info.duplicated(["ID", "time"]).sum()),
              "unique_storm_ids": int(ids.nunique()), "basin_identifiers": sorted(set(info["data_set"])),
              "per_data_set": per_set,
              "longitude_convention": "0-360 east (CPAC/SH exceed 180); local labels use -180..180"}

    status = sc["status"]
    bad_rows = np.flatnonzero((status != STATUS_OK).any(axis=1))
    quality = {"status_codes": {"0": "ok (all pixels finite)", "1": "partial (some non-finite)",
                                "2": "unavailable (all non-finite)"},
               "frames_all_channels_ok": int((status == STATUS_OK).all(axis=1).sum()),
               "frames_with_any_non_ok_channel": int(len(bad_rows)),
               "per_data_set_channel_status": {d: {ch: dict(Counter(status[info["data_set"].to_numpy() == d, ch].tolist()))
                                                   for ch in range(c)} for d in sorted(set(info["data_set"]))},
               "frames_with_constant_channel": {ch: int(sc["constant"][:, ch].sum()) for ch in range(c)},
               "io_non_ok_frames": [{"tcir_row": int(k), "ID": info["ID"].iat[k], "time": info["time"].iat[k],
                                     "status": status[k].tolist(), "nonfinite": sc["nonfinite"][k].tolist()}
                                    for k in bad_rows if info["data_set"].iat[k] == IO_CODE][:500]}

    # ---- NIO verification
    log("matching IO frames to IBTrACS NI and IMD")
    ibt = nca.load_ibtracs(Path(ibtracs))
    for col in ("USA_PRES", "WMO_PRES"):
        if col in ibt.columns:
            ibt[col] = pd.to_numeric(ibt[col], errors="coerce")
    imd_df = nca.load_imd(Path(imd)) if imd is not None and Path(imd).exists() else None
    io_info = info[info["data_set"] == IO_CODE]
    frames = match_tracks(io_info, ibt, imd_df)
    for ch in range(c):
        frames[f"ch{ch}_status"] = status[frames["tcir_row"].to_numpy(), ch]
    storms = storm_table(info, status, frames, ibt)
    nio = nio_summary(frames, storms)
    nio["coverage_vs_nio_reference"] = coverage(frames, nio_storms)

    # ---- local comparison
    comparison: dict[str, Any] = {"available": False}
    channel_rows = _channel_rows("TCIR-CPAC_IO_SH", sc, tbeh, DOCUMENTED_CHANNEL_ORDER)
    if local_images is not None and local_labels is not None and Path(local_images).exists() and Path(local_labels).exists():
        log("scanning local deduplicated images for comparison")
        L, _ = load_object_npy(Path(local_labels))
        with h5py.File(local_images, "r") as f:
            ds = f["Images"]
            lh, lw = ds.shape[1:3]
            lsc = scan(ds, L[:, vl.BASIN_COL].astype(str), {f"full_{lh}x{lw}": (slice(None), slice(None))},
                       batch=batch * 2, stride=6,
                       progress=lambda e, t: log(f"  local {e}/{t}") if e % (batch * 20) < batch * 2 or e == t else None)
        lhours = np.array([int(str(x)[8:10]) for x in L[:, vl.TIME_COL]])
        llst = (lhours + L[:, vl.LON_COL].astype(float) / 15.0) % 24
        lbeh = behaviour(lsc, L[:, LOCAL_WIND_COL].astype(float), llst)
        channel_rows += _channel_rows("local_cyclone_images_unique", lsc, lbeh, None)
        lw_name = f"full_{lh}x{lw}"
        comparison = {"available": True, "local_shape": lsc["shape"],
                      "note": "different basins and no shared frames: statistical evidence only",
                      "quantiles_local_vs_tcir_io_centre": quantile_comparison(
                          {ch: lsc["acc"][("ALL", lw_name, ch)] for ch in range(c)},
                          {ch: sc["acc"][(IO_CODE, "centre_128x128", ch)] for ch in range(c)}),
                      "behaviour_local_all": lbeh["ALL"], "behaviour_tcir_io": tbeh.get(IO_CODE),
                      "behaviour_tcir_all": tbeh["ALL"]}

    log(f"hashing {len(inputs)} inputs (after)")
    after = _state(inputs, hash_inputs)
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "script": "src/preprocessing/tcir_io_inspection.py",
        "rules": ["read-only", "no resize", "no normalisation", "no merge", "no removal",
                  "no fabricated metadata", "channel identities not assumed"],
        "download_record": record,
        "archive_sha256_matches_record": (before.get(str(archive), {}).get("sha256") == record.get("sha256")
                                          if archive is not None and record.get("sha256") and hash_inputs else None),
        "inputs_before": before, "inputs_after": after, "inputs_unchanged": before == after,
        "hdf5_structure": structure, "matrix": matrix_meta,
        "image_label_rows_equal": int(n) == len(info),
        "samples": int(n), "image_dimensions": [int(h), int(w)], "channels": int(c),
        "channel_names_stored_in_file": False,
        "documented_channel_order_tcir_readme": list(DOCUMENTED_CHANNEL_ORDER),
        "labels": labels, "quality": quality, "behaviour": tbeh,
        "nio_verification": nio, "comparison_with_local": comparison,
        "outputs": {k: str(p) for k, p in targets.items()},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(targets["frames"], frames.reset_index(drop=True))
    _write_csv(targets["storms"], storms)
    _write_csv(targets["channels"], pd.DataFrame(channel_rows))
    _write_json(targets["summary"], summary)
    log("done")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tcir", type=Path, default=TCIR_H5)
    ap.add_argument("--out-dir", type=Path, default=vl.REPORT_DIR)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-hash", action="store_true", help="skip sha256 (size/mtime still checked)")
    a = ap.parse_args(argv)
    s = run(tcir_h5=a.tcir, out_dir=a.out_dir, batch=a.batch, force=a.force, hash_inputs=not a.no_hash,
            log=lambda m: print(m, flush=True))
    print(json.dumps(_clean({"samples": s["samples"], "inputs_unchanged": s["inputs_unchanged"],
                             "archive_sha256_matches_record": s["archive_sha256_matches_record"],
                             "nio": {k: s["nio_verification"][k] for k in
                                     ("frames", "storms", "frames_by_region", "storms_atcf_agree")}}), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
