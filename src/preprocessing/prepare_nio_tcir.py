"""Derive the North Indian Ocean (TCIR ``IO``) training data: 128 x 128 x 4 images, labels, masks and a
storm-disjoint chronological split.

Added 2026-11-27 (final data preparation). This module reads its inputs and never changes them. It writes
new files only, and it refuses to overwrite them unless ``--force`` is given.

Inputs (read only):
    data/external/tcir_io/extracted/TCIR-CPAC_IO_SH.h5      TCIR "CPAC_IO_SH": matrix (N, 201, 201, 4) + info
    outputs/inspection/tcir_io_frame_matches.csv            earlier per-frame IBTrACS / IMD / sub-basin match
    outputs/inspection/nio_located_samples.csv              (optional) for a storm-leakage cross-check

Selection: rows whose TCIR ``data_set`` is ``IO`` (North Indian Ocean). ``SH`` and ``CPAC`` rows are
excluded. Every IO frame is kept. Nothing is dropped for quality reasons: quality is recorded instead.

Images (per frame, per channel, on the raw 201 x 201 TCIR field):
    1. missing pixel  <=> non-finite, or |value| > 1e30 (the TCIR fill value is about 9.96921e36);
    2. missing pixels are set to NaN *in the derived copy only*. This stops the fill value from leaking
       into neighbouring pixels during the resize, which is what corrupted 5 local channel-3 samples;
    3. resize with the verified two-stage pipeline (cv2 INTER_AREA 201 -> 200, then INTER_LINEAR 200 -> 128;
       see docs/TCIR_LOCAL_PROVENANCE.md, C3-C4);
    4. values stay in the physical units TCIR stores. The local per-frame min-max to 0-255 is NOT applied,
       because it discards absolute brightness temperature and turns any frame containing NaN into an
       all-NaN frame (H4). Training normalisation statistics are computed from the train split only and
       stored in the report, not applied to the file.

Channel status (computed on the raw 201 x 201 field; same rule as missing_channel_masks.py, plus code 3):
    0 ok           every pixel finite, values vary
    1 partial      some pixels missing, the rest vary
    2 unavailable  every pixel missing, or the non-missing pixels are one constant (fill) value
    3 constant     every pixel finite but one constant value (e.g. channel 3 == 0 everywhere). It is
                   ambiguous whether that means "no rain" or "no data" (H5). It is flagged, not removed,
                   and the pixels are kept as observed.
Unavailable channels are all NaN in the derived image and all False in ``valid_mask``.

Labels come from TCIR ``info`` unchanged (ID, time, lon, lat, Vmax, R35_4qAVG, MSLP). The 24 h intensity
change is derived only where the same storm has a frame exactly 24 h later; elsewhere it is left empty.

Split: ``chronological_split.run`` is reused unchanged on the IO labels (8 columns, the same order as the
local labels).

Outputs:
    data/processed/nio_tcir/nio_tcir_128.h5
    data/processed/nio_tcir/nio_tcir_labels.csv
    data/processed/nio_tcir/nio_tcir_labels.npy               (object array, input to chronological_split)
    data/processed/nio_tcir/nio_tcir_split_chronological.csv
    outputs/inspection/nio_tcir/chronological_split_report.json
    outputs/inspection/nio_tcir/nio_tcir_preparation_report.json
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np
import pandas as pd

from src.inspect_cyclone_h5 import _py, file_state, sha256
from src.preprocessing import chronological_split as cs
from src.preprocessing import tcir_resize_pipeline as rp
from src.preprocessing import validate_labels as vl
from src.preprocessing.tcir_io_inspection import DOCUMENTED_CHANNEL_ORDER, IO_CODE, TCIR_DIR, read_info

TCIR_H5 = TCIR_DIR / "extracted" / "TCIR-CPAC_IO_SH.h5"
FRAMES_CSV = vl.REPORT_DIR / "tcir_io_frame_matches.csv"
LOCAL_NIO_CSV = vl.REPORT_DIR / "nio_located_samples.csv"
OUT_DIR = vl.PROCESSED_DIR / "nio_tcir"
REPORT_DIR = vl.REPORT_DIR / "nio_tcir"

H5_NAME = "nio_tcir_128.h5"
LABELS_CSV = "nio_tcir_labels.csv"
LABELS_NPY = "nio_tcir_labels.npy"
SPLIT_CSV = "nio_tcir_split_chronological.csv"
REPORT_NAME = "nio_tcir_preparation_report.json"

STATUS_OK, STATUS_PARTIAL, STATUS_UNAVAILABLE, STATUS_CONSTANT = 0, 1, 2, 3
STATUS_NAMES = {0: "ok", 1: "partial", 2: "unavailable", 3: "constant (ambiguous)"}
OUT = rp.OUT
BATCH = 128
RI_KT, RI_HOURS = 30.0, 24
SMALL_FILE = 2 * 1024 ** 3  # inputs above this size are compared by size + mtime only


def _s(v) -> str:
    return v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v)


def missing_mask(a: np.ndarray) -> np.ndarray:
    """Missing <=> non-finite or a fill value (|x| > 1e30). Same test as ``tcir_resize_pipeline.tcir_state``."""
    with np.errstate(invalid="ignore"):
        return ~np.isfinite(a) | (np.abs(np.nan_to_num(a)) > rp.FILL_ABS)


def channel_status(a: np.ndarray, miss: np.ndarray) -> int:
    if miss.all():
        return STATUS_UNAVAILABLE
    vals = a[~miss]
    if miss.any():
        return STATUS_UNAVAILABLE if np.all(vals == vals[0]) else STATUS_PARTIAL
    return STATUS_CONSTANT if np.all(vals == vals[0]) else STATUS_OK


def derive_channel(a: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Return (128 x 128 float32 in TCIR units, status, valid fraction on the 201 x 201 field). ``a`` is not changed."""
    a = np.asarray(a, dtype=np.float32)
    miss = missing_mask(a)
    st = channel_status(a, miss)
    frac = float(1.0 - miss.mean())
    if st == STATUS_UNAVAILABLE:
        return np.full((OUT, OUT), np.nan, np.float32), st, frac
    b = a.copy()
    b[miss] = np.nan
    with np.errstate(invalid="ignore"):
        r = rp.PIPELINES[rp.DEFAULT_BEST](np.ascontiguousarray(b)).astype(np.float32)
    return r, st, frac


def _inputs_state(paths: list[Path]) -> dict[str, Any]:
    out = {}
    for p in paths:
        st = file_state(p)
        st["sha256"] = sha256(p) if p.stat().st_size < SMALL_FILE else "not computed (large file): size + mtime compared"
        out[str(p)] = st
    return out


def _replace(tmp: Path, dst: Path) -> None:
    os.replace(tmp, dst)


def _labels_table(info: pd.DataFrame, rows: np.ndarray, frames_csv: Path | None) -> tuple[pd.DataFrame, dict]:
    io = info.iloc[rows]
    lab = pd.DataFrame({
        "row": np.arange(len(rows)),
        "tcir_row": rows,
        "basin": IO_CODE,
        "storm_id": [_s(v) for v in io["ID"]],
        "time": [_s(v) for v in io["time"]],
        "lon": io["lon"].astype(float).to_numpy(),
        "lat": io["lat"].astype(float).to_numpy(),
        "vmax_kt": io["Vmax"].astype(float).to_numpy(),
        "r35_4qavg": io["R35_4qAVG"].astype(float).to_numpy(),
        "mslp_hpa": io["MSLP"].astype(float).to_numpy(),
    })
    align: dict[str, Any] = {"frames_csv": str(frames_csv) if frames_csv else None}
    extra = ["region", "ibtracs_sid", "ibtracs_subbasin", "imd_storm_id"]
    if frames_csv is not None and Path(frames_csv).exists():
        fm = pd.read_csv(frames_csv, dtype={"time": str, "tcir_id": str, "ibtracs_sid": str, "imd_storm_id": str})
        fm = fm.set_index("tcir_row")
        common = lab["tcir_row"].isin(fm.index)
        sub = fm.loc[lab.loc[common, "tcir_row"]]
        mism = int(((sub["tcir_id"].to_numpy() != lab.loc[common, "storm_id"].to_numpy())
                    | (sub["time"].to_numpy() != lab.loc[common, "time"].to_numpy())).sum())
        align.update(rows_in_frames_csv=int(common.sum()), rows_missing=int((~common).sum()), id_or_time_mismatches=mism)
        if mism:
            raise ValueError(f"{mism} rows disagree in storm ID or time with {frames_csv}")
        for c in extra:
            col = pd.Series("", index=lab.index, dtype=object)
            if c in fm.columns:
                col[common] = sub[c].fillna("").astype(str).to_numpy()
            lab[c] = col
        lab.loc[~common, "region"] = "not in frames csv"
    else:
        for c in extra:
            lab[c] = ""
    t = pd.to_datetime(lab["time"], format=vl.TIME_FORMAT)
    v = dict(zip(zip(lab["storm_id"], t), lab["vmax_kt"]))
    later = [v.get((s, x + pd.Timedelta(hours=RI_HOURS)), np.nan) for s, x in zip(lab["storm_id"], t)]
    lab["vmax_t_plus_24h_kt"] = later
    lab["dv24_kt"] = lab["vmax_t_plus_24h_kt"] - lab["vmax_kt"]
    ri = pd.Series(pd.NA, index=lab.index, dtype="Int8")
    ok = lab["dv24_kt"].notna()
    ri[ok] = (lab.loc[ok, "dv24_kt"] >= RI_KT).astype("int8")
    lab["ri_24h_ge30kt"] = ri
    return lab, align


def _write_images(mat: h5py.Dataset, rows: np.ndarray, lab: pd.DataFrame, dst: Path, src_path: Path,
                  batch: int, log: Callable) -> dict[str, Any]:
    n, c = len(rows), mat.shape[3]
    tmp = dst.with_name(dst.name + ".partial")
    status = np.zeros((n, c), np.uint8)
    frac = np.zeros((n, c), np.float32)
    with h5py.File(tmp, "w") as out:
        kw = dict(chunks=(16, OUT, OUT, c), compression="gzip", compression_opts=4)
        img = out.create_dataset("images", (n, OUT, OUT, c), np.float32, **kw)
        vm = out.create_dataset("valid_mask", (n, OUT, OUT, c), bool, **kw)
        for s in range(0, n, batch):
            r = rows[s:s + batch]
            block = mat[int(r[0]):int(r[-1]) + 1] if np.all(np.diff(r) == 1) else mat[r.tolist()]
            im = np.empty((len(r), OUT, OUT, c), np.float32)
            for i in range(len(r)):
                for ch in range(c):
                    im[i, ..., ch], status[s + i, ch], frac[s + i, ch] = derive_channel(block[i, ..., ch])
            img[s:s + len(r)] = im
            vm[s:s + len(r)] = np.isfinite(im)
            if (s // batch) % 5 == 0:
                log(f"  images {min(s + batch, n)}/{n}")
        out["channel_status"] = status
        out["valid_fraction_201"] = frac
        out["original_index"] = rows.astype(np.int64)
        out["storm_id"] = lab["storm_id"].to_numpy().astype("S")
        out["time"] = lab["time"].to_numpy().astype("S")
        for k in ("lon", "lat", "vmax_kt", "r35_4qavg", "mslp_hpa"):
            out[k] = lab[k].to_numpy(np.float32)
        out.attrs.update({
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_file": str(src_path),
            "selection": "TCIR info data_set == 'IO' (North Indian Ocean); all IO frames kept",
            "channel_order_documented": ",".join(DOCUMENTED_CHANNEL_ORDER),
            "channel_names_note": "names from the TCIR README; the file stores none. ch3 is a PMW+IR rain-rate "
                                  "product, not raw microwave brightness temperature",
            "resize": "missing -> NaN; cv2 INTER_AREA 201->200; cv2 INTER_LINEAR 200->128",
            "units": "TCIR physical units (no min-max scaling applied)",
            "channel_status_codes": json.dumps(STATUS_NAMES),
            "original_index": "row of TCIR matrix/info",
        })
    _replace(tmp, dst)
    return {"status": status, "valid_fraction": frac}


def _train_norm_stats(h5_path: Path, train: np.ndarray, batch: int) -> dict[str, Any]:
    with h5py.File(h5_path, "r") as f:
        img = f["images"]
        c = img.shape[3]
        tot = np.zeros(c); sq = np.zeros(c); cnt = np.zeros(c)
        lo = np.full(c, np.inf); hi = np.full(c, -np.inf)
        for s in range(0, img.shape[0], batch):
            m = train[s:s + batch]
            if not m.any():
                continue
            x = img[s:s + batch][m].astype(np.float64)
            for ch in range(c):
                v = x[..., ch][np.isfinite(x[..., ch])]
                if v.size:
                    tot[ch] += v.sum(); sq[ch] += (v * v).sum(); cnt[ch] += v.size
                    lo[ch] = min(lo[ch], v.min()); hi[ch] = max(hi[ch], v.max())
    mean = np.divide(tot, cnt, out=np.full(c, np.nan), where=cnt > 0)
    var = np.divide(sq, cnt, out=np.full(c, np.nan), where=cnt > 0) - mean ** 2
    return {str(ch): {"documented_name": DOCUMENTED_CHANNEL_ORDER[ch] if ch < len(DOCUMENTED_CHANNEL_ORDER) else "",
                      "valid_pixels": int(cnt[ch]), "mean": float(mean[ch]), "std": float(np.sqrt(max(var[ch], 0))),
                      "min": float(lo[ch]), "max": float(hi[ch])} for ch in range(c)}


def _split_stats(lab: pd.DataFrame, status: np.ndarray) -> dict[str, Any]:
    out = {}
    for name in vl.SPLITS:
        m = (lab["split"] == name).to_numpy()
        d = lab[m]
        out[name] = {
            "frames": int(m.sum()), "storms": int(d["storm_id"].nunique()),
            "years": [int(d["time"].str[:4].min()), int(d["time"].str[:4].max())] if m.any() else None,
            "frames_by_region": d["region"].value_counts().to_dict(),
            "storms_by_genesis_region_first_frame": d.groupby("storm_id")["region"].first().value_counts().to_dict(),
            "vmax_kt": {"min": float(d["vmax_kt"].min()), "median": float(d["vmax_kt"].median()),
                        "max": float(d["vmax_kt"].max()), "frames_ge_34": int((d["vmax_kt"] >= 34).sum()),
                        "frames_ge_64": int((d["vmax_kt"] >= 64).sum())} if m.any() else None,
            "dv24_defined": int(d["dv24_kt"].notna().sum()),
            "ri_events_frames": int((d["ri_24h_ge30kt"] == 1).sum()),
            "ri_storms": int(d.loc[d["ri_24h_ge30kt"] == 1, "storm_id"].nunique()),
            "channel_status_counts": {str(ch): {STATUS_NAMES[k]: int((status[m, ch] == k).sum()) for k in STATUS_NAMES}
                                      for ch in range(status.shape[1])},
            "frames_all_channels_ok": int((status[m] == STATUS_OK).all(axis=1).sum()),
        }
    return out


def run(tcir_h5: Path = TCIR_H5, frames_csv: Path | None = FRAMES_CSV, local_nio_csv: Path | None = LOCAL_NIO_CSV,
        out_dir: Path = OUT_DIR, report_dir: Path = REPORT_DIR, force: bool = False, batch: int = BATCH,
        info_reader: Callable[[h5py.File], pd.DataFrame] = read_info, log: Callable | None = print) -> dict[str, Any]:
    log = log or (lambda *_: None)
    tcir_h5, out_dir, report_dir = Path(tcir_h5), Path(out_dir), Path(report_dir)
    h5_path, csv_path, npy_path = out_dir / H5_NAME, out_dir / LABELS_CSV, out_dir / LABELS_NPY
    split_path, report_path = out_dir / SPLIT_CSV, report_dir / REPORT_NAME
    targets = [h5_path, csv_path, npy_path, split_path, report_path, report_dir / cs.REPORT_NAME]
    existing = [str(p) for p in targets if p.exists()]
    if existing and not force:
        raise FileExistsError(f"refusing to overwrite {existing}; pass --force")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    inputs = [p for p in (tcir_h5, frames_csv, local_nio_csv) if p is not None and Path(p).exists()]
    inputs = [Path(p) for p in inputs]
    before = _inputs_state(inputs)

    with h5py.File(tcir_h5, "r") as f:
        info = info_reader(f)
        mat = f["matrix"]
        if len(info) != mat.shape[0]:
            raise ValueError(f"info rows {len(info)} != matrix rows {mat.shape[0]}")
        ds = info["data_set"].map(_s).to_numpy()
        rows = np.flatnonzero(ds == IO_CODE).astype(np.int64)
        if rows.size == 0:
            raise ValueError("no IO rows")
        lab, align = _labels_table(info, rows, frames_csv)
        log(f"IO frames {len(rows)}, storms {lab['storm_id'].nunique()}; deriving images")
        q = _write_images(mat, rows, lab, h5_path, tcir_h5, batch, log)
        data_set_counts = {k: int(v) for k, v in zip(*np.unique(ds, return_counts=True))}

    status = q["status"]
    arr = np.empty((len(lab), vl.EXPECTED_COLUMNS), dtype=object)
    for i, r in enumerate(lab[["basin", "storm_id", "lon", "lat", "time", "vmax_kt", "r35_4qavg", "mslp_hpa"]]
                          .itertuples(index=False)):
        arr[i] = [str(r[0]), str(r[1]), float(r[2]), float(r[3]), str(r[4]), float(r[5]), float(r[6]), float(r[7])]
    tmp = npy_path.with_name(npy_path.name + ".partial")
    with tmp.open("wb") as fh:
        np.save(fh, arr, allow_pickle=True)
    _replace(tmp, npy_path)

    split_report = cs.run(npy_path, h5_path, report_dir, split_path, force=force, log=None)
    split_info = split_report.get("split", {})
    if split_path.exists() and str(split_info.get("status", "")).startswith("created"):
        sp = pd.read_csv(split_path, dtype={"storm_id": str, "timestamp_raw": str})
        if len(sp) != len(lab) or (sp["storm_id"].to_numpy() != lab["storm_id"].to_numpy()).any() \
                or (sp["timestamp_raw"].to_numpy() != lab["time"].to_numpy()).any():
            raise ValueError("split rows are not aligned with the label rows")
        lab["split"] = sp["split"].to_numpy()
        lab["split_group"] = sp["split_group"].to_numpy()
    else:
        lab["split"] = ""
        lab["split_group"] = ""
    for ch in range(status.shape[1]):
        lab[f"ch{ch}_status"] = status[:, ch]
        lab[f"ch{ch}_valid_fraction_201"] = np.round(q["valid_fraction"][:, ch], 6)
    tmp = csv_path.with_name(csv_path.name + ".partial")
    lab.to_csv(tmp, index=False)
    _replace(tmp, csv_path)

    groups_per_split = lab.groupby("storm_id")["split"].nunique()
    leakage: dict[str, Any] = {"storm_ids_in_more_than_one_split": groups_per_split[groups_per_split > 1].index.tolist()}
    if local_nio_csv is not None and Path(local_nio_csv).exists():
        loc = pd.read_csv(local_nio_csv, dtype=str)
        a = set(loc.get("ibtracs_sid", pd.Series(dtype=str)).dropna()) - {""}
        b = set(lab["ibtracs_sid"]) - {""}
        leakage["ibtracs_sids_shared_with_local_dataset"] = sorted(a & b)
        leakage["note"] = ("A shared IBTrACS SID means the same physical storm appears in the local ATLN/EPAC/WPAC "
                           "file (as a WP crossover) and in TCIR IO. If both files are used, keep that storm on "
                           "one side of the train/test boundary.")
    train = (lab["split"] == "train").to_numpy()
    norm = _train_norm_stats(h5_path, train, batch) if train.any() else None
    after = _inputs_state(inputs)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": before, "inputs_unchanged": before == after,
        "tcir_rows_by_data_set": data_set_counts,
        "selected": {"frames": int(len(lab)), "storms": int(lab["storm_id"].nunique()),
                     "tcir_row_range": [int(rows.min()), int(rows.max())],
                     "time_range": [lab["time"].min(), lab["time"].max()]},
        "frames_csv_alignment": align,
        "channel_status_codes": STATUS_NAMES,
        "channel_status_counts": {str(ch): {STATUS_NAMES[k]: int((status[:, ch] == k).sum()) for k in STATUS_NAMES}
                                  for ch in range(status.shape[1])},
        "frames_all_channels_ok": int((status == STATUS_OK).all(axis=1).sum()),
        "frames_by_region": lab["region"].value_counts().to_dict(),
        "labels": {"dv24_defined": int(lab["dv24_kt"].notna().sum()),
                   "ri_24h_ge30kt_frames": int((lab["ri_24h_ge30kt"] == 1).sum()),
                   "ri_storms": int(lab.loc[lab["ri_24h_ge30kt"] == 1, "storm_id"].nunique())},
        "split": {"status": split_info.get("status"), "reason": split_info.get("reason"),
                  "chosen_year_ranges": split_info.get("chosen_year_ranges"),
                  "groups_merged_by_co_location": split_info.get("groups_merged_by_co_location"),
                  "temporal_overlap_between_adjacent_splits": split_info.get("temporal_overlap_between_adjacent_splits"),
                  "first_years_strictly_increase_across_splits": split_info.get("first_years_strictly_increase_across_splits"),
                  "per_split": _split_stats(lab, status) if train.any() else None},
        "leakage_checks": leakage,
        "train_split_normalisation_statistics_tcir_units": norm,
        "outputs": [str(p) for p in targets],
    }
    tmp = report_path.with_name(report_path.name + ".partial")
    tmp.write_text(json.dumps(_py(report), indent=2, default=str), encoding="utf-8")
    _replace(tmp, report_path)
    log(f"wrote {h5_path}, {csv_path}, {split_path}, {report_path}")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tcir-h5", type=Path, default=TCIR_H5)
    p.add_argument("--frames-csv", type=Path, default=FRAMES_CSV)
    p.add_argument("--local-nio-csv", type=Path, default=LOCAL_NIO_CSV)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    r = run(a.tcir_h5, a.frames_csv, a.local_nio_csv, a.out_dir, a.report_dir, force=a.force)
    print(json.dumps(_py({k: r[k] for k in ("inputs_unchanged", "selected", "channel_status_counts",
                                             "frames_by_region", "labels", "leakage_checks")}), indent=2, default=str))
    print(json.dumps(_py({k: r["split"][k] for k in ("status", "chosen_year_ranges",
                                                      "first_years_strictly_increase_across_splits")}), default=str))


if __name__ == "__main__":
    main()
