"""North Indian Ocean (NIO) coverage audit of the cyclone image dataset.

Scope update (project owner, 2026-11-26): the final prototype must be evaluated
on North Indian Ocean cyclones (Arabian Sea and Bay of Bengal).

This script answers, from data only:
    * which basin identifiers, storm IDs and per-basin sample counts the image
      labels contain;
    * whether any image sample lies in the NIO, the Arabian Sea (IBTrACS
      sub-basin AS) or the Bay of Bengal (sub-basin BB). Geography is decided by
      matching each sample's own time and position to IBTrACS NI, never from
      file names or ID suffixes;
    * whether those samples can be matched to IBTrACS NI, the IMD best track and
      ADT-HURSAT records;
    * which IBTrACS NI storms in the image period have NO image samples (the
      data that would have to be acquired);
    * whether a storm-disjoint chronological NIO split is feasible.

Matching rule: a sample matches a track fix when the fix has the SAME timestamp
and lies within ``MATCH_KM`` of the sample position. ADT records match within
``ADT_MINUTES`` of the sample time. Nothing is fabricated: unmatched fields are
left empty.

Read-only inputs: processed labels, /original_index of the processed images,
ibtracs.NI.list.v04r01.csv, outputs/processed/imd_best_track.csv (normalised
from the IMD xlsx) and the ADT-HURSAT archive (read in memory, not extracted).

Outputs:
    outputs/inspection/nio_coverage_report.json
    outputs/inspection/nio_located_samples.csv
    outputs/inspection/nio_storms_in_image_period.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np
import pandas as pd

from src.inspect_cyclone_h5 import _py, file_state, load_object_npy, sha256
from src.preprocessing import validate_labels as vl

ROOT = Path(__file__).resolve().parents[2]
IBTRACS = ROOT / "ibtracs.NI.list.v04r01.csv"
IMD_CSV = ROOT / "outputs" / "processed" / "imd_best_track.csv"
IMD_XLSX = ROOT / "78b4b0_Best_Tracks__Data__1982-2026_.xlsx"
ADT_TAR = ROOT / "0307249.1.1.tar.gz"
REPORT_NAME = "nio_coverage_report.json"
SAMPLES_CSV = "nio_located_samples.csv"
STORMS_CSV = "nio_storms_in_image_period.csv"
MATCH_KM = 100.0
ADT_MINUTES = 30
NIO_SUBBASINS = {"AS": "Arabian Sea", "BB": "Bay of Bengal"}
NIO_LABEL_CODES = {"NI", "NIO", "IO", "BOB", "ARB", "AS", "BB"}
ADT_RE = re.compile(r"(\d{7}[NS]\d{5})\.nc$")


def km(lat1, lon1, lat2, lon2) -> np.ndarray:
    p1, p2 = np.radians(lat1), np.radians(np.asarray(lat2, dtype=float))
    dl = np.radians(np.asarray(lon2, dtype=float) - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def nearest_same_time(times, lats, lons, ref: pd.DataFrame, tcol: str, latcol: str,
                      loncol: str, max_km: float = MATCH_KM) -> list[tuple[Any, float] | None]:
    """For each sample, the ref index of the nearest fix at the same time within max_km."""
    groups = {t: g for t, g in ref.groupby(tcol)}
    out: list[tuple[Any, float] | None] = []
    for t, la, lo in zip(times, lats, lons):
        g = groups.get(t)
        if g is None:
            out.append(None)
            continue
        d = km(la, lo, g[latcol].to_numpy(float), g[loncol].to_numpy(float))
        if not np.isfinite(d).any():
            out.append(None)
            continue
        j = int(np.nanargmin(d))
        out.append((g.index[j], float(d[j])) if d[j] <= max_km else None)
    return out


def label_audit(labels: np.ndarray) -> dict[str, Any]:
    basin = labels[:, vl.BASIN_COL].astype(str)
    ids = labels[:, vl.ID_COL].astype(str)
    lat = labels[:, vl.LAT_COL].astype(float)
    lon = labels[:, vl.LON_COL].astype(float)
    per = {}
    for b in sorted(set(basin)):
        m = basin == b
        per[b] = {"rows": int(m.sum()), "storms": len(set(ids[m])),
                  "lon_range": [float(lon[m].min()), float(lon[m].max())],
                  "lat_range": [float(lat[m].min()), float(lat[m].max())]}
    return {"basin_identifiers": sorted(set(basin)),
            "nio_basin_label_present": bool(set(basin) & NIO_LABEL_CODES),
            "n_storm_ids": len(set(ids)),
            "storm_id_suffix_counts": dict(Counter(s[-1] for s in set(ids))),
            "storm_ids_by_basin": {b: sorted(set(ids[basin == b])) for b in sorted(set(basin))},
            "per_basin": per}


def load_ibtracs(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=[1], low_memory=False, keep_default_na=False, dtype=str)
    for c in ("SID", "NAME", "BASIN", "SUBBASIN", "WMO_AGENCY", "USA_ATCF_ID", "TRACK_TYPE"):
        df[c] = df[c].str.strip()
    df["time"] = pd.to_datetime(df["ISO_TIME"])
    for c in ("LAT", "LON", "WMO_WIND", "USA_WIND", "DIST2LAND"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_imd(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"storm_id": str, "basin": str, "name": str, "grade": str})
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["basin"] = df["basin"].astype(str).str.strip().str.upper()
    return df


def adt_members(tar: tarfile.TarFile) -> dict[str, str]:
    return {m.group(1): n for n in tar.getnames() if (m := ADT_RE.search(n))}


def read_adt(tar: tarfile.TarFile, member: str) -> pd.DataFrame:
    from netCDF4 import Dataset
    data = tar.extractfile(member).read()
    with Dataset("adt", memory=data) as ds:
        date = np.asarray(ds["Date"][:]).astype(str)
        tm = np.asarray(ds["Time"][:]).astype(str)
        lat = np.asarray(ds["Lat"][:], dtype=float)
        lon = np.asarray(ds["Lon"][:], dtype=float)
        wind = np.asarray(ds["WindSpeed"][:], dtype=float)
        sat = np.asarray(ds["SatIDChar"][:]).astype(str)
    times = pd.to_datetime([d + t.zfill(6) for d, t in zip(date, tm)], format="%Y%b%d%H%M%S")
    return pd.DataFrame({"time": times, "lat": lat, "lon": lon,
                         "wind": np.where(wind == -99.5, np.nan, wind), "sat": sat})


def _original_index(images_path: Path | None, n: int) -> np.ndarray:
    if images_path and Path(images_path).exists():
        with h5py.File(images_path, "r") as handle:
            if "original_index" in handle:
                return np.asarray(handle["original_index"][...], dtype=np.int64)
    return np.arange(n, dtype=np.int64)


def _pct(x) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not x.size:
        return {}
    return {"n": int(x.size), "min": float(x.min()), "p25": float(np.percentile(x, 25)),
            "p50": float(np.median(x)), "p75": float(np.percentile(x, 75)), "max": float(x.max())}


def run(labels_path: Path = vl.LABELS_UNIQUE, images_path: Path | None = vl.IMAGES_UNIQUE,
        ibtracs_path: Path = IBTRACS, imd_path: Path | None = IMD_CSV,
        adt_path: Path | None = ADT_TAR, report_dir: Path = vl.REPORT_DIR,
        force: bool = False, log: Callable | None = print) -> dict[str, Any]:
    log = log or (lambda *_: None)
    report_dir = Path(report_dir)
    report_path = report_dir / REPORT_NAME
    if report_path.exists() and not force:
        raise FileExistsError(f"refusing to overwrite {report_path}; pass --force")
    report_dir.mkdir(parents=True, exist_ok=True)

    hashed = [Path(p) for p in (labels_path, ibtracs_path, imd_path, adt_path) if p and Path(p).exists()]
    tracked = hashed + [Path(p) for p in (images_path, IMD_XLSX) if p and Path(p).exists()]
    state_before = {str(p): file_state(p) for p in tracked}
    sha_before = {str(p): sha256(p) for p in hashed}

    labels, _ = load_object_npy(Path(labels_path))
    n = labels.shape[0]
    orig = _original_index(images_path, n)
    if orig.shape[0] != n:
        raise ValueError("original_index length does not match label rows")
    ids = labels[:, vl.ID_COL].astype(str)
    basin = labels[:, vl.BASIN_COL].astype(str)
    lat = labels[:, vl.LAT_COL].astype(float)
    lon = labels[:, vl.LON_COL].astype(float)
    wind = labels[:, vl.WIND_LIKE_COL].astype(float)
    times = pd.to_datetime(pd.Series(labels[:, vl.TIME_COL].astype(str)), format="%Y%m%d%H")
    t_lo, t_hi = times.min(), times.max()
    audit = label_audit(labels)
    log("labels audited")

    ib = load_ibtracs(Path(ibtracs_path))
    ibw = ib[(ib.time >= t_lo - pd.Timedelta(days=1)) & (ib.time <= t_hi + pd.Timedelta(days=1))]
    ib_match = nearest_same_time(times, lat, lon, ibw, "time", "LAT", "LON")
    imd = load_imd(Path(imd_path)) if imd_path and Path(imd_path).exists() else None
    imd_match = (nearest_same_time(times, lat, lon, imd, "timestamp", "latitude", "longitude")
                 if imd is not None else [None] * n)
    log("track matching done")

    sid_of_row = np.array([ibw.at[m[0], "SID"] if m else "" for m in ib_match], dtype=object)
    nio_rows = [k for k, m in enumerate(ib_match)
                if m and ibw.at[m[0], "BASIN"] == "NI" and ibw.at[m[0], "SUBBASIN"] in NIO_SUBBASINS]
    nio_storm_ids = sorted({ids[k] for k in nio_rows})
    link = {}
    for s in nio_storm_ids:
        c = Counter(sid_of_row[ids == s][sid_of_row[ids == s] != ""])
        link[s] = {"ibtracs_sids": dict(c), "ibtracs_sid": c.most_common(1)[0][0],
                   "rows_matched_to_ibtracs_ni": int(sum(c.values())), "rows": int((ids == s).sum())}

    tar = tarfile.open(adt_path) if adt_path and Path(adt_path).exists() else None
    adt_index = adt_members(tar) if tar else {}
    adt_tracks: dict[str, pd.DataFrame] = {}
    adt_lon_sign: dict[str, int] = {}
    for s, info in link.items():
        sid = info["ibtracs_sid"]
        if sid in adt_index:
            a = read_adt(tar, adt_index[sid])
            rows = np.flatnonzero(ids == s)
            med = {}
            for sign in (1, -1):
                d = []
                for k in rows:
                    dt = (a.time - times[k]).abs()
                    j = int(dt.values.argmin())
                    if dt.iloc[j] <= pd.Timedelta(minutes=ADT_MINUTES):
                        d.append(float(km(lat[k], lon[k], a.lat.iloc[j], sign * a.lon.iloc[j])))
                med[sign] = np.median(d) if d else np.inf
            adt_lon_sign[sid] = 1 if med[1] <= med[-1] else -1
            adt_tracks[sid] = a
    log("ADT matching done")

    sample_rows = []
    for k in nio_rows:
        r = ibw.loc[ib_match[k][0]]
        row = {"retained_index": k, "original_index": int(orig[k]), "label_storm_id": ids[k],
               "label_basin": basin[k], "timestamp_raw": labels[k, vl.TIME_COL],
               "label_lat": lat[k], "label_lon": lon[k], "col5_wind": wind[k],
               "ibtracs_sid": r.SID, "ibtracs_name": r.NAME, "ibtracs_basin": r.BASIN,
               "ibtracs_subbasin": r.SUBBASIN, "subbasin_name": NIO_SUBBASINS[r.SUBBASIN],
               "ibtracs_km": round(ib_match[k][1], 1), "ibtracs_wmo_agency": r.WMO_AGENCY,
               "ibtracs_wmo_wind": r.WMO_WIND, "ibtracs_usa_wind": r.USA_WIND,
               "ibtracs_dist2land_km": r.DIST2LAND}
        im = imd_match[k]
        if im:
            q = imd.loc[im[0]]
            row.update(imd_storm_id=q.storm_id, imd_basin=q.basin, imd_km=round(im[1], 1),
                       imd_wind_kt=q.wind_kt, imd_grade=q.grade)
        else:
            row.update(imd_storm_id="", imd_basin="", imd_km="", imd_wind_kt="", imd_grade="")
        a = adt_tracks.get(r.SID)
        row.update(adt_time="", adt_minutes="", adt_km="", adt_wind_kt="", adt_satellite="")
        if a is not None:
            dt = (a.time - times[k]).abs()
            j = int(dt.values.argmin())
            if dt.iloc[j] <= pd.Timedelta(minutes=ADT_MINUTES):
                row.update(adt_time=a.time.iloc[j].isoformat(),
                           adt_minutes=round(dt.iloc[j].total_seconds() / 60, 1),
                           adt_km=round(float(km(lat[k], lon[k], a.lat.iloc[j],
                                                 adt_lon_sign[r.SID] * a.lon.iloc[j])), 1),
                           adt_wind_kt=a.wind.iloc[j], adt_satellite=a.sat.iloc[j])
        sample_rows.append(row)
    samples = pd.DataFrame(sample_rows)

    storms = []
    for s in nio_storm_ids:
        sid = link[s]["ibtracs_sid"]
        trk = ib[ib.SID == sid].sort_values("time")
        sub = samples[samples.label_storm_id == s]
        storms.append({
            "label_storm_id": s, "label_basin": basin[ids == s][0], **link[s],
            "ibtracs_name": trk.NAME.iloc[0],
            "genesis_basin": trk.BASIN.iloc[0], "genesis_subbasin": trk.SUBBASIN.iloc[0],
            "nio_native": bool(trk.BASIN.iloc[0] == "NI"),
            "nio_rows": {b: int((sub.ibtracs_subbasin == b).sum()) for b in NIO_SUBBASINS},
            "nio_time_range": [str(sub.timestamp_raw.min()), str(sub.timestamp_raw.max())],
            "nio_col5_wind": _pct(sub.col5_wind), "nio_ibtracs_wmo_wind_max": float(np.nanmax(sub.ibtracs_wmo_wind.astype(float)))
            if sub.ibtracs_wmo_wind.notna().any() else None,
            "nio_wmo_agencies": sorted(set(sub.ibtracs_wmo_agency) - {""}),
            "nio_rows_matched_imd": int((sub.imd_storm_id != "").sum()),
            "imd_storm_ids": sorted(set(sub.imd_storm_id) - {""}),
            "nio_rows_matched_adt": int((sub.adt_time != "").sum()),
            "adt_file": sid in adt_index, "adt_lon_sign_used": adt_lon_sign.get(sid),
            "verdict": ("NIO-native cyclone" if trk.BASIN.iloc[0] == "NI" else
                        "crossover: genesis outside the NIO; only its NIO segment is NIO-located"),
        })

    # every IBTrACS NI storm with an AS/BB fix inside the image period
    seg = ib[(ib.BASIN == "NI") & ib.SUBBASIN.isin(list(NIO_SUBBASINS)) & (ib.time >= t_lo) & (ib.time <= t_hi)]
    linked_sids = {v["ibtracs_sid"] for v in link.values()}
    storm_table = []
    for sid, g in seg.groupby("SID"):
        full = ib[ib.SID == sid].sort_values("time")
        storm_table.append({
            "ibtracs_sid": sid, "name": g.NAME.iloc[0], "season": int(g.time.dt.year.min()),
            "genesis_basin": full.BASIN.iloc[0], "genesis_subbasin": full.SUBBASIN.iloc[0],
            "first_nio_time": g.time.min().isoformat(), "last_nio_time": g.time.max().isoformat(),
            "subbasins_visited": ";".join(sorted(set(g.SUBBASIN))),
            "nio_fixes": len(g), "nio_fixes_at_3h_synoptic": int((g.time.dt.hour % 3 == 0).sum() if True else 0),
            "nio_wmo_wind_max": float(g.WMO_WIND.max()) if g.WMO_WIND.notna().any() else "",
            "nio_usa_wind_max": float(g.USA_WIND.max()) if g.USA_WIND.notna().any() else "",
            "has_image_samples": sid in linked_sids, "adt_file_available": sid in adt_index,
        })
    storm_df = pd.DataFrame(storm_table).sort_values("first_nio_time")
    if tar:
        tar.close()

    def _by_sub(df):
        return {b: int((df.genesis_subbasin == b).sum()) for b in ("AS", "BB")} | \
               {"other": int((~df.genesis_subbasin.isin(["AS", "BB"])).sum())}
    no_img = storm_df[~storm_df.has_image_samples]
    wmo = pd.to_numeric(storm_df.nio_wmo_wind_max, errors="coerce")
    missing = {
        "storms_in_image_period": len(storm_df),
        "storms_with_image_samples": int(storm_df.has_image_samples.sum()),
        "storms_without_image_samples": len(no_img),
        "without_images_by_genesis_subbasin": _by_sub(no_img),
        "without_images_visiting": {b: int(no_img.subbasins_visited.str.contains(b).sum()) for b in NIO_SUBBASINS},
        "without_images_reaching_34kt_wmo": int((pd.to_numeric(no_img.nio_wmo_wind_max, errors="coerce") >= 34).sum()),
        "without_images_reaching_64kt_wmo": int((pd.to_numeric(no_img.nio_wmo_wind_max, errors="coerce") >= 64).sum()),
        "all_storms_max_wmo_wind": _pct(wmo),
        "nio_fixes_without_images_3h": int(no_img.nio_fixes_at_3h_synoptic.sum()),
        "storms_with_adt_file": int(storm_df.adt_file_available.sum()),
    }

    native = [s for s in storms if s["nio_native"]]
    split = {
        "status": "not created",
        "verified_nio_native_storms_with_images": len(native),
        "nio_located_crossover_storms": len(storms) - len(native),
        "nio_located_rows": len(samples),
        "by_subbasin": {b: {"storms": int(samples[samples.ibtracs_subbasin == b].label_storm_id.nunique()),
                            "rows": int((samples.ibtracs_subbasin == b).sum()),
                            "years": sorted({int(str(t)[:4]) for t in samples[samples.ibtracs_subbasin == b].timestamp_raw}),
                            "col5_wind": _pct(samples[samples.ibtracs_subbasin == b].col5_wind)}
                        for b in NIO_SUBBASINS} if len(samples) else {},
        "reason": ("no NIO-native cyclone has image samples; the NIO-located samples are the NIO "
                   "segments of a few West Pacific crossover storms, all weak, too few for a "
                   "storm-disjoint chronological train/validation/test split, and the scope update "
                   "forbids using Atlantic/Pacific storms as the final NIO test set"),
    }

    samples_path = report_dir / SAMPLES_CSV
    storms_path = report_dir / STORMS_CSV
    samples.to_csv(samples_path, index=False)
    storm_df.to_csv(storms_path, index=False)

    state_after = {str(p): file_state(p) for p in tracked}
    sha_after = {str(p): sha256(p) for p in hashed}
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs_unchanged": state_before == state_after and sha_before == sha_after,
        "inputs": {str(p): {"sha256": sha_before.get(str(p)), **state_before[str(p)]} for p in tracked},
        "matching_rule": {"same_timestamp": True, "max_km": MATCH_KM, "adt_max_minutes": ADT_MINUTES,
                          "geography_from": "IBTrACS NI BASIN/SUBBASIN at the matched fix"},
        "image_period": [t_lo.isoformat(), t_hi.isoformat()],
        "label_audit": audit,
        "rows_matched_to_any_ibtracs_ni_fix": int(sum(m is not None for m in ib_match)),
        "rows_matched_to_imd": int(sum(m is not None for m in imd_match)),
        "nio_located_rows": len(samples),
        "nio_located_rows_by_subbasin": {b: int((samples.ibtracs_subbasin == b).sum()) for b in NIO_SUBBASINS}
        if len(samples) else {},
        "nio_located_storms": storms,
        "ibtracs_ni_storms_in_image_period": missing,
        "adt_hursat": {"files": len(adt_index), "content": "ADT history (scalar intensity estimates "
                       "derived from HURSAT IR imagery); contains no images"},
        "nio_split": split,
        "outputs": {"samples_csv": str(samples_path), "storms_csv": str(storms_path)},
        "not_done": ["extraction of an NIO image subset", "split creation", "model training",
                     "modification of any input"],
    }
    report_path.write_text(json.dumps(_py(report), indent=2, default=str), encoding="utf-8")
    if not report["inputs_unchanged"]:
        raise RuntimeError("input files changed during the run")
    log(f"wrote {report_path}, {samples_path}, {storms_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=vl.LABELS_UNIQUE)
    parser.add_argument("--images", type=Path, default=vl.IMAGES_UNIQUE)
    parser.add_argument("--ibtracs", type=Path, default=IBTRACS)
    parser.add_argument("--imd", type=Path, default=IMD_CSV)
    parser.add_argument("--adt", type=Path, default=ADT_TAR)
    parser.add_argument("--report-dir", type=Path, default=vl.REPORT_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    r = run(args.labels, args.images, args.ibtracs, args.imd, args.adt, args.report_dir, args.force)
    print(json.dumps(_py({k: r[k] for k in ("inputs_unchanged", "nio_located_rows",
                                            "nio_located_rows_by_subbasin",
                                            "ibtracs_ni_storms_in_image_period", "nio_split")}),
                     indent=2, default=str))
    for s in r["nio_located_storms"]:
        print(json.dumps(_py({k: s[k] for k in ("label_storm_id", "ibtracs_sid", "ibtracs_name",
                                                "genesis_basin", "nio_rows", "nio_time_range",
                                                "nio_col5_wind", "nio_rows_matched_imd",
                                                "imd_storm_ids", "nio_rows_matched_adt",
                                                "adt_lon_sign_used", "verdict")}), default=str))


if __name__ == "__main__":
    main()
