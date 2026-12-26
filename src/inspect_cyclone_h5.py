"""Read-only inspection of the cyclone image HDF5 file and its label array.

Scope: ``Cyclone_Images.h5`` and ``Cyclone_Labels h5.npy`` only. The
IMD / IBTrACS / ADT sources are covered by ``src/inspect_datasets.py``.

Rules followed by this script:
* original files are opened read-only and never modified;
* images are not resized, normalised, cleaned or reordered;
* no channel or label column is renamed or given an assumed meaning;
* the object-dtype label file is decoded with a restricted unpickler that
  only allows the numpy reconstruction callables, never arbitrary code.

Outputs (written under ``outputs/inspection``):
    dataset_summary.json, channel_statistics.csv, file_inventory.csv,
    label_statistics.csv, label_value_frequencies.csv, sample_statistics.csv
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import os
import pickle
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGES_PATH = PROJECT_ROOT / "Cyclone_Images.h5"
LABELS_PATH = PROJECT_ROOT / "Cyclone_Labels h5.npy"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "inspection"

CHUNK = 256
PCTL_SAMPLE_STEP = 20  # every 20th sample ...
PCTL_PIXEL_STEP = 2  # ... every 2nd row/column -> 64x64 pixels per sample
PERCENTILES = [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _py(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_py(v) for v in value]
    if isinstance(value, np.ndarray):
        return _py(value.tolist())
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if not np.isfinite(f) else f
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value


def sha256(path: Path, block: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def file_state(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


class _NumpyOnlyUnpickler(pickle.Unpickler):
    ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module: str, name: str):  # noqa: D401
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"Blocked global {module}.{name}")
        return super().find_class(module, name)


def load_object_npy(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load an object-dtype .npy without permitting arbitrary pickle globals."""
    with path.open("rb") as handle:
        magic = handle.read(6)
        major, minor = handle.read(1)[0], handle.read(1)[0]
        hlen_bytes = 2 if major == 1 else 4
        header_len = int.from_bytes(handle.read(hlen_bytes), "little")
        header = ast.literal_eval(handle.read(header_len).decode("latin1"))
        payload = handle.read()
    if magic != b"\x93NUMPY":
        raise ValueError("Not an .npy file")
    if header["descr"] != "|O":
        array = np.load(path, allow_pickle=False)
    else:
        array = _NumpyOnlyUnpickler(io.BytesIO(payload)).load()
    info = {
        "npy_format_version": f"{major}.{minor}",
        "header": {k: str(v) for k, v in header.items()},
        "storage": "pickled object array" if header["descr"] == "|O" else "raw",
    }
    return np.asarray(array), info


def _merge(n_a, mean_a, m2_a, n_b, mean_b, m2_b):
    n = n_a + n_b
    if n == 0:
        return 0, 0.0, 0.0
    delta = mean_b - mean_a
    mean = mean_a + delta * n_b / n
    m2 = m2_a + m2_b + delta * delta * n_a * n_b / n
    return n, mean, m2


def _row_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation between matching rows of a and b, NaN-aware."""
    mask = np.isfinite(a) & np.isfinite(b)
    out = np.full(a.shape[0], np.nan)
    for i in range(a.shape[0]):
        m = mask[i]
        if m.sum() < 10:
            continue
        x, y = a[i, m], b[i, m]
        sx, sy = x.std(), y.std()
        if sx == 0 or sy == 0:
            continue
        out[i] = float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy))
    return out


# --------------------------------------------------------------------------- #
# HDF5 inspection
# --------------------------------------------------------------------------- #
def describe_h5(path: Path) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    with h5py.File(path, "r") as handle:
        root_attrs = {k: _py(v) for k, v in handle.attrs.items()}

        def visit(name, obj):
            entry = {"name": name, "kind": "dataset" if isinstance(obj, h5py.Dataset) else "group",
                     "attrs": {k: _py(v) for k, v in obj.attrs.items()}}
            if isinstance(obj, h5py.Dataset):
                entry.update({
                    "shape": list(obj.shape), "dtype": str(obj.dtype),
                    "chunks": obj.chunks, "compression": obj.compression,
                    "fillvalue": _py(obj.fillvalue), "maxshape": list(obj.maxshape),
                    "dims_labels": [d.label for d in obj.dims],
                    "dims_scales_attached": [len(d) for d in obj.dims],
                    "storage_bytes": obj.id.get_storage_size(),
                })
            items.append(entry)

        handle.visititems(visit)
        libver = handle.libver
        userblock = handle.userblock_size
    return {"root_attrs": root_attrs, "objects": items, "libver": [str(v) for v in libver],
            "userblock_size": userblock}


def scan_images(path: Path, dataset: str, labels_storm: np.ndarray | None) -> dict[str, Any]:
    with h5py.File(path, "r") as handle:
        dset = handle[dataset]
        n, h, w, c = dset.shape
        # running per-channel stats
        cnt = np.zeros(c, dtype=np.int64)
        mean = np.zeros(c)
        m2 = np.zeros(c)
        gmin = np.full(c, np.inf)
        gmax = np.full(c, -np.inf)
        nan_total = np.zeros(c, dtype=np.int64)
        posinf_total = np.zeros(c, dtype=np.int64)
        neginf_total = np.zeros(c, dtype=np.int64)
        zero_total = np.zeros(c, dtype=np.int64)
        nan_pixel_map = np.zeros((h, w, c), dtype=np.int64)
        # per-sample, per-channel stats
        s_nan = np.zeros((n, c), dtype=np.int32)
        s_inf = np.zeros((n, c), dtype=np.int32)
        s_zero = np.zeros((n, c), dtype=np.int32)
        s_min = np.full((n, c), np.nan)
        s_max = np.full((n, c), np.nan)
        s_mean = np.full((n, c), np.nan)
        s_std = np.full((n, c), np.nan)
        consec_corr = np.full((n, c), np.nan)
        hashes: list[str] = []
        identical_channel_pairs = Counter()
        pct_samples: list[np.ndarray] = []
        prev = None
        t0 = time.time()
        for start in range(0, n, CHUNK):
            block = dset[start:start + CHUNK]  # (b, h, w, c) float32, read-only
            b = block.shape[0]
            for i in range(b):
                hashes.append(hashlib.blake2b(block[i].tobytes(), digest_size=16).hexdigest())
                for p in range(c):
                    for q in range(p + 1, c):
                        if np.array_equal(block[i, ..., p], block[i, ..., q], equal_nan=True):
                            identical_channel_pairs[f"{p}-{q}"] += 1
            flat = block.reshape(b, h * w, c).astype(np.float64)
            finite = np.isfinite(flat)
            isnan = np.isnan(flat)
            s_nan[start:start + b] = isnan.sum(axis=1)
            s_inf[start:start + b] = np.isinf(flat).sum(axis=1)
            s_zero[start:start + b] = (flat == 0).sum(axis=1)
            nan_total += isnan.sum(axis=(0, 1))
            posinf_total += np.isposinf(flat).sum(axis=(0, 1))
            neginf_total += np.isneginf(flat).sum(axis=(0, 1))
            zero_total += (flat == 0).sum(axis=(0, 1))
            nan_pixel_map += np.isnan(block).sum(axis=0)
            masked = np.where(finite, flat, np.nan)
            with np.errstate(all="ignore"), _quiet():
                s_min[start:start + b] = np.nanmin(masked, axis=1)
                s_max[start:start + b] = np.nanmax(masked, axis=1)
                s_mean[start:start + b] = np.nanmean(masked, axis=1)
                s_std[start:start + b] = np.nanstd(masked, axis=1)
            for ch in range(c):
                vals = flat[..., ch][finite[..., ch]]
                if vals.size:
                    cnt[ch], mean[ch], m2[ch] = _merge(cnt[ch], mean[ch], m2[ch], vals.size,
                                                       vals.mean(), ((vals - vals.mean()) ** 2).sum())
                    gmin[ch] = min(gmin[ch], vals.min())
                    gmax[ch] = max(gmax[ch], vals.max())
                # correlation with the preceding sample (index order)
                cur = flat[..., ch]
                prv = np.vstack([prev[None, :, ch], cur[:-1]]) if prev is not None else \
                    np.vstack([np.full((1, h * w), np.nan), cur[:-1]])
                consec_corr[start:start + b, ch] = _row_corr(cur, prv)
            prev = flat[-1]
            # percentile subsample
            for i in range(b):
                if (start + i) % PCTL_SAMPLE_STEP == 0:
                    pct_samples.append(block[i, ::PCTL_PIXEL_STEP, ::PCTL_PIXEL_STEP, :]
                                       .reshape(-1, c).copy())
            if start % (CHUNK * 10) == 0:
                print(f"  images {start + b}/{n}  ({time.time() - t0:.0f}s)", flush=True)

    sub = np.concatenate(pct_samples, axis=0)
    channels = []
    std = np.sqrt(m2 / np.maximum(cnt, 1))
    for ch in range(c):
        v = sub[:, ch]
        v = v[np.isfinite(v)]
        pct = dict(zip([f"p{p}" for p in PERCENTILES], np.percentile(v, PERCENTILES))) if v.size else {}
        total = n * h * w
        nan_samples = int((s_nan[:, ch] > 0).sum())
        all_nan_samples = int((s_nan[:, ch] == h * w).sum())
        const_samples = int(((s_max[:, ch] == s_min[:, ch]) & (s_nan[:, ch] < h * w)).sum())
        all_zero = int((s_zero[:, ch] == h * w).sum())
        channels.append({
            "channel_index": ch,
            "declared_name_in_file": None,
            "dtype": "float32",
            "total_values": total,
            "finite_values": int(cnt[ch]),
            "nan_values": int(nan_total[ch]),
            "nan_fraction": float(nan_total[ch] / total),
            "pos_inf_values": int(posinf_total[ch]),
            "neg_inf_values": int(neginf_total[ch]),
            "zero_values": int(zero_total[ch]),
            "zero_fraction": float(zero_total[ch] / total),
            "min": float(gmin[ch]) if cnt[ch] else None,
            "max": float(gmax[ch]) if cnt[ch] else None,
            "mean": float(mean[ch]) if cnt[ch] else None,
            "std": float(std[ch]) if cnt[ch] else None,
            **{k: float(x) for k, x in pct.items()},
            "samples_with_any_nan": nan_samples,
            "samples_all_nan": all_nan_samples,
            "samples_constant_value": const_samples,
            "samples_all_zero": all_zero,
            "pixels_nan_in_every_sample": int((nan_pixel_map[..., ch] == n).sum()),
            "pixels_nan_in_any_sample": int((nan_pixel_map[..., ch] > 0).sum()),
            "median_consecutive_sample_corr": float(np.nanmedian(consec_corr[:, ch])),
        })

    # cross-channel correlation on the subsample
    corr = np.full((c, c), np.nan)
    for p in range(c):
        for q in range(c):
            m = np.isfinite(sub[:, p]) & np.isfinite(sub[:, q])
            if m.sum() > 10:
                corr[p, q] = np.corrcoef(sub[m, p], sub[m, q])[0, 1]

    # duplicates
    groups = defaultdict(list)
    for idx, digest in enumerate(hashes):
        groups[digest].append(idx)
    dup_groups = [g for g in groups.values() if len(g) > 1]

    # alignment plausibility: consecutive-image similarity within vs across storms
    alignment = None
    if labels_storm is not None and len(labels_storm) == n:
        same = np.zeros(n, dtype=bool)
        same[1:] = labels_storm[1:] == labels_storm[:-1]
        boundary = np.zeros(n, dtype=bool)
        boundary[1:] = ~same[1:]
        alignment = {}
        for ch in range(c):
            alignment[f"channel_{ch}"] = {
                "median_corr_within_same_storm": float(np.nanmedian(consec_corr[same, ch])),
                "median_corr_at_storm_boundary": float(np.nanmedian(consec_corr[boundary, ch])),
                "n_within": int(same.sum()), "n_boundary": int(boundary.sum()),
            }

    sample_rows = []
    for i in range(n):
        row = {"index": i, "sha_blake2b_128": hashes[i]}
        for ch in range(c):
            row.update({
                f"ch{ch}_nan": int(s_nan[i, ch]), f"ch{ch}_inf": int(s_inf[i, ch]),
                f"ch{ch}_zero": int(s_zero[i, ch]),
                f"ch{ch}_min": _py(s_min[i, ch]), f"ch{ch}_max": _py(s_max[i, ch]),
                f"ch{ch}_mean": _py(s_mean[i, ch]), f"ch{ch}_std": _py(s_std[i, ch]),
                f"ch{ch}_corr_prev": _py(consec_corr[i, ch]),
            })
        sample_rows.append(row)

    any_nonfinite = (s_nan + s_inf).sum(axis=1) > 0
    return {
        "shape": [n, h, w, c],
        "layout_interpretation": "N x H x W x C (channels-last); inferred from shape only",
        "channels": channels,
        "cross_channel_correlation_subsample": corr.tolist(),
        "percentile_subsample": {"every_nth_sample": PCTL_SAMPLE_STEP,
                                 "pixel_stride": PCTL_PIXEL_STEP, "values_per_channel": int(sub.shape[0])},
        "samples_with_any_nonfinite": int(any_nonfinite.sum()),
        "samples_fully_finite": int((~any_nonfinite).sum()),
        "samples_with_any_channel_all_nan": int((s_nan == h * w).any(axis=1).sum()),
        "samples_all_channels_all_nan": int((s_nan == h * w).all(axis=1).sum()),
        "exact_duplicate_groups": len(dup_groups),
        "exact_duplicate_samples_extra": int(sum(len(g) - 1 for g in dup_groups)),
        "exact_duplicate_examples": dup_groups[:20],
        "identical_channel_pairs_within_sample": dict(identical_channel_pairs),
        "alignment_similarity_check": alignment,
        "_sample_rows": sample_rows,
    }


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *exc):
        self._w.__exit__(*exc)


# --------------------------------------------------------------------------- #
# label inspection
# --------------------------------------------------------------------------- #
def inspect_labels(labels: np.ndarray) -> dict[str, Any]:
    n, k = labels.shape
    columns = []
    freq_rows = []
    for j in range(k):
        col = labels[:, j]
        types = Counter(type(v).__name__ for v in col)
        none_count = int(sum(v is None for v in col))
        values = col.tolist()
        counts = Counter(values)
        entry: dict[str, Any] = {
            "column_index": j, "declared_name_in_file": None,
            "python_types": dict(types), "count": n, "none_values": none_count,
            "n_unique": len(counts),
            "top_values": [[_py(v), c] for v, c in counts.most_common(10)],
        }
        numeric = all(isinstance(v, (int, float, np.integer, np.floating)) for v in values)
        if numeric:
            arr = np.asarray(values, dtype=float)
            entry.update({
                "kind": "numeric",
                "nan": int(np.isnan(arr).sum()), "inf": int(np.isinf(arr).sum()),
                "min": float(np.nanmin(arr)), "max": float(np.nanmax(arr)),
                "mean": float(np.nanmean(arr)), "std": float(np.nanstd(arr)),
                "median": float(np.nanmedian(arr)),
                "zero_count": int((arr == 0).sum()),
                "integer_valued_fraction": float(np.mean(arr == np.round(arr))),
                "decimal_places_max": int(max(len(repr(v).split(".")[1]) if "." in repr(v) else 0
                                              for v in values)),
            })
        else:
            strs = [str(v) for v in values]
            lengths = Counter(len(s) for s in strs)
            entry.update({
                "kind": "string",
                "empty_strings": int(sum(s.strip() == "" for s in strs)),
                "string_lengths": dict(lengths),
                "all_digits": bool(all(s.isdigit() for s in strs)),
            })
        columns.append(entry)
        for v, c in sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0]))):
            freq_rows.append({"column_index": j, "value": _py(v), "count": c,
                              "fraction": c / n})
    return {"shape": [n, k], "columns": columns, "_freq_rows": freq_rows}


def label_structure_checks(labels: np.ndarray) -> dict[str, Any]:
    """Evidence about what columns contain, without asserting their meaning."""
    n = labels.shape[0]
    c0 = labels[:, 0].astype(str)
    c1 = labels[:, 1].astype(str)
    c4 = labels[:, 4].astype(str)
    c2, c3, c5, c6, c7 = (labels[:, j].astype(float) for j in (2, 3, 5, 6, 7))
    out: dict[str, Any] = {}

    # column 4 parses as YYYYMMDDHH?
    parsed = []
    bad = []
    for i, s in enumerate(c4):
        try:
            parsed.append(datetime.strptime(s, "%Y%m%d%H"))
        except ValueError:
            parsed.append(None)
            bad.append(i)
    out["col4_parse_as_YYYYMMDDHH"] = {"parsed": n - len(bad), "failed": len(bad),
                                       "failed_examples": bad[:20]}
    ok = [p for p in parsed if p is not None]
    if ok:
        out["col4_parsed_range"] = [min(ok).isoformat(), max(ok).isoformat()]
        out["col4_hour_values"] = dict(Counter(p.hour for p in ok))
        out["col4_year_counts"] = dict(sorted(Counter(p.year for p in ok).items()))

    # column 1 format and consistency with column 0 and column 4
    out["col1_suffix_counts"] = dict(Counter(s[-1] for s in c1))
    out["col0_vs_col1_suffix"] = {f"{a}|{b}": v for (a, b), v in Counter(zip(c0, (s[-1] for s in c1))).items()}
    out["col1_ids_spanning_multiple_col0_values"] = int(sum(
        len(set(c0[c1 == sid])) > 1 for sid in np.unique(c1)))
    year_mismatch = sum(1 for s, p in zip(c1, parsed) if p is not None and s[:4].isdigit()
                        and abs(int(s[:4]) - p.year) > 1)
    out["col1_year_prefix_vs_col4_year_mismatch_gt1"] = int(year_mismatch)
    out["col1_year_prefix_vs_col4_year_differs"] = int(sum(
        1 for s, p in zip(c1, parsed) if p is not None and s[:4].isdigit() and int(s[:4]) != p.year))

    # grouping / ordering
    unique_ids, first_idx = np.unique(c1, return_index=True)
    contiguous = 0
    for sid in unique_ids:
        idx = np.flatnonzero(c1 == sid)
        contiguous += int(idx[-1] - idx[0] + 1 == idx.size)
    out["col1_unique"] = int(unique_ids.size)
    out["col1_groups_contiguous_in_file"] = contiguous
    per_id = Counter(c1)
    sizes = np.array(list(per_id.values()))
    out["records_per_col1_id"] = {"min": int(sizes.min()), "max": int(sizes.max()),
                                  "mean": float(sizes.mean()), "median": float(np.median(sizes))}
    out["col0_counts"] = dict(Counter(c0))
    out["col1_ids_per_col0"] = {b: int(len(set(c1[c0 == b]))) for b in sorted(set(c0))}

    # time ordering and steps within each id
    deltas = Counter()
    non_monotonic = 0
    dup_pairs = 0
    for sid in unique_ids:
        idx = np.flatnonzero(c1 == sid)
        times = [parsed[i] for i in idx]
        if any(t is None for t in times):
            continue
        for a, b in zip(times[:-1], times[1:]):
            hours = (b - a).total_seconds() / 3600
            deltas[hours] += 1
            if hours < 0:
                non_monotonic += 1
            if hours == 0:
                dup_pairs += 1
    out["col4_step_hours_within_col1_id"] = {str(k): v for k, v in sorted(deltas.items())}
    out["col4_non_monotonic_steps"] = non_monotonic
    out["duplicate_col1_col4_pairs"] = int(n - len(set(zip(c1, c4))))
    out["full_row_duplicates"] = int(n - len(set(map(tuple, labels.tolist()))))

    # numeric relationships (evidence only)
    out["corr_col5_col7"] = float(np.corrcoef(c5, c7)[0, 1])
    out["corr_col5_col6"] = float(np.corrcoef(c5, c6)[0, 1])
    out["corr_col6_col7"] = float(np.corrcoef(c6, c7)[0, 1])
    out["col6_zero_fraction_when_col5_lt_34"] = float(np.mean(c6[c5 < 34] == 0)) if (c5 < 34).any() else None
    out["col6_zero_fraction_when_col5_ge_34"] = float(np.mean(c6[c5 >= 34] == 0)) if (c5 >= 34).any() else None
    out["col5_multiple_of_5_fraction"] = float(np.mean(np.mod(c5, 5) == 0))
    out["col2_range_by_col0"] = {b: [float(c2[c0 == b].min()), float(c2[c0 == b].max())] for b in sorted(set(c0))}
    out["col3_range_by_col0"] = {b: [float(c3[c0 == b].min()), float(c3[c0 == b].max())] for b in sorted(set(c0))}
    out["col3_negative_values"] = int((c3 < 0).sum())
    return out


# --------------------------------------------------------------------------- #
# inventory
# --------------------------------------------------------------------------- #
def file_inventory(root: Path, hashed: set[Path], extra: list[Path]) -> list[dict[str, Any]]:
    rows = []
    targets = sorted([p for p in root.iterdir()], key=lambda p: p.name.lower()) + extra
    for path in targets:
        if not path.exists():
            rows.append({"path": str(path), "name": path.name, "kind": "missing"})
            continue
        if path.is_dir():
            files = [p for p in path.rglob("*") if p.is_file()]
            rows.append({"path": str(path.relative_to(root)) if root in path.parents else str(path),
                         "name": path.name, "kind": "directory", "size_bytes": sum(p.stat().st_size for p in files),
                         "file_count": len(files), "modified_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
                         "sha256": "", "role": ""})
            continue
        stat = path.stat()
        rows.append({
            "path": str(path.relative_to(root)) if root in path.parents else str(path),
            "name": path.name, "kind": "file", "size_bytes": stat.st_size, "file_count": 1,
            "modified_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(timespec="seconds"),
            "sha256": sha256(path) if path in hashed else "",
            "role": "",
        })
    roles = {
        "Cyclone_Images.h5": "image dataset under inspection (read-only)",
        "Cyclone_Labels h5.npy": "label array under inspection (read-only)",
        "Patent.pdf": "reference document (outside project root)",
        "78b4b0_Best_Tracks__Data__1982-2026_.xlsx": "existing source: IMD best track",
        "ibtracs.NI.list.v04r01.csv": "existing source: IBTrACS NI",
        "0307249.1.1.tar.gz": "existing source: ADT-HURSAT archive",
        "ibtracs_v04r01_src_c20261030.tar.gz": "existing source archive (IBTrACS sources)",
    }
    for row in rows:
        row["role"] = roles.get(row["name"], row.get("role", ""))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in row.items()})


# --------------------------------------------------------------------------- #
# duplicate structure, non-finite samples, patent comparison
# --------------------------------------------------------------------------- #
def duplicate_structure(image_hashes: list[str], labels: np.ndarray) -> dict[str, Any]:
    n = len(image_hashes)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, digest in enumerate(image_hashes):
        groups[digest].append(i)
    label_groups: dict[tuple, list[int]] = defaultdict(list)
    for i, row in enumerate(map(tuple, labels.tolist())):
        label_groups[row].append(i)
    out: dict[str, Any] = {"n_rows": n, "unique_images": len(groups),
                           "unique_label_rows": len(label_groups)}
    half = n // 2
    if n % 2 or not half:
        return out
    img_half = sum(image_hashes[i] == image_hashes[i + half] for i in range(half))
    lab_half = sum(tuple(labels[i]) == tuple(labels[i + half]) for i in range(half))
    pairs = [g for g in groups.values() if len(g) > 1]
    out["second_half_is_copy_of_first_half"] = {
        "half_size": half, "image_matches": int(img_half), "label_matches": int(lab_half),
        "exact": bool(img_half == half and lab_half == half)}
    out["all_image_duplicates_are_i_and_i_plus_half"] = bool(
        all(len(g) == 2 and g[1] - g[0] == half for g in pairs))
    out["image_duplicate_pairs_with_identical_label_rows"] = int(
        sum(len(g) == 2 and tuple(labels[g[0]]) == tuple(labels[g[1]]) for g in pairs))
    first = labels[:half]
    ids = first[:, 1].astype(str)
    stamps = first[:, 4].astype(str)
    try:
        times = [datetime.strptime(s, "%Y%m%d%H") for s in stamps]
    except ValueError:
        return out
    steps: Counter = Counter()
    non_increasing = 0
    contiguous = 0
    uniq = np.unique(ids)
    for sid in uniq:
        idx = np.flatnonzero(ids == sid)
        contiguous += int(idx[-1] - idx[0] + 1 == idx.size)
        for a, b in zip(idx[:-1], idx[1:]):
            hours = (times[b] - times[a]).total_seconds() / 3600
            steps[hours] += 1
            non_increasing += int(hours <= 0)
    out["first_half"] = {
        "unique_col1_ids": int(uniq.size),
        "col1_groups_contiguous": contiguous,
        "non_increasing_col4_steps_within_col1_id": non_increasing,
        "duplicate_col1_col4_pairs": int(half - len(set(zip(ids, stamps)))),
        "col4_step_hours_within_col1_id": {str(k): v for k, v in sorted(steps.items())},
        "col0_counts": dict(Counter(first[:, 0].astype(str))),
        "col4_year_counts": dict(sorted(Counter(t.year for t in times).items())),
    }
    return out


PATENT_COMPATIBILITY = [
    {"item": "sample count", "patent": "21,076 samples",
     "dataset": "21,076 rows; only 10,538 unique (rows 10538-21075 are exact copies of rows 0-10537)",
     "status": "partial mismatch"},
    {"item": "image dimensions", "patent": "128 x 128", "dataset": "128 x 128 (N,H,W,C layout by shape)",
     "status": "match"},
    {"item": "channel count", "patent": "4", "dataset": "4", "status": "match"},
    {"item": "data type", "patent": "float32",
     "dataset": "float32 storage, but every finite value is an integer in 0-255 (8-bit quantised, no units/scale metadata)",
     "status": "match on dtype; physical units undocumented"},
    {"item": "channel identities", "patent": "IR, WV, MW, satellite/environmental channel",
     "dataset": "no channel names, attributes or dimension scales in the file", "status": "not verifiable"},
    {"item": "SST and atmospheric wind/environmental fields as separate modalities",
     "patent": "listed as modalities in description", "dataset": "not present as separate arrays",
     "status": "missing"},
    {"item": "observation-quality metadata (age, coverage, viewing geometry, contamination, sensor flags, acquisition status)",
     "patent": "inputs to q_m = Q_m(x_m, a_m)", "dataset": "none present", "status": "missing"},
    {"item": "per-modality observation time (a_m = t_prediction - t_observation)",
     "patent": "required for staleness quality term", "dataset": "at most one timestamp-like value per sample (label col 4), none per channel",
     "status": "missing"},
    {"item": "intensity labels / centre location / cyclone ID / times",
     "patent": "Section G states the HDF5 lacks them and that no target labels or temporal metadata exist",
     "dataset": "HDF5 alone lacks them; the companion .npy has columns consistent with basin, storm ID, lon, lat, YYYYMMDDHH time, wind-like and pressure-like values (semantics unconfirmed)",
     "status": "patent text inconsistent with label file"},
    {"item": "rapid-intensification label", "patent": "RI risk output", "dataset": "no explicit RI column",
     "status": "missing (derivable only after column semantics are confirmed)"},
    {"item": "uncertainty / reliability labels", "patent": "L_reliability, L_uncertainty terms",
     "dataset": "none", "status": "missing (patent allows pseudo-labels via controlled degradation)"},
    {"item": "temporal sequences", "patent": "temporal model over h_t",
     "dataset": "first half is grouped by storm and time-ordered; step mostly 3 h with irregular gaps up to 279 h",
     "status": "usable with gap handling"},
    {"item": "missing-modality cases", "patent": "missing at modality/channel level",
     "dataset": "channel 3 is all-NaN in 6 unique samples; 5 unique samples have channel 3 all 0 with row 127 = +inf",
     "status": "present (small)"},
    {"item": "basin coverage vs existing project", "patent": "no basin specified",
     "dataset": "ATLN, EPAC, WPAC only; no North Indian Ocean samples, so no overlap with the IMD / IBTrACS-NI pipeline",
     "status": "project-level mismatch"},
]


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=IMAGES_PATH)
    parser.add_argument("--labels", type=Path, default=LABELS_PATH)
    parser.add_argument("--patent", type=Path, default=PROJECT_ROOT.parent / "Patent.pdf")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    before = {str(p): file_state(p) for p in (args.images, args.labels)}
    print("hashing source files ...", flush=True)
    hashes = {str(p): sha256(p) for p in (args.images, args.labels)}

    print("reading labels ...", flush=True)
    labels, npy_info = load_object_npy(args.labels)
    label_report = inspect_labels(labels)
    structure = label_structure_checks(labels)

    print("describing HDF5 ...", flush=True)
    h5_desc = describe_h5(args.images)
    datasets = [o for o in h5_desc["objects"] if o["kind"] == "dataset"]
    image_reports = {}
    for d in datasets:
        if len(d["shape"]) == 4:
            print(f"scanning {d['name']} ...", flush=True)
            storm = labels[:, 1].astype(str) if labels.shape[0] == d["shape"][0] else None
            image_reports[d["name"]] = scan_images(args.images, d["name"], storm)

    after = {str(p): file_state(p) for p in (args.images, args.labels)}

    # ---- CSV outputs
    channel_rows = []
    sample_rows = []
    for name, rep in image_reports.items():
        for ch in rep["channels"]:
            channel_rows.append({"dataset": name, **ch})
        sample_rows = rep.pop("_sample_rows")
    write_csv(args.output_dir / "channel_statistics.csv", channel_rows)
    write_csv(args.output_dir / "sample_statistics.csv", sample_rows)

    dup_struct = duplicate_structure([r["sha_blake2b_128"] for r in sample_rows], labels)
    n_channels = datasets[0]["shape"][3] if datasets else 0
    half = len(sample_rows) // 2
    nonfinite = []
    for r in sample_rows:
        chans = {f"ch{c}": {"nan": r[f"ch{c}_nan"], "inf": r[f"ch{c}_inf"]}
                 for c in range(n_channels) if r[f"ch{c}_nan"] or r[f"ch{c}_inf"]}
        if chans:
            idx = r["index"]
            nonfinite.append({"index": idx,
                              "copy_of_index": idx - half if idx >= half else None,
                              "label_row": _py(labels[idx].tolist()), "channels": chans})

    label_rows = []
    for col in label_report["columns"]:
        row = {k: v for k, v in col.items()}
        label_rows.append(row)
    write_csv(args.output_dir / "label_statistics.csv", label_rows)
    write_csv(args.output_dir / "label_value_frequencies.csv", label_report.pop("_freq_rows"))

    inventory = file_inventory(PROJECT_ROOT, {args.images, args.labels}, [args.patent])
    write_csv(args.output_dir / "file_inventory.csv", inventory)

    n_images = datasets[0]["shape"][0] if datasets else None
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {
            "images": {"path": str(args.images), "sha256": hashes[str(args.images)], **before[str(args.images)]},
            "labels": {"path": str(args.labels), "sha256": hashes[str(args.labels)], **before[str(args.labels)]},
        },
        "originals_unchanged_during_run": before == after,
        "hdf5_structure": h5_desc,
        "images": image_reports,
        "labels": {"npy": npy_info, **label_report, "structure_checks": structure},
        "duplicate_structure": dup_struct,
        "nonfinite_samples": nonfinite,
        "patent_compatibility": PATENT_COMPATIBILITY,
        "alignment": {
            "image_samples": n_images,
            "label_rows": int(labels.shape[0]),
            "counts_match": n_images == labels.shape[0],
            "explicit_join_key_in_hdf5": False,
            "note": "The HDF5 file contains no index, ID or timestamp dataset/attribute, so "
                    "image-label correspondence can only be assumed positionally. "
                    "alignment_similarity_check gives indirect evidence only.",
        },
    }
    out = args.output_dir / "dataset_summary.json"
    out.write_text(json.dumps(_py(summary), indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
