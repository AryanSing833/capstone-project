"""Channel-level and spatial missingness masks for the deduplicated images.

Decision recorded 2026-11-26 (project owner): samples with a broken channel 3
are NOT deleted. Valid channels are preserved, channel 3 is marked unavailable,
and channel-level plus spatial missingness masks are generated so that these
samples can later be used for missing-modality and reliability evaluation.

Nothing in the image or label files is changed. Masks are written to a new file.

Rules (applied to every channel of every sample, not only channel 3):
    pixel invalid      <=> value is NaN or +/-inf
    channel unavailable <=> the channel has at least one non-finite pixel AND
                            its finite pixels are all one constant value
                            (all-NaN, or a fill value plus a non-finite stripe)
    channel partially missing <=> some non-finite pixels, finite pixels vary
A channel that is unavailable has ALL its pixels marked invalid in the spatial
mask, because the remaining finite values are fill values, not observations.
Constant finite values are recorded so this decision can be audited.

Outputs:
    data/processed/cyclone_channel_masks.h5
        /channel_available        (N, C) bool
        /channel_status           (N, C) uint8   0 ok, 1 partial, 2 unavailable
        /nonfinite_pixel_count    (N, C) int32
        /spatial_mask_index       (K,)   int64   retained indices with any invalid pixel
        /spatial_valid_mask       (K, H, W, C) bool  True = valid observed pixel
        /original_index           (N,)   int64
    outputs/inspection/broken_channel3_indices.csv
    outputs/inspection/missing_channel_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np

from src.inspect_cyclone_h5 import _py, file_state, load_object_npy, sha256
from src.preprocessing import validate_labels as vl

MASKS_PATH = vl.PROCESSED_DIR / "cyclone_channel_masks.h5"
INDICES_CSV = "broken_channel3_indices.csv"
REPORT_NAME = "missing_channel_report.json"
DATASET = "Images"
CHUNK = 256
STATUS_OK, STATUS_PARTIAL, STATUS_UNAVAILABLE = 0, 1, 2
STATUS_NAMES = {STATUS_OK: "ok", STATUS_PARTIAL: "partial", STATUS_UNAVAILABLE: "unavailable"}


def classify_channel(x: np.ndarray) -> dict[str, Any]:
    """Classify one (H, W) channel. Never modifies ``x``."""
    nan = np.isnan(x)
    inf = np.isinf(x)
    bad = nan | inf
    n_bad = int(bad.sum())
    finite = x[~bad]
    info: dict[str, Any] = {"nan": int(nan.sum()), "pos_inf": int(np.isposinf(x).sum()),
                            "neg_inf": int(np.isneginf(x).sum()), "nonfinite": n_bad,
                            "finite": int(finite.size)}
    if n_bad == 0:
        info["status"] = STATUS_OK
        return info
    rows = np.flatnonzero(bad.any(axis=1))
    cols = np.flatnonzero(bad.any(axis=0))
    info["nonfinite_rows"] = rows.tolist() if rows.size < x.shape[0] else "all"
    info["nonfinite_cols"] = cols.tolist() if cols.size < x.shape[1] else "all"
    info["nonfinite_full_rows"] = np.flatnonzero(bad.all(axis=1)).tolist()
    info["nonfinite_full_cols"] = np.flatnonzero(bad.all(axis=0)).tolist()
    if finite.size == 0:
        info.update(status=STATUS_UNAVAILABLE, pattern="all pixels NaN/inf",
                    finite_constant_value=None)
    elif np.all(finite == finite[0]):
        info.update(status=STATUS_UNAVAILABLE,
                    pattern="non-finite stripe; all finite pixels are one constant (fill) value",
                    finite_constant_value=float(finite[0]))
    else:
        info.update(status=STATUS_PARTIAL, pattern="non-finite pixels inside a varying field",
                    finite_min=float(finite.min()), finite_max=float(finite.max()))
    return info


def scan(images_path: Path, chunk: int = CHUNK, log: Callable | None = None):
    with h5py.File(images_path, "r") as handle:
        dset = handle[DATASET]
        n, h, w, c = dset.shape
        status = np.zeros((n, c), dtype=np.uint8)
        nonfinite = np.zeros((n, c), dtype=np.int32)
        const_finite = np.zeros((n, c), dtype=bool)  # finite part constant (audit only)
        details: dict[int, dict[int, dict[str, Any]]] = {}
        spatial: dict[int, np.ndarray] = {}
        for start in range(0, n, chunk):
            block = dset[start:start + chunk]
            bad = ~np.isfinite(block)
            counts = bad.reshape(block.shape[0], -1, c).sum(axis=1)
            nonfinite[start:start + block.shape[0]] = counts
            flat = block.reshape(block.shape[0], -1, c)
            fmin = np.where(bad.reshape(flat.shape), np.inf, flat).min(axis=1)
            fmax = np.where(bad.reshape(flat.shape), -np.inf, flat).max(axis=1)
            const_finite[start:start + block.shape[0]] = fmin == fmax
            for i in np.flatnonzero(counts.any(axis=1)):
                k = start + int(i)
                details[k] = {}
                valid = np.isfinite(block[i])
                for ch in np.flatnonzero(counts[i]):
                    info = classify_channel(block[i, ..., ch])
                    status[k, ch] = info["status"]
                    details[k][int(ch)] = info
                    if info["status"] == STATUS_UNAVAILABLE:
                        valid[..., ch] = False
                spatial[k] = valid
            if log and (start // chunk) % 10 == 0:
                log(f"  scanned {min(start + chunk, n)}/{n}")
        index = handle["original_index"][...] if "original_index" in handle else np.arange(n)
    return {"shape": (n, h, w, c), "status": status, "nonfinite": nonfinite,
            "const_finite": const_finite, "details": details, "spatial": spatial,
            "original_index": np.asarray(index, dtype=np.int64)}


def neighbour_context(k: int, ids: np.ndarray, times, status: np.ndarray, ch: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, j in (("previous", k - 1), ("next", k + 1)):
        if 0 <= j < ids.size and ids[j] == ids[k]:
            out[f"{name}_same_storm_index"] = j
            out[f"{name}_hours_apart"] = abs((times[j] - times[k]).total_seconds()) / 3600
            out[f"{name}_ch{ch}_status"] = STATUS_NAMES[int(status[j, ch])]
        else:
            out[f"{name}_same_storm_index"] = ""
    return out


def run(images_path: Path = vl.IMAGES_UNIQUE, labels_path: Path = vl.LABELS_UNIQUE,
        masks_path: Path = MASKS_PATH, report_dir: Path = vl.REPORT_DIR,
        split_path: Path | None = None, force: bool = False, chunk: int = CHUNK,
        log: Callable | None = print) -> dict[str, Any]:
    log = log or (lambda *_: None)
    report_dir = Path(report_dir)
    if Path(masks_path).exists() and not force:
        raise FileExistsError(f"refusing to overwrite {masks_path}; pass --force")
    report_dir.mkdir(parents=True, exist_ok=True)
    Path(masks_path).parent.mkdir(parents=True, exist_ok=True)

    state_before = {str(p): file_state(Path(p)) for p in (images_path, labels_path)}
    sha_before = {str(p): sha256(Path(p)) for p in (images_path, labels_path)}
    labels, _ = load_object_npy(Path(labels_path))
    res = scan(Path(images_path), chunk, log)
    n, h, w, c = res["shape"]
    if labels.shape[0] != n:
        raise ValueError("image / label row counts differ; alignment cannot be assumed")
    ids = labels[:, vl.ID_COL].astype(str)
    times = vl.parse_times(labels[:, vl.TIME_COL])
    split = {}
    if split_path and Path(split_path).exists():
        with Path(split_path).open(newline="") as handle:
            split = {int(r["retained_index"]): r["split"] for r in csv.DictReader(handle)}

    status, details = res["status"], res["details"]
    available = status != STATUS_UNAVAILABLE
    spatial_idx = np.array(sorted(res["spatial"]), dtype=np.int64)
    spatial = (np.stack([res["spatial"][k] for k in spatial_idx]) if spatial_idx.size
               else np.zeros((0, h, w, c), dtype=bool))

    tmp = Path(str(masks_path) + ".partial")
    with h5py.File(tmp, "w") as out:
        out.create_dataset("channel_available", data=available)
        out.create_dataset("channel_status", data=status)
        out.create_dataset("nonfinite_pixel_count", data=res["nonfinite"])
        out.create_dataset("spatial_mask_index", data=spatial_idx)
        out.create_dataset("spatial_valid_mask", data=spatial, compression="gzip")
        out.create_dataset("original_index", data=res["original_index"])
        out.attrs["source_images"] = str(images_path)
        out.attrs["source_images_sha256"] = sha_before[str(images_path)]
        out.attrs["channel_status_codes"] = json.dumps(STATUS_NAMES)
        out.attrs["spatial_mask_note"] = ("Only samples listed in spatial_mask_index have a stored "
                                          "spatial mask; every other sample is fully valid.")
        out.attrs["channel_names"] = "unverified; see docs/CHANNEL_MAPPING_VERIFICATION.md"
        out.attrs["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    os.replace(tmp, masks_path)

    rows = []
    for k in sorted(details):
        for ch, info in sorted(details[k].items()):
            row = {
                "retained_index": k, "original_index": int(res["original_index"][k]),
                "duplicate_original_index": int(res["original_index"][k]) + n
                if res["original_index"][k] + n < 2 * n else "",
                "storm_id": ids[k], "timestamp_raw": labels[k, vl.TIME_COL], "basin": labels[k, vl.BASIN_COL],
                "split_chronological": split.get(k, ""), "channel": ch,
                "channel_status": STATUS_NAMES[info["status"]], "pattern": info.get("pattern", ""),
                "nan_pixels": info["nan"], "pos_inf_pixels": info["pos_inf"],
                "neg_inf_pixels": info["neg_inf"], "finite_pixels": info["finite"],
                "finite_constant_value": info.get("finite_constant_value", ""),
                "nonfinite_full_rows": ";".join(map(str, info.get("nonfinite_full_rows", []))),
                "valid_pixels_in_spatial_mask": int(res["spatial"][k][..., ch].sum()),
                "other_channels_status": ";".join(f"{j}:{STATUS_NAMES[int(status[k, j])]}"
                                                  for j in range(c) if j != ch),
                **neighbour_context(k, ids, times, status, ch),
            }
            rows.append(row)
    csv_path = report_dir / INDICES_CSV
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fields = list(dict.fromkeys(key for r in rows for key in r))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # audit: channels with a constant finite field but no non-finite pixels
    const_no_bad = [(int(i), int(j)) for i, j in zip(*np.nonzero(res["const_finite"]))
                    if res["nonfinite"][i, j] == 0]
    state_after = {str(p): file_state(Path(p)) for p in (images_path, labels_path)}
    sha_after = {str(p): sha256(Path(p)) for p in (images_path, labels_path)}
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs_unchanged": state_before == state_after and sha_before == sha_after,
        "rules": {"pixel_invalid": "NaN or +/-inf",
                  "channel_unavailable": "has non-finite pixels and finite pixels are constant",
                  "channel_partial": "has non-finite pixels and finite pixels vary"},
        "samples": n,
        "samples_with_any_nonfinite": len(details),
        "channel_status_counts": {f"ch{j}": {STATUS_NAMES[s]: int((status[:, j] == s).sum())
                                             for s in STATUS_NAMES} for j in range(c)},
        "affected": rows,
        "channels_constant_without_nonfinite": const_no_bad,
        "masks_file": {"path": str(masks_path), "sha256": sha256(Path(masks_path))},
        "indices_csv": str(csv_path),
        "not_done": ["deletion", "imputation", "zero-filling", "editing of image values"],
    }
    (report_dir / REPORT_NAME).write_text(json.dumps(_py(report), indent=2), encoding="utf-8")
    if not report["inputs_unchanged"]:
        raise RuntimeError("input files changed during the run")
    log(f"wrote {masks_path}, {csv_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, default=vl.IMAGES_UNIQUE)
    parser.add_argument("--labels", type=Path, default=vl.LABELS_UNIQUE)
    parser.add_argument("--masks", type=Path, default=MASKS_PATH)
    parser.add_argument("--report-dir", type=Path, default=vl.REPORT_DIR)
    parser.add_argument("--split", type=Path, default=vl.PROCESSED_DIR / "cyclone_split_chronological.csv")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    report = run(args.images, args.labels, args.masks, args.report_dir, args.split, force=args.force)
    print(json.dumps(_py({k: report[k] for k in ("inputs_unchanged", "samples_with_any_nonfinite",
                                                 "channel_status_counts",
                                                 "channels_constant_without_nonfinite")}), indent=2))


if __name__ == "__main__":
    main()
