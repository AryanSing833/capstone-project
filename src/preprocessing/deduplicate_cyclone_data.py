"""Create a deduplicated, alignment-preserving copy of the cyclone dataset.

Inputs (opened read-only, never modified):
    Cyclone_Images.h5          dataset /Images, shape (N, H, W, C)
    "Cyclone_Labels h5.npy"    object array, shape (N, K)

Duplicate rule: a row is a duplicate only when BOTH its image bytes and its
label row are identical to an earlier row. Hash matches are re-verified by a
direct byte / value comparison before any row is excluded. The first
occurrence is retained. Every original row appears in the mapping file, so no
sample is discarded silently. Image-only or label-only matches are reported as
conflicts and are NOT treated as duplicates.

No resizing, normalisation, NaN/inf handling, cleaning or reordering is done.
Retained rows are copied byte-for-byte in their original order.

Outputs:
    data/processed/cyclone_images_unique.h5    /Images, /original_index
    data/processed/cyclone_labels_unique.npy   same columns, retained rows
    outputs/inspection/duplicate_mapping.csv
    outputs/inspection/deduplication_report.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np

from src.inspect_cyclone_h5 import _py, file_state, load_object_npy, sha256

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGES_PATH = PROJECT_ROOT / "Cyclone_Images.h5"
LABELS_PATH = PROJECT_ROOT / "Cyclone_Labels h5.npy"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "outputs" / "inspection"
DATASET = "Images"
CHUNK = 256
UNIQUE_IMAGES_NAME = "cyclone_images_unique.h5"
UNIQUE_LABELS_NAME = "cyclone_labels_unique.npy"

STATUS_UNIQUE = "unique"
STATUS_RETAINED = "retained_has_duplicates"
STATUS_EXCLUDED = "duplicate_excluded"


# --------------------------------------------------------------------------- #
# canonical comparison helpers
# --------------------------------------------------------------------------- #
def _canon(value: Any) -> tuple:
    """Type-aware canonical form; floats compared bit-exactly via hex."""
    if isinstance(value, bool) or value is None:
        return (type(value).__name__, repr(value))
    if isinstance(value, (float, np.floating)):
        return ("float", float(value).hex())
    if isinstance(value, (int, np.integer)):
        return ("int", int(value))
    if isinstance(value, (str, np.str_)):
        return ("str", str(value))
    return (type(value).__name__, repr(value))


def canonical_row(row) -> tuple:
    return tuple(_canon(v) for v in row)


def label_digest(row) -> str:
    return hashlib.blake2b(repr(canonical_row(row)).encode("utf-8"), digest_size=16).hexdigest()


def image_digest(image: np.ndarray) -> str:
    return hashlib.blake2b(np.ascontiguousarray(image).tobytes(), digest_size=16).hexdigest()


def _read_rows(dset, idx) -> np.ndarray:
    """Read rows ``idx`` (any order) from an HDF5 dataset along axis 0."""
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        return np.empty((0,) + tuple(dset.shape[1:]), dtype=dset.dtype)
    if np.all(np.diff(idx) == 1):
        return dset[int(idx[0]):int(idx[-1]) + 1]
    uniq, inverse = np.unique(idx, return_inverse=True)
    return dset[uniq.tolist()][inverse]


# --------------------------------------------------------------------------- #
# steps
# --------------------------------------------------------------------------- #
def hash_images(path: Path, chunk: int = CHUNK, log: Callable | None = None):
    hashes: list[str] = []
    nonfinite: list[list[int]] = []
    with h5py.File(path, "r") as handle:
        dset = handle[DATASET]
        meta = {"dataset": DATASET, "shape": list(dset.shape), "dtype": str(dset.dtype),
                "chunks": dset.chunks, "compression": dset.compression}
        n = dset.shape[0]
        t0 = time.time()
        for start in range(0, n, chunk):
            block = dset[start:start + chunk]
            bad = ~np.isfinite(block)
            bad_channels = bad.reshape(block.shape[0], -1, block.shape[-1]).any(axis=1)
            for i in range(block.shape[0]):
                hashes.append(image_digest(block[i]))
                nonfinite.append([int(c) for c in np.flatnonzero(bad_channels[i])])
            if log and (start // chunk) % 10 == 0:
                log(f"  hashed {min(start + chunk, n)}/{n} ({time.time() - t0:.0f}s)")
    return hashes, nonfinite, meta


def find_duplicates(image_hashes: list[str], label_hashes: list[str]):
    if len(image_hashes) != len(label_hashes):
        raise ValueError("image and label counts differ")
    first: dict[tuple[str, str], int] = {}
    source: list[int | None] = []
    labels_per_image: dict[str, set] = defaultdict(set)
    images_per_label: dict[str, set] = defaultdict(set)
    for i, key in enumerate(zip(image_hashes, label_hashes)):
        source.append(first.get(key))
        first.setdefault(key, i)
        labels_per_image[key[0]].add(key[1])
        images_per_label[key[1]].add(key[0])
    stats = {
        "rows": len(source),
        "unique_pairs": len(first),
        "duplicate_rows": int(sum(s is not None for s in source)),
        "unique_images": len(labels_per_image),
        "unique_label_rows": len(images_per_label),
        "identical_image_with_different_labels_groups": int(
            sum(len(v) > 1 for v in labels_per_image.values())),
        "identical_label_row_with_different_images_groups": int(
            sum(len(v) > 1 for v in images_per_label.values())),
    }
    return source, stats


def verify_duplicates(path: Path, labels: np.ndarray, source: list, chunk: int = CHUNK) -> dict:
    dups = np.array([i for i, s in enumerate(source) if s is not None], dtype=np.int64)
    img_bad: list[int] = []
    lab_bad: list[int] = []
    with h5py.File(path, "r") as handle:
        dset = handle[DATASET]
        for k in range(0, dups.size, chunk):
            idx = dups[k:k + chunk]
            src = np.array([source[i] for i in idx], dtype=np.int64)
            a = _read_rows(dset, idx)
            b = _read_rows(dset, src)
            for j, (i, s) in enumerate(zip(idx.tolist(), src.tolist())):
                if a[j].tobytes() != b[j].tobytes():
                    img_bad.append(i)
                if canonical_row(labels[i]) != canonical_row(labels[s]):
                    lab_bad.append(i)
    return {"duplicates_checked": int(dups.size), "method": "direct byte comparison of image "
            "arrays and type-aware value comparison of label rows",
            "image_byte_mismatches": img_bad, "label_value_mismatches": lab_bad,
            "passed": not img_bad and not lab_bad}


def build_mapping(source: list):
    retained = [i for i, s in enumerate(source) if s is None]
    new_index = {o: k for k, o in enumerate(retained)}
    has_copies = {s for s in source if s is not None}
    rows = []
    for i, s in enumerate(source):
        if s is None:
            rows.append({"original_index": i, "retained_index": new_index[i],
                         "duplicate_status": STATUS_RETAINED if i in has_copies else STATUS_UNIQUE,
                         "duplicate_source_index": ""})
        else:
            rows.append({"original_index": i, "retained_index": new_index[s],
                         "duplicate_status": STATUS_EXCLUDED, "duplicate_source_index": s})
    return rows, retained


def write_unique(images_path: Path, labels: np.ndarray, retained: list[int], out_h5: Path,
                 out_npy: Path, provenance: dict[str, str], chunk: int = CHUNK) -> None:
    tmp_h5 = out_h5.with_name(out_h5.name + ".partial")
    tmp_npy = out_npy.with_name(out_npy.name + ".partial")
    ret = np.asarray(retained, dtype=np.int64)
    with h5py.File(images_path, "r") as src, h5py.File(tmp_h5, "w") as dst:
        dset = src[DATASET]
        out = dst.create_dataset(DATASET, shape=(ret.size,) + tuple(dset.shape[1:]), dtype=dset.dtype)
        for k in range(0, ret.size, chunk):
            idx = ret[k:k + chunk]
            out[k:k + idx.size] = _read_rows(dset, idx)
        dst.create_dataset("original_index", data=ret)
        dst.attrs["description"] = ("Deduplicated copy of /Images. Rows copied byte-for-byte in "
                                    "original order; no resizing, normalisation, cleaning or "
                                    "NaN/inf handling.")
        dst.attrs["duplicate_rule"] = "identical image bytes AND identical label row; first kept"
        dst.attrs["channel_names"] = "undocumented in source; not assigned"
        dst.attrs["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for key, value in provenance.items():
            dst.attrs[key] = value
    unique_labels = labels[ret]
    with tmp_npy.open("wb") as handle:
        np.save(handle, unique_labels, allow_pickle=True)
    os.replace(tmp_h5, out_h5)
    os.replace(tmp_npy, out_npy)


def verify_output(images_path: Path, labels: np.ndarray, out_h5: Path, out_npy: Path,
                  retained: list[int], chunk: int = CHUNK) -> dict:
    ret = np.asarray(retained, dtype=np.int64)
    unique_labels, _ = load_object_npy(out_npy)
    labels_shape_ok = tuple(unique_labels.shape) == (ret.size, labels.shape[1])
    label_mismatch = [k for k, (a, b) in enumerate(zip(unique_labels.tolist(), labels[ret].tolist()))
                      if canonical_row(a) != canonical_row(b)] if labels_shape_ok else ["shape"]
    image_mismatch: list[int] = []
    image_hashes: list[str] = []
    with h5py.File(images_path, "r") as src, h5py.File(out_h5, "r") as dst:
        dset, out = src[DATASET], dst[DATASET]
        shape_ok = tuple(out.shape) == (ret.size,) + tuple(dset.shape[1:]) and out.dtype == dset.dtype
        index_ok = bool(np.array_equal(dst["original_index"][...], ret))
        if shape_ok:
            for k in range(0, ret.size, chunk):
                a = out[k:k + chunk]
                b = _read_rows(dset, ret[k:k + chunk])
                for j in range(a.shape[0]):
                    if a[j].tobytes() != b[j].tobytes():
                        image_mismatch.append(k + j)
                    image_hashes.append(image_digest(a[j]))
    pairs = set(zip(image_hashes, (label_digest(r) for r in unique_labels.tolist())))
    result = {
        "rows": int(ret.size),
        "image_shape_dtype_match": bool(shape_ok),
        "label_shape_match": bool(labels_shape_ok),
        "original_index_dataset_matches": index_ok,
        "image_rows_not_byte_identical_to_source": image_mismatch,
        "label_rows_not_identical_to_source": label_mismatch,
        "duplicate_pairs_remaining": int(ret.size - len(pairs)) if shape_ok else None,
        "distinct_images_in_output": len(set(image_hashes)),
    }
    result["passed"] = bool(shape_ok and labels_shape_ok and index_ok and not image_mismatch
                            and not label_mismatch and result["duplicate_pairs_remaining"] == 0)
    return result


# --------------------------------------------------------------------------- #
def run(images_path: Path = IMAGES_PATH, labels_path: Path = LABELS_PATH,
        processed_dir: Path = PROCESSED_DIR, report_dir: Path = REPORT_DIR,
        force: bool = False, chunk: int = CHUNK, hash_originals: bool = True,
        log: Callable | None = print) -> dict[str, Any]:
    log = log or (lambda *_: None)
    out_h5 = processed_dir / UNIQUE_IMAGES_NAME
    out_npy = processed_dir / UNIQUE_LABELS_NAME
    mapping_path = report_dir / "duplicate_mapping.csv"
    report_path = report_dir / "deduplication_report.json"
    outputs = {out_h5.resolve(), out_npy.resolve(), mapping_path.resolve(), report_path.resolve()}
    if {images_path.resolve(), labels_path.resolve()} & outputs:
        raise ValueError("output path collides with an input file")
    existing = [str(p) for p in (out_h5, out_npy) if p.exists()]
    if existing and not force:
        raise FileExistsError(f"refusing to overwrite {existing}; pass --force")
    processed_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    inputs = (images_path, labels_path)
    state_before = {str(p): file_state(p) for p in inputs}
    sha_before = {str(p): sha256(p) for p in inputs} if hash_originals else {}
    log("loading labels ...")
    labels, npy_info = load_object_npy(labels_path)
    if labels.ndim != 2:
        raise ValueError(f"expected 2-D label array, got {labels.shape}")
    log("hashing images ...")
    image_hashes, nonfinite, image_meta = hash_images(images_path, chunk, log)
    if image_meta["shape"][0] != labels.shape[0]:
        raise ValueError(f"{image_meta['shape'][0]} images vs {labels.shape[0]} labels: "
                         "positional alignment cannot be assumed; stopping")
    label_hashes = [label_digest(r) for r in labels.tolist()]
    source, dup_stats = find_duplicates(image_hashes, label_hashes)
    log(f"candidate duplicates: {dup_stats['duplicate_rows']}; verifying bytes ...")
    byte_check = verify_duplicates(images_path, labels, source, chunk)
    if not byte_check["passed"]:
        raise RuntimeError(f"hash match without byte match: {byte_check}")
    mapping, retained = build_mapping(source)

    n = len(source)
    half = n // 2
    half_structure = bool(n % 2 == 0 and half > 0
                          and all(source[i] is None for i in range(half))
                          and all(source[i] == i - half for i in range(half, n)))

    provenance = {
        "source_images_file": images_path.name, "source_labels_file": labels_path.name,
        "source_images_sha256": sha_before.get(str(images_path), ""),
        "source_labels_sha256": sha_before.get(str(labels_path), ""),
    }
    log(f"writing {len(retained)} retained rows ...")
    write_unique(images_path, labels, retained, out_h5, out_npy, provenance, chunk)
    log("verifying outputs against originals ...")
    output_check = verify_output(images_path, labels, out_h5, out_npy, retained, chunk)

    state_after = {str(p): file_state(p) for p in inputs}
    sha_after = {str(p): sha256(p) for p in inputs} if hash_originals else {}
    originals_unchanged = state_before == state_after and sha_before == sha_after

    k = labels.shape[1]
    for row in mapping:
        i = row["original_index"]
        row["label_col1"] = str(labels[i, 1]) if k > 1 else ""
        row["label_col4"] = str(labels[i, 4]) if k > 4 else ""
        row["image_blake2b_128"] = image_hashes[i]
        row["label_blake2b_128"] = label_hashes[i]
        row["nonfinite_channels"] = ";".join(map(str, nonfinite[i]))
    with mapping_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(mapping[0].keys()))
        writer.writeheader()
        writer.writerows(mapping)

    retained_nonfinite = [
        {"original_index": i, "retained_index": mapping[i]["retained_index"],
         "nonfinite_channels": nonfinite[i], "label_row": _py(labels[i].tolist())}
        for i in retained if nonfinite[i]]
    status_counts = defaultdict(int)
    for row in mapping:
        status_counts[row["duplicate_status"]] += 1

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - t0, 1),
        "inputs": {str(p): {**state_before[str(p)], "sha256_before": sha_before.get(str(p)),
                            "sha256_after": sha_after.get(str(p))} for p in inputs},
        "originals_unchanged": originals_unchanged,
        "label_npy": npy_info,
        "image_meta": image_meta,
        "duplicate_rule": "identical image bytes AND identical label row (type-aware, "
                          "bit-exact floats); first occurrence retained",
        "duplicate_stats": dup_stats,
        "mapping_status_counts": dict(status_counts),
        "second_half_is_exact_copy_of_first_half": half_structure,
        "duplicate_byte_verification": byte_check,
        "outputs": {
            "images": {"path": str(out_h5), "sha256": sha256(out_h5), "size_bytes": out_h5.stat().st_size},
            "labels": {"path": str(out_npy), "sha256": sha256(out_npy), "size_bytes": out_npy.stat().st_size},
            "mapping": str(mapping_path),
        },
        "output_verification": output_check,
        "retained_samples_with_nonfinite_values": retained_nonfinite,
        "not_done": ["resizing", "normalisation", "NaN/inf replacement", "sample removal other "
                     "than verified duplicates", "label edits", "channel renaming"],
    }
    report_path.write_text(json.dumps(_py(report), indent=2), encoding="utf-8")
    log(f"wrote {report_path}")
    if not (output_check["passed"] and originals_unchanged):
        raise RuntimeError("verification failed; see deduplication_report.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, default=IMAGES_PATH)
    parser.add_argument("--labels", type=Path, default=LABELS_PATH)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--chunk", type=int, default=CHUNK)
    parser.add_argument("--force", action="store_true", help="overwrite existing processed outputs")
    args = parser.parse_args()
    report = run(args.images, args.labels, args.processed_dir, args.report_dir,
                 force=args.force, chunk=args.chunk)
    print(json.dumps({k: report[k] for k in ("originals_unchanged", "duplicate_stats",
                                             "mapping_status_counts", "output_verification")},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
