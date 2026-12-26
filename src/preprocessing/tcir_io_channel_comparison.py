"""Local-vs-TCIR-IO channel comparison with the verified geometry (read only).

Added 2026-11-27. It supersedes the centre-crop comparison in ``tcir_io_inspection.py``
(``quantiles_local_vs_tcir_io_centre``). That comparison took the centre 128 x 128 window of the 201 x 201 TCIR
frame in physical units. The local images are not a centre crop. They are a full-frame shrink followed by
per-frame min-max to 0-255 (TCIR_LOCAL_PROVENANCE.md C3-C5).

Here every IO frame and channel goes through the verified pipeline first:
    cv2 INTER_AREA 201 -> 200, cv2 INTER_LINEAR 200 -> 128, per-frame per-channel min-max to 0-255 (float32,
    multiply first), rounded
(``tcir_resize_pipeline.expected`` with ``DEFAULT_BEST``). Local and IO values are then on the same grid and in the
same 0-255 encoding. The quantile-quantile R^2 is computed with ``tcir_io_inspection.quantile_comparison``,
unchanged.

The two files share no storm, so this is still a distributional comparison. The pixel-level proof of the channel
identity is C2 in TCIR_LOCAL_PROVENANCE.md (co-located ATLN/EPAC/WPAC frames).

Output: ``outputs/inspection/tcir_io_channel_comparison_fullframe.json``. It refuses to overwrite without
``--force``. No dataset file is written.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np

from src.inspect_cyclone_h5 import file_state, sha256
from src.preprocessing import validate_labels as vl
from src.preprocessing.tcir_io_inspection import (IO_CODE, TCIR_H5, ChannelAccumulator, _clean,
                                                  quantile_comparison, read_info)
from src.preprocessing.tcir_resize_pipeline import DEFAULT_BEST, DEFAULT_MINMAX, expected

RESULT_NAME = "tcir_io_channel_comparison_fullframe.json"
BATCH = 128
SAMPLE_STRIDE = 4
LARGE_FILE_BYTES = 2 * 1024 ** 3   # inputs above this are compared by size + mtime only


def io_to_local_encoding(frame_ch: np.ndarray) -> np.ndarray:
    """One 201 x 201 TCIR channel -> 128 x 128 in the local 0-255 encoding (rounded, half to even)."""
    with np.errstate(invalid="ignore", over="ignore"):
        return np.round(expected(frame_ch, DEFAULT_BEST, DEFAULT_MINMAX)).astype(np.float32)


def _accumulate(acc: dict[int, ChannelAccumulator], block: np.ndarray, stride: int) -> None:
    for ch in range(block.shape[-1]):
        b = block[..., ch]
        acc[ch].add(b, b[:, ::stride, ::stride])


def run(tcir_h5: Path = TCIR_H5, local_images: Path = vl.IMAGES_UNIQUE, out_dir: Path = vl.REPORT_DIR,
        force: bool = False, hash_inputs: bool = True, stride: int = SAMPLE_STRIDE,
        log: Callable[[str], None] = print) -> dict[str, Any]:
    out = Path(out_dir) / RESULT_NAME
    if out.exists() and not force:
        raise FileExistsError(f"refusing to overwrite {out} (use --force)")
    inputs = [Path(tcir_h5), Path(local_images)]

    def state() -> dict[str, Any]:
        out = {}
        for p in inputs:
            s = file_state(p)
            if hash_inputs and p.stat().st_size <= LARGE_FILE_BYTES:
                s["sha256"] = sha256(p)
            elif hash_inputs:
                s["sha256"] = "not computed (large file): size + mtime compared"
            out[str(p)] = s
        return out

    log("recording input state (before)")
    before = state()

    io_acc = {ch: ChannelAccumulator() for ch in range(4)}
    n_io = 0
    with h5py.File(tcir_h5, "r") as f:
        info = read_info(f)
        rows = np.flatnonzero(info["data_set"].to_numpy() == IO_CODE)
        mat = f["matrix"]
        if mat.shape[1:] != (201, 201, 4):
            raise ValueError(f"unexpected TCIR frame shape {mat.shape}")
        for s in range(0, len(rows), BATCH):
            r = rows[s:s + BATCH]
            X = mat[int(r.min()):int(r.max()) + 1][r - r.min()]
            Y = np.stack([np.stack([io_to_local_encoding(X[k, ..., ch]) for ch in range(4)], -1)
                          for k in range(len(r))])
            _accumulate(io_acc, Y, stride)
            n_io += len(r)
            log(f"  IO {n_io}/{len(rows)}")

    loc_acc = {ch: ChannelAccumulator() for ch in range(4)}
    with h5py.File(local_images, "r") as f:
        ds = f["Images"]
        n = ds.shape[0]
        for s in range(0, n, BATCH * 4):
            _accumulate(loc_acc, ds[s:s + BATCH * 4], stride)
            log(f"  local {min(s + BATCH * 4, n)}/{n}") if (s // (BATCH * 4)) % 5 == 0 else None

    cmp = quantile_comparison(loc_acc, io_acc)
    r2 = cmp["r2_local_i_vs_tcir_j"]
    diag = [r2[i][i] for i in range(4)]
    off = [r2[i][j] for i in range(4) for j in range(4) if i != j and r2[i][j] is not None]
    log("recording input state (after)")
    after = state()
    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "src/preprocessing/tcir_io_channel_comparison.py",
        "supersedes": "tcir_io_summary.json -> local_comparison.quantiles_local_vs_tcir_io_centre (centre 128x128 "
                      "window in physical units; wrong geometry)",
        "geometry": f"full 201x201 frame -> {DEFAULT_BEST} -> per-frame min-max 0-255 ({DEFAULT_MINMAX}), rounded",
        "io_frames": n_io, "local_frames": int(n), "sample_pixel_stride": stride,
        "nan_handling": "an IO channel with any NaN becomes all-NaN under the min-max step (hypothesis H4); "
                        "non-finite values are excluded from the quantiles on both sides",
        "channel_summary": {"io": {ch: io_acc[ch].row() for ch in range(4)},
                            "local": {ch: loc_acc[ch].row() for ch in range(4)}},
        "quantile_comparison": cmp,
        "diagonal_r2": diag,
        "max_off_diagonal_r2": max(off) if off else None,
        "note": "distributional only; the two files share no storm. Pixel-level channel identity: "
                "TCIR_LOCAL_PROVENANCE.md C2",
        "inputs_unchanged": before == after, "inputs": after,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.partial")
    tmp.write_text(json.dumps(_clean(result), indent=2, default=str), encoding="utf-8")
    os.replace(tmp, out)
    if not result["inputs_unchanged"]:
        raise RuntimeError("input files changed during the run")
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-hash", action="store_true", help="record size and mtime only")
    a = p.parse_args(argv)
    r = run(force=a.force, hash_inputs=not a.no_hash)
    print(json.dumps(_clean({"r2_local_i_vs_tcir_j": r["quantile_comparison"]["r2_local_i_vs_tcir_j"],
                             "best_tcir_channel_for_local": r["quantile_comparison"]["best_tcir_channel_for_local"],
                             "inputs_unchanged": r["inputs_unchanged"]}), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
