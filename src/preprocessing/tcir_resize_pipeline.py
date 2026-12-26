"""Score candidate 201 -> 128 resize + per-frame min-max pipelines against the local images (read only).

Added 2026-11-27 (Option 3, steps 2-4). It changes no dataset file. It only writes the report files named below,
and it refuses to overwrite them unless ``--force`` is given.

Each candidate pipeline maps one TCIR channel (201 x 201, float32) to 128 x 128 as follows:
    resize (one or two stages)  ->  e = (r - min r) / (max r - min r) * 255   (float64)  ->  round half to even
Each one is scored against the local channel of the matched frame for:
* the fraction of pixels that agree exactly, and the maximum absolute error, where both are finite;
* whether the NaN and +/-inf pattern agrees exactly;
* for mismatched pixels, the fraction whose expected value lies within 0.1 of a .5 rounding boundary
  (near-ties, which a tiny numeric difference flips).

The candidates are hypotheses. The scores are evidence. Nothing here proves that the original authors used a
particular library.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np
import pandas as pd

from src.inspect_cyclone_h5 import file_state, sha256
from src.preprocessing import tcir_atln_stream as ts
from src.preprocessing import validate_labels as vl
from src.preprocessing.tcir_io_inspection import _clean

RESULT_NAME = "tcir_resize_pipeline.json"
FRAMES_NAME = "tcir_resize_pipeline_frames.csv"
FILL_ABS = 1e30
BATCH = 256
OUT = 128


def _cv2():
    import cv2  # imported lazily so that the module imports without OpenCV
    return cv2


def _area(a, n):
    cv2 = _cv2(); return cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)


def _linear(a, n):
    cv2 = _cv2(); return cv2.resize(a, (n, n), interpolation=cv2.INTER_LINEAR)


def _pil_bilinear(a, n):
    from PIL import Image
    return np.asarray(Image.fromarray(a).resize((n, n), Image.BILINEAR))


PIPELINES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    # two-stage: 201 -> 200 (area), then 200 -> 128 (bilinear, half-pixel centres)
    "cv_area200_cv_linear128": lambda a: _linear(_area(a, 200), OUT),
    "cv_linear200_cv_linear128": lambda a: _linear(_linear(a, 200), OUT),
    # single-stage references
    "pil_bilinear128": lambda a: _pil_bilinear(a, OUT),
    "cv_area128": lambda a: _area(a, OUT),
    "cv_linear128": lambda a: _linear(a, OUT),
}
DEFAULT_BEST = "cv_area200_cv_linear128"


MINMAX_MODES = ("f32_mul_first", "f64_div_first")
DEFAULT_MINMAX = "f32_mul_first"


def minmax255(r: np.ndarray, mode: str = DEFAULT_MINMAX) -> np.ndarray:
    """Per-frame min-max to 0..255, not rounded.

    * ``f32_mul_first``: ``(r - lo) * 255 / (hi - lo)`` in float32. With a TCIR fill value (about 1e37) in the
      frame, ``(r - lo) * 255`` overflows float32 to +inf where the fill dominates, and the rest goes to about 0.
    * ``f64_div_first``: ``(r - lo) / (hi - lo) * 255`` in float64. There is no overflow, so the fill maps to about 255.
    A constant frame gives NaN (0/0) in both modes, because that is what the arithmetic produces.
    """
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        if mode == "f32_mul_first":
            r = r.astype(np.float32)
            return (r - r.min()) * np.float32(255.0) / (r.max() - r.min())
        if mode == "f64_div_first":
            r = r.astype(np.float64)
            return (r - r.min()) / (r.max() - r.min()) * 255.0
    raise ValueError(mode)


def expected(a: np.ndarray, pipeline: str, minmax_mode: str = DEFAULT_MINMAX) -> np.ndarray:
    with np.errstate(invalid="ignore", over="ignore"):
        r = PIPELINES[pipeline](np.ascontiguousarray(a, dtype=np.float32))
    return minmax255(r, minmax_mode)


def tcir_state(a: np.ndarray) -> str:
    miss = ~np.isfinite(a) | (np.abs(np.nan_to_num(a)) > FILL_ABS)
    if miss.all():
        return "all_missing"
    if miss.any():
        return "some_missing"
    return "constant" if np.ptp(a) == 0 else "ok"


def compare(e: np.ndarray, l: np.ndarray) -> dict[str, Any]:
    r = np.round(e)
    both = np.isfinite(r) & np.isfinite(l)
    out: dict[str, Any] = {
        "nan_pattern_equal": bool(np.array_equal(np.isnan(r), np.isnan(l))),
        "posinf_pattern_equal": bool(np.array_equal(np.isposinf(r), np.isposinf(l))),
        "neginf_pattern_equal": bool(np.array_equal(np.isneginf(r), np.isneginf(l))),
        "finite_pixels": int(both.sum()),
    }
    if both.any():
        d = np.abs(r[both] - l[both])
        out["exact"] = float(np.mean(d == 0))
        out["maxabs"] = float(d.max())
        wrong = d != 0
        if wrong.any():
            fr = (e[both] - np.floor(e[both]))[wrong]
            out["wrong_near_tie_frac"] = float(np.mean(np.abs(fr - 0.5) < 0.1))
    return out


def run(matches_csv: Path | None = None, cache: Path = ts.CACHE, local_images: Path = vl.IMAGES_UNIQUE,
        out_dir: Path = vl.REPORT_DIR, sample: int | None = None, seed: int = 20261127,
        pipelines: list[str] | None = None, force: bool = False,
        log: Callable[[str], None] = print) -> dict[str, Any]:
    out_dir = Path(out_dir)
    matches_csv = Path(matches_csv) if matches_csv else out_dir / ts.MATCH_NAME
    targets = [out_dir / RESULT_NAME, out_dir / FRAMES_NAME]
    ex = [str(p) for p in targets if p.exists()]
    if ex and not force:
        raise FileExistsError(f"refusing to overwrite (use --force): {ex}")
    pipelines = pipelines or list(PIPELINES)
    inputs = [matches_csv, Path(cache), Path(local_images)]
    before = {str(p): {**file_state(p), "sha256": sha256(p)} for p in inputs}

    mt = pd.read_csv(matches_csv, dtype={"local_id": str, "local_time": str})
    mt = mt[mt["tcir_row"].notna()].copy()
    mt["tcir_row"] = mt["tcir_row"].astype(np.int64)
    if sample is not None and sample < len(mt):
        mt = mt.iloc[np.sort(np.random.default_rng(seed).choice(len(mt), sample, replace=False))]
    mt = mt.reset_index(drop=True)

    rows = []
    with h5py.File(cache, "r") as c, h5py.File(local_images, "r") as f:
        slot = {int(r): i for i, r in enumerate(c["tcir_row"][()])}
        si_all = np.array([slot[int(r)] for r in mt["tcir_row"]])
        lr_all = mt["local_row"].to_numpy()
        for s in range(0, len(mt), BATCH):
            si, lr = si_all[s:s + BATCH], lr_all[s:s + BATCH]
            o = np.argsort(si); tb = np.empty((len(si),) + c["matrix"].shape[1:], c["matrix"].dtype); tb[o] = c["matrix"][si[o]]
            o2 = np.argsort(lr); lb = np.empty((len(lr),) + f["Images"].shape[1:], f["Images"].dtype); lb[o2] = f["Images"][lr[o2]]
            for k in range(len(si)):
                for ch in range(tb.shape[-1]):
                    a, l = tb[k, ..., ch], lb[k, ..., ch]
                    base = {"local_row": int(lr[k]), "tcir_row": int(mt["tcir_row"].iloc[s + k]), "channel": ch,
                            "tcir_state": tcir_state(a)}
                    for p in pipelines:
                        rows.append({**base, "pipeline": p, **compare(expected(a, p), l)})
            log(f"{min(s + BATCH, len(mt))}/{len(mt)} pairs")
    fr = pd.DataFrame(rows)

    summary: dict[str, Any] = {}
    for (p, ch), g in fr.groupby(["pipeline", "channel"]):
        ok = g[g["tcir_state"] == "ok"]
        d: dict[str, Any] = {
            "channels_scored": int(len(g)),
            "ok_channels": int(len(ok)),
            "exact_mean_ok": float(ok["exact"].mean()) if len(ok) else None,
            "exact_min_ok": float(ok["exact"].min()) if len(ok) else None,
            "maxabs_max_ok": float(ok["maxabs"].max()) if len(ok) else None,
            "channels_fully_exact_ok": int((ok["exact"] == 1).sum()) if len(ok) else 0,
            "nonfinite_pattern_equal_all": int((g["nan_pattern_equal"] & g["posinf_pattern_equal"]
                                                & g["neginf_pattern_equal"]).sum()),
        }
        if "wrong_near_tie_frac" in ok and ok["wrong_near_tie_frac"].notna().any():
            d["wrong_near_tie_frac_median"] = float(ok["wrong_near_tie_frac"].median())
        bad = g[g["tcir_state"] != "ok"]
        d["non_ok_states"] = {
            st: {"n": int(len(gg)),
                 "nonfinite_pattern_equal": int((gg["nan_pattern_equal"] & gg["posinf_pattern_equal"]
                                                 & gg["neginf_pattern_equal"]).sum()),
                 "exact_mean_finite": float(gg["exact"].mean()) if gg["exact"].notna().any() else None}
            for st, gg in bad.groupby("tcir_state")}
        summary.setdefault(p, {})[str(ch)] = d
    overall = {p: float(fr[(fr.pipeline == p) & (fr.tcir_state == "ok")]["exact"].mean()) for p in pipelines}
    best = max(overall, key=overall.get)

    after = {str(p): {**file_state(p), "sha256": sha256(p)} for p in inputs}
    result = {"pairs": int(len(mt)), "sample": sample, "seed": seed, "pipelines": pipelines,
              "minmax_mode": DEFAULT_MINMAX, "rounding": "numpy round (half to even)",
              "exact_mean_ok_by_pipeline": dict(sorted(overall.items(), key=lambda kv: -kv[1])),
              "best_pipeline": best, "per_pipeline_channel": summary,
              "inputs_unchanged": before == after, "inputs": after}
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (FRAMES_NAME + ".partial")
    fr.to_csv(tmp, index=False); os.replace(tmp, out_dir / FRAMES_NAME)
    tmp = out_dir / (RESULT_NAME + ".partial")
    tmp.write_text(json.dumps(_clean(result), indent=2, default=str), encoding="utf-8")
    os.replace(tmp, out_dir / RESULT_NAME)
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sample", type=int, default=0, help="pairs to score; 0 = all")
    p.add_argument("--seed", type=int, default=20261127)
    p.add_argument("--pipelines", nargs="*", default=None, choices=list(PIPELINES))
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    r = run(sample=a.sample or None, seed=a.seed, pipelines=a.pipelines, force=a.force)
    print(json.dumps({k: r[k] for k in ("pairs", "exact_mean_ok_by_pipeline", "best_pipeline", "inputs_unchanged")},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
