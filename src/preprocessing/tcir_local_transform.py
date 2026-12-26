"""Recover how the local 128 x 128 images relate to the TCIR 201 x 201 frames (read only).

Inputs:
* ``outputs/inspection/tcir_atln_local_matches.csv`` (exact ID + time matches);
* the byte-identical matched-frame cache written by ``tcir_atln_stream.py extract``;
* ``data/processed/cyclone_images_unique.h5``.

Tests, on a seeded random sample of matched pairs. All tests are hypotheses, scored against the data:
1. **Orientation:** the 8 rotations or flips of the local frame.
2. **Geometry:**
   * every 128 x 128 crop offset (Pearson r map);
   * full-frame resizes (nearest, bilinear, bicubic, box, lanczos);
   * a centre crop of size s, then a bilinear resize to 128.
3. **Values, under the best geometry:**
   * a linear fit;
   * per-frame min-max scaling to 0-255, with the min and max taken over the crop or over the full frame, normal or inverted;
   * rounding by floor, round or ceil.
   * What the local file holds where TCIR is NaN.

Nothing is written except the report files. They refuse to be overwritten unless ``--force`` is given.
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
from numpy.lib.stride_tricks import sliding_window_view

from src.inspect_cyclone_h5 import file_state, sha256
from src.preprocessing import tcir_atln_stream as ts
from src.preprocessing import validate_labels as vl
from src.preprocessing.tcir_io_inspection import _clean

RESULT_NAME = "tcir_local_transform.json"
FRAMES_NAME = "tcir_local_transform_frames.csv"
SAMPLE = 300
GEOM_SAMPLE = 40
SEED = 20261127
ROUNDING = {"floor": np.floor, "round": np.round, "ceil": np.ceil}


# --------------------------------------------------------------------------- primitives
def orientations(a: np.ndarray):
    for k in range(4):
        r = np.rot90(a, k)
        yield f"rot{90 * k}", r
        yield f"rot{90 * k}+fliplr", np.fliplr(r)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return float("nan")
    x, y = a[m].astype(np.float64), b[m].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else float("nan")


def _box_sum(a: np.ndarray, h: int) -> np.ndarray:
    c = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
    c[1:, 1:] = a.cumsum(0).cumsum(1)
    return c[h:, h:] - c[:-h, h:] - c[h:, :-h] + c[:-h, :-h]


def crop_corr_map(t: np.ndarray, l: np.ndarray) -> np.ndarray:
    """Pearson r between ``l`` and every same-size window of ``t``. Both must be finite."""
    t = t.astype(np.float64)
    h = l.shape[0]
    lc = l.astype(np.float64) - l.mean()
    cross = np.einsum("ijkl,kl->ij", sliding_window_view(t, l.shape), lc)
    s1, s2 = _box_sum(t, h), _box_sum(t * t, h)
    var_t = s2 - s1 * s1 / l.size
    with np.errstate(invalid="ignore", divide="ignore"):
        return cross / np.sqrt(var_t * (lc * lc).sum())


def resize(t: np.ndarray, size: int, method: str) -> np.ndarray:
    from PIL import Image
    m = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC,
         "box": Image.BOX, "lanczos": Image.LANCZOS}[method]
    return np.asarray(Image.fromarray(np.ascontiguousarray(t, dtype=np.float32)).resize((size, size), m))


def centre(h: int, s: int) -> slice:
    o = (h - s) // 2
    return slice(o, o + s)


def make_geometry(name: str, out: int = 128) -> Callable[[np.ndarray], np.ndarray]:
    kind, _, arg = name.partition(":")
    if kind == "crop":
        oy, ox = (int(v) for v in arg.split(","))
        return lambda t: t[oy:oy + out, ox:ox + out]
    if kind == "resize":
        return lambda t: resize(t, out, arg)
    if kind == "centrecrop_bilinear":
        s = int(arg)
        return lambda t: resize(t[centre(t.shape[0], s), centre(t.shape[1], s)], out, "bilinear")
    raise ValueError(name)


# --------------------------------------------------------------------------- tests
def value_tests(l: np.ndarray, g: np.ndarray, full: np.ndarray) -> dict[str, Any]:
    """Compare one local channel ``l`` with its geometry-matched TCIR channel ``g``."""
    m = np.isfinite(l) & np.isfinite(g)
    out: dict[str, Any] = {"n": int(m.sum()), "tcir_nan_pixels": int((~np.isfinite(g)).sum()),
                           "local_nonfinite_pixels": int((~np.isfinite(l)).sum())}
    tn = ~np.isfinite(g) & np.isfinite(l)
    if tn.any():
        v = l[tn]
        out.update(local_at_tcir_nan_mean=float(v.mean()), local_at_tcir_nan_frac_zero=float(np.mean(v == 0)),
                   local_at_tcir_nan_unique=int(np.unique(v).size))
    if m.sum() < 10 or np.ptp(g[m]) == 0:
        return out
    a, b = np.polyfit(g[m].astype(np.float64), l[m].astype(np.float64), 1)
    out.update(r=corr(l, g), slope=float(a), intercept=float(b))
    for scope, ref in (("crop", g), ("full", full)):
        f = ref[np.isfinite(ref)]
        if f.size == 0 or np.ptp(f) == 0:
            continue
        lo, hi = float(f.min()), float(f.max())
        e = (g.astype(np.float64) - lo) / (hi - lo) * 255.0
        for sense, ee in (("normal", e), ("inverted", 255.0 - e)):
            for rn, fn in ROUNDING.items():
                d = np.abs(fn(ee[m]) - l[m])
                out[f"minmax_{scope}_{sense}_{rn}_exact"] = float(np.mean(d == 0))
                out[f"minmax_{scope}_{sense}_{rn}_maxabs"] = float(d.max())
            out[f"minmax_{scope}_{sense}_meanabs_unrounded"] = float(np.mean(np.abs(ee[m] - l[m])))
    return out


def load_pairs(matches_csv: Path, cache: Path, local_images: Path, n: int | None, seed: int):
    mt = pd.read_csv(matches_csv, dtype={"local_id": str, "local_time": str})
    mt = mt[mt["tcir_row"].notna()].copy()
    mt["tcir_row"] = mt["tcir_row"].astype(np.int64)
    if n is not None and n < len(mt):
        mt = mt.iloc[np.sort(np.random.default_rng(seed).choice(len(mt), n, replace=False))]
    with h5py.File(cache, "r") as c:
        slot = {int(r): i for i, r in enumerate(c["tcir_row"][()])}
        si = np.array([slot[r] for r in mt["tcir_row"]])
        order = np.argsort(si)
        tc = np.empty((len(si),) + c["matrix"].shape[1:], c["matrix"].dtype)
        tc[order] = c["matrix"][si[order]]
    with h5py.File(local_images, "r") as f:
        lr = mt["local_row"].to_numpy()
        o2 = np.argsort(lr)
        lo = np.empty((len(lr),) + f["Images"].shape[1:], f["Images"].dtype)
        lo[o2] = f["Images"][lr[o2]]
    return mt.reset_index(drop=True), lo, tc


def geometry_search(lo: np.ndarray, tc: np.ndarray, channels=(0, 1)) -> dict[str, Any]:
    out_n = lo.shape[1]
    # 1. orientation, judged with the centre crop and a full bilinear resize
    orient: dict[str, list[float]] = {}
    for i in range(len(lo)):
        for ch in channels:
            l, t = lo[i, ..., ch], tc[i, ..., ch]
            for g in (t[centre(t.shape[0], out_n), centre(t.shape[1], out_n)], resize(t, out_n, "bilinear")):
                for name, lv in orientations(l):
                    orient.setdefault(name, []).append(corr(lv, g))
    orient_med = {k: float(np.nanmedian(v)) for k, v in orient.items()}
    best_or = max(orient_med, key=orient_med.get)
    k_or = dict(orientations(np.arange(4).reshape(2, 2)))  # name -> example, used for reapplying
    del k_or

    def reorient(a):
        return dict(orientations(a))[best_or]

    # 2. crop offset map, plus resize candidates
    maps, cand = [], {}
    names = ([f"resize:{m}" for m in ("nearest", "bilinear", "bicubic", "box", "lanczos")]
             + [f"centrecrop_bilinear:{s}" for s in list(range(132, 201, 4)) + [201]])
    for i in range(len(lo)):
        for ch in channels:
            l, t = reorient(lo[i, ..., ch]), tc[i, ..., ch]
            if np.isfinite(l).all() and np.isfinite(t).all():
                maps.append(crop_corr_map(t, l))
            for nm in names:
                cand.setdefault(nm, []).append(corr(l, make_geometry(nm, out_n)(t)))
    mean_map = np.nanmean(np.stack(maps), axis=0) if maps else None
    if mean_map is not None:
        oy, ox = np.unravel_index(np.nanargmax(mean_map), mean_map.shape)
        cand_crop = {f"crop:{oy},{ox}": float(mean_map[oy, ox]),
                     f"crop:{centre(tc.shape[1], out_n).start},{centre(tc.shape[2], out_n).start} (centre)":
                         float(mean_map[centre(tc.shape[1], out_n).start, centre(tc.shape[2], out_n).start])}
    else:
        cand_crop = {}
    ranking = {**cand_crop, **{k: float(np.nanmedian(v)) for k, v in cand.items()}}
    ranking = dict(sorted(ranking.items(), key=lambda kv: -np.nan_to_num(kv[1], nan=-9)))
    best = next(iter(ranking))
    return {"orientation_median_r": dict(sorted(orient_med.items(), key=lambda kv: -kv[1])),
            "best_orientation": best_or, "geometry_ranking_median_r": ranking,
            "best_geometry": best.split(" ")[0], "frames_channels_used": len(maps),
            "crop_map_peak": None if mean_map is None else [int(oy), int(ox)],
            "crop_map_shape": None if mean_map is None else list(mean_map.shape)}


def run(matches_csv: Path | None = None, cache: Path = ts.CACHE, local_images: Path = vl.IMAGES_UNIQUE,
        out_dir: Path = vl.REPORT_DIR, sample: int | None = SAMPLE, geom_sample: int = GEOM_SAMPLE,
        seed: int = SEED, force: bool = False, log: Callable[[str], None] = print) -> dict[str, Any]:
    out_dir = Path(out_dir)
    matches_csv = Path(matches_csv) if matches_csv else out_dir / ts.MATCH_NAME
    targets = [out_dir / RESULT_NAME, out_dir / FRAMES_NAME]
    ex = [str(p) for p in targets if p.exists()]
    if ex and not force:
        raise FileExistsError(f"refusing to overwrite (use --force): {ex}")
    inputs = [matches_csv, Path(cache), Path(local_images)]
    before = {str(p): {**file_state(p), "sha256": sha256(p)} for p in inputs}

    mt, lo, tc = load_pairs(matches_csv, Path(cache), Path(local_images), sample, seed)
    log(f"loaded {len(mt)} matched pairs")
    gi = np.linspace(0, len(mt) - 1, min(geom_sample, len(mt))).astype(int)
    geo = geometry_search(lo[gi], tc[gi])
    log(f"best orientation {geo['best_orientation']}, geometry {geo['best_geometry']}")
    gfun = make_geometry(geo["best_geometry"], lo.shape[1])
    reorient = lambda a: dict(orientations(a))[geo["best_orientation"]]  # noqa: E731

    rows = []
    for i in range(len(mt)):
        for ch in range(lo.shape[-1]):
            t = tc[i, ..., ch]
            vt = value_tests(reorient(lo[i, ..., ch]), gfun(t), t)
            rows.append({"local_row": int(mt["local_row"].iloc[i]), "tcir_row": int(mt["tcir_row"].iloc[i]),
                         "local_id": mt["local_id"].iloc[i], "local_time": mt["local_time"].iloc[i],
                         "channel": ch, **vt})
    fr = pd.DataFrame(rows)
    per_ch: dict[str, Any] = {}
    for ch, g in fr.groupby("channel"):
        d: dict[str, Any] = {"frames": int(len(g)), "frames_with_tcir_nan": int((g["tcir_nan_pixels"] > 0).sum())}
        for c in ("r", "slope", "intercept"):
            if c in g:
                d[c] = {q: float(np.nanpercentile(g[c], q)) for q in (0, 5, 50, 95, 100)}
        if "slope" in g:
            d["slope_negative_frames"] = int((g["slope"] < 0).sum())
        ex_cols = [c for c in g.columns if c.endswith("_exact")]
        d["exact_fraction_median"] = {c: float(np.nanmedian(g[c])) for c in ex_cols}
        d["frames_fully_exact"] = {c: int((g[c] == 1).sum()) for c in ex_cols}
        if ex_cols:
            bestc = max(ex_cols, key=lambda c: np.nan_to_num(np.nanmedian(g[c]), nan=-1))
            d["best_value_rule"] = bestc.removesuffix("_exact")
            d["best_value_rule_maxabs_max"] = float(np.nanmax(g[bestc.replace("_exact", "_maxabs")]))
        if "local_at_tcir_nan_frac_zero" in g and g["local_at_tcir_nan_frac_zero"].notna().any():
            d["local_at_tcir_nan_frac_zero_median"] = float(np.nanmedian(g["local_at_tcir_nan_frac_zero"]))
        per_ch[str(ch)] = d

    after = {str(p): {**file_state(p), "sha256": sha256(p)} for p in inputs}
    result = {"sample": int(len(mt)), "seed": seed, "geometry_sample": int(len(gi)), "geometry": geo,
              "per_channel": per_ch, "inputs_unchanged": before == after, "inputs": after}
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (FRAMES_NAME + ".partial")
    fr.to_csv(tmp, index=False)
    os.replace(tmp, out_dir / FRAMES_NAME)
    tmp = out_dir / (RESULT_NAME + ".partial")
    tmp.write_text(json.dumps(_clean(result), indent=2, default=str), encoding="utf-8")
    os.replace(tmp, out_dir / RESULT_NAME)
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sample", type=int, default=SAMPLE, help="pairs to test; 0 = all")
    p.add_argument("--geom-sample", type=int, default=GEOM_SAMPLE)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    run(sample=a.sample or None, geom_sample=a.geom_sample, seed=a.seed, force=a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
