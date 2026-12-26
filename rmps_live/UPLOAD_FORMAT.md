# RMPS live inference — custom sequence upload format

A custom sequence is a single `.npz` archive with exactly these four arrays (no more, no
fewer required; extra keys are ignored):

| key | shape | dtype | meaning |
|---|---|---|---|
| `images` | `(8, 128, 128, 4)` | float | Per-frame physical values, channel order `[IR, WV, VIS, PMW]` (same as `nio_tcir_128.h5`'s `images` dataset). Values at invalid pixels are ignored (see `valid_mask`) and may be anything, including `NaN`. |
| `valid_mask` | `(8, 128, 128, 4)` | bool (or 0/1) | Per-pixel validity. `True`/`1` = this pixel is a real, usable observation. |
| `channel_status` | `(8, 4)` | int | Per-frame, per-modality acquisition status: `0` ok, `1` partial, `2` unavailable, `3` constant (e.g. VIS at night). Matches `nio_tcir_128.h5`'s `channel_status` codes exactly. |
| `valid_fraction_201` | `(8, 4)` | float in `[0, 1]` | Valid-pixel fraction on the original 201×201 grid before resampling to 128×128 (matches the h5's `valid_fraction_201`). |

8 = the model's `seq_len` (the number of time-ordered frames per sequence). 4 = the four
present modalities (IR, WV, VIS, PMW) — see `src/rmps/modalities.py`. SST and
environmental-field modalities named in the patent are not supported by the trained models
and must not be included.

## What the server does with it (no inventions)

The upload is processed with **exactly** the preprocessing `src/rmps/dataset.py` uses for
the real dataset, read directly from the code, not reimplemented by guesswork:

1. Both `images` and `valid_mask` are moved from `(T, H, W, M)` to `(T, M, H, W)`.
2. A frame/modality is **available** iff `channel_status != 2` (and, under the shipped
   configs' `constant_channel_policy: unavailable`, also `!= 3`) **and** at least one pixel
   is valid in that frame. Unavailable modalities are zeroed out, never left as raw values.
3. Standardization uses the **exact train-split per-channel mean/std** recorded in
   `outputs/inspection/nio_tcir/nio_tcir_preparation_report.json` (the same file the
   training pipeline reads) — never recomputed from the upload itself.
4. Invalid pixels are zeroed in the standardized tensor `x`; validity stays as its own input
   channel so a zeroed pixel is never indistinguishable from a real zero (see
   `src/rmps/layers.py:masked_input`).

## What is validated, and rejected without guessing

- All four arrays must be present, with exactly the shapes above.
- `images` must be castable to float32.
- `valid_mask` must be boolean, or strictly 0/1.
- `channel_status` must be integer-valued and every value in `{0,1,2,3}`.
- `valid_fraction_201` must be finite and within `[0, 1]`.
- Any pixel marked valid but holding a non-finite value (`NaN`/`inf`) is rejected as invalid
  input (its `valid_mask` is cleared, not its images value "fixed").
- If no modality is available/usable in *any* frame, or none in the *final* frame, the
  prediction still runs (the model's own `fused_ok` handling carries the previous hidden
  state forward) but a warning is returned alongside the result — the server never invents
  a missing observation.

## Getting a real example file

A genuine, previously-recorded held-out sequence can be exported to this exact format for
testing via `inference.export_test_sample_to_npz(split, sample_index, out_path)` — this is
how upload-path verification in this project is done, instead of fabricating synthetic
arrays.
