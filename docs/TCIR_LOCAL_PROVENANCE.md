# Local images: provenance and transform from TCIR (confirmed results and open hypotheses)

Date: 2026-11-27. Work package: Option 3. This document is new. It supersedes the provenance and transform statements in older docs, which now carry dated addenda that point here. Their original text is kept.

**Inputs were only read.** They are `data/processed/cyclone_images_unique.h5`, the matched-frame cache `data/external/tcir_atln/matched/tcir_atln_matched_frames.h5`, and `outputs/inspection/tcir_atln_local_matches.csv`. Their sha256, size and mtime were the same before and after every run (`inputs_unchanged: true`). No dataset was resized, normalised, merged or relabelled. No sample was removed. No model was trained.

## 1. Confirmed (pixel-level evidence on every sample)

| # | Finding | Evidence |
|---|---|---|
| C1 | The local images and labels come from TCIR `ATLN_EPAC_WPAC`. | All 10,538 unique local samples match a TCIR frame by storm ID and time. The label columns are identical (all `diff_*` = 0). See `tcir_atln_local_matches.csv`. |
| C2 | Each local channel *i* is TCIR channel *i*. | 4 × 4 reconstruction matrix (30 pairs, mean exact-pixel fraction). Diagonal 0.983 / 0.986 / 0.968 / 0.998. Off-diagonal ≤ 0.025. |
| C3 | No rotation or flip. The full 201 × 201 frame is shrunk to 128 × 128. There is no centre crop. | `tcir_local_transform.json` (orientation and geometry search), plus C4. |
| C4 | **The transform is reproduced to within ±1 grey level.** Across all 42,141 ok channels (10,538 pairs × 4, minus 11), the reproduction pipeline below gives a mean exact agreement of **98.29%**. The maximum error is 1 in 42,137 channels, 2 in 1, and 0 in 3. | `outputs/inspection/tcir_resize_pipeline.json` and `_frames.csv`. |
| C5 | Scaling is per frame and per channel min-max to 0–255, applied **after** the resize, and rounded to nearest. | Scaling before the resize gives 43% exact. Floor gives 58%. Every ok local channel spans exactly 0 to 255. |
| C6 | The NaN and ±inf pattern is reproduced in **42,152 / 42,152** channels, including all 11 "broken" channel-3 samples. | Same report. See §3. |

Each local channel is reproduced by this pipeline (in `src/preprocessing/tcir_resize_pipeline.py`):

```
r = cv2.resize(cv2.resize(tcir_ch_float32, (200, 200), INTER_AREA), (128, 128), INTER_LINEAR)
local = round((r - r.min()) * 255 / (r.max() - r.min()))        # float32; computed per frame, per channel
```

How the pipeline was found:
- A free 128 × 201 separable kernel was fitted from the data by alternating least squares. It reached 98.4% exact on held-out frames.
- That fitted kernel equals the composition "area 201 → 200, then bilinear (half-pixel centres) 200 → 128" (L1 distance 0.006 per row).
- No single-stage resizer comes close. The best was PIL/TF bilinear with antialiasing or cv2 `INTER_AREA` (L1 0.22, about 45–55% exact).
- `tcir_resize_pipeline.json` also records the single-stage PIL bilinear reference on the full set: 55.5%.

## 2. Not resolved (hypotheses; do not rely on them)

| # | Open point | Current evidence |
|---|---|---|
| H1 | **The library and build that was actually used.** | Stage 2 is the standard non-antialiased bilinear. OpenCV, PyTorch (`align_corners=False`), TensorFlow and scikit-image (order 1) score identically. Stage 1 is an area-type 201 → 200: cv2 `INTER_AREA` 98.29%, TF `area` 98.23%, cv2 `INTER_LINEAR` 97.88%. The intermediate size was searched only over a list (96–512). 200 won by a wide margin. |
| H2 | **Why 1.7% of pixels differ by 1.** | 96–100% of the mismatched pixels (median per channel) have an expected value within 0.1 of a .5 rounding boundary. Every mismatch is a tie flipped in one direction or the other. That is consistent with tiny floating-point differences in the summation order or SIMD path, not with a different kernel. The alternatives tested were tie rules (half-even, half-up, `cv2.normalize`), float32 or float64 arithmetic, and float16 or uint8 intermediates. None of them removed the mismatch, and the intermediates made it much worse. |
| H3 | **The arithmetic order of the min-max step.** | Float32 with multiply-before-divide reproduces the +inf rows of §3. Float64 with divide-first does not. On ok frames the two are indistinguishable. This is consistent with the first, not proof. |
| H4 | **What the original pipeline does with NaN input.** | No matched ATLN/EPAC/WPAC frame contains NaN in any channel, so this cannot be tested here. With NaN anywhere, `min`/`max` become NaN, and the reproduced pipeline would turn the **whole channel** into NaN. |
| H5 | **Whether a constant-zero TCIR channel 3 means "no rain" or "no data".** | It cannot be decided from these files. |
| H6 | **How the subset was chosen** (the uneven years and the gaps within storms). | Unchanged from `DATASET_PROVENANCE_TCIR.md` §3. |

## 3. The 11 broken local channel-3 samples (`broken_channel3_indices.csv`)

| Local rows | TCIR channel 3 | Local channel 3 | Explanation (confirmed by reproduction) |
|---|---|---|---|
| 146, 147, 4026, 4033, 4034, 4257 (6) | constant 0.0 everywhere, finite | all 16,384 pixels NaN | The min-max step divides 0 by 0. |
| 1941, 1942, 2249, 3526, 3529 (5) | row 200 = fill value 9.96921e36 (201 px); otherwise 0 to about 12 | row 127 = +inf; **rows 0–126 all exactly 0** | The fill value enters the min-max: `(r − lo)·255` overflows float32 to +inf, and every real value is squashed to 0. |

**Implication (a limitation; no action taken):** in the 5 fill-row samples, the 16,256 "finite" pixels are an artefact. They carry no channel-3 information. The existing mask scheme, which flags only non-finite pixels, would treat them as valid zeros. Whether to mark these channels as unavailable is a **decision for you**. Nothing has been changed.

> **Correction 2026-11-27 (supersedes the paragraph above; original text kept).** The sentence "the existing mask scheme … would treat them as valid zeros" is **wrong**. It was checked directly against `data/processed/cyclone_channel_masks.h5` (created 2026-11-26T15:34Z, unchanged):
>
> | Local rows | ch-3 content | `channel_status[:, 3]` | `channel_available[:, 3]` | Valid ch-3 pixels in `spatial_valid_mask` | ch 0–2 |
> |---|---|---|---|---|---|
> | 146, 147, 4026, 4033, 4034, 4257 | 16,384 NaN | 2 (unavailable) | False | 0 / 16,384 | ok, all pixels valid |
> | 1941, 1942, 2249, 3526, 3529 | 128 +inf (row 127) + 16,256 exact zeros | 2 (unavailable) | False | **0 / 16,384** | ok, all pixels valid |
>
> Why: `missing_channel_masks.classify_channel` does not stop at the non-finite test. A channel with a non-finite stripe **whose finite pixels are all one constant value** is classed as unavailable, and an unavailable channel has **all** its pixels set invalid in the spatial mask. The artefact zeros are therefore already excluded. All 11 samples are in `spatial_mask_index`, and no other local sample has a non-finite pixel.
>
> Consequences:
> - **No new mask file is needed and none was written.** The existing masks are correct for these 11 samples.
> - The images were not modified. Channels 0–2 of these samples stay usable.
> - Any loader must take ch-3 availability from `channel_available` / `channel_status`, never from `np.isfinite` alone (which would count the 16,256 zeros as valid). The RMPS dataset code does this.
> - The NIO file avoids the problem at source: fill values (|x| > 1e30) become NaN **before** the resize, so they cannot enter the min-max (`FINAL_DATA_PREPARATION_REPORT.md` §2.2).
>
> This also closes approval #5 of `FINAL_DATA_PREPARATION_REPORT.md` (masking part).

## 4. Corrections to earlier statements

- "Probably a crop or resample. Not verified", "the 201 → 128 transform and value scaling are unknown", and the centre-crop `slice(36,164)` comparison used in `tcir_io_inspection.py` / `TCIR_IO_DATASET_INSPECTION.md` §6 are **superseded** by C3–C5. That comparison used a centre window, so its R² values are approximate. Its qualitative conclusion (local ch 3 ↔ TCIR ch 3) still holds and is now confirmed at pixel level by C2.
- The `cyclone-ai/config.yaml` channel names (ch 2 "Microwave", ch 3 "Additional/Environmental") conflict with C2 plus the TCIR README order (IR1, WV, VIS, PMW). They have not been changed.
- **The channel *names* are still documentary.** The TCIR file stores no channel names. C2 proves local *i* = TCIR *i*. The names IR1/WV/VIS/PMW come from the TCIR README and paper.
- Checked: `NIO_IMAGE_TRACK_MATCHING.md` (line 83) already says Kalpana-1, INSAT-3A and INSAT-3D (from 2013) observed the region. No doc contains the looser phrase "predates routine INSAT-3D use", so no correction was needed there.

## 5. Reproduce

```
python -m src.preprocessing.tcir_resize_pipeline            # full set; refuses to overwrite without --force
python -m pytest tests/test_tcir_resize_pipeline.py
```

The exploratory searches were run from scratch scripts in `%TEMP%`, outside the project. Their raw tables are not part of the project record. The project record is the report above, produced by the tested module.
