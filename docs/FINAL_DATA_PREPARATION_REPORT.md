# Final data preparation report

Date: 2026-11-27. Status: **prepared, pending your approval.** No model has been trained.

Original datasets were only read. These are `Cyclone_Images.h5`, `Cyclone_Labels h5.npy`, everything under `data/processed/` that existed before today, `TCIR-CPAC_IO_SH.h5` and the ATLN archive. The run report records `inputs_unchanged: true`. Every output below is a new file. Nothing was downloaded.

---

## 1. Modality compatibility: patent vs. the data

The patent's modalities come from p4 and p15–16. The 4 channels come from the TCIR README order, IR1 / WV / VIS / PMW. Local *i* = TCIR *i* is confirmed at pixel level (`TCIR_LOCAL_PROVENANCE.md`, C2). The files themselves store no channel names.

| Patent modality | Data channel | Status | Evidence / limitation |
|---|---|---|---|
| Infrared (IR) | ch 0, IR1 | **Consistent** | README order. Values are ~117–348 K brightness temperature. Spearman of core mean vs. wind is −0.53 (colder cloud tops go with stronger storms). |
| Water vapour (WV) | ch 1, WV | **Consistent** | README order. Values are ~119–301 K. |
| Microwave observations | ch 3, PMW | **Mismatch (partial)** | The TCIR README describes ch 3 as a passive-microwave *rain-rate* product blended with IR. It is not raw microwave brightness temperature. Its values are mm/h-like, 0 to ~42 in the NIO train split. It is derived from microwave data but is not a "microwave observation" in the raw sense. |
| "Satellite / environmental observation" (p15, prototype dataset) | ch 2, VIS | **Mismatch** | Visible reflectance is a satellite observation, not an environmental field. It is unavailable or constant at night (see §2). |
| SST (p4) | none | **Missing** | Not in TCIR. |
| Atmospheric wind / environmental fields (p4) | none | **Missing** | Not in TCIR. There is no shear, moisture or OHC. |
| Temporal information (p4) | TCIR `info.time`, 3-hourly frames | **Available** | Per-frame time and storm ID come from TCIR `info`. There is no per-channel observation time (see the staleness note below). |

Other mismatches with the patent text, recorded here without any change to the patent:
- **p15 and p17 say the HDF5 has no intensity labels, IDs, centres or times.** That was true of the image file alone. TCIR `info`, and `Cyclone_Labels h5.npy` for the local set, provide ID, time, lon/lat, Vmax, R35 and MSLP. Those labels are verified (C1).
- **p15 describes the prototype as 21,076 samples.** 10,538 of them are unique. The rest are exact duplicates (earlier deduplication). The data is TCIR ATLN/EPAC/WPAC, **not North Indian Ocean**.
- **Observation-quality inputs** (p9: age, coverage, geometry, contamination, signal quality, sensor flags, acquisition status):
  - *Coverage* can be computed: `valid_fraction_201` and `valid_mask`.
  - *Acquisition status* can be computed: `channel_status`.
  - *Age* `a_m` **cannot** be computed per modality. TCIR gives one time per frame. The PMW product may be time-composited, but the file does not record that, so it is not assumed.
  - *Viewing geometry*, *contamination* and *sensor flags* are not in the data.

**Decisions for you (not taken):** whether "Microwave" may be described as ch 3 (PMW rain rate), and whether the 4th patent modality may be described as ch 2 (VIS). The channel names in `cyclone-ai/config.yaml` (ch 2 "Microwave", ch 3 "Additional/Environmental") conflict with the evidence above. That file was not found under the project folder in this session. It is unchanged.

## 2. Corrupted and unavailable channels

### 2.1 Local 128×128 set: the 11 broken channel-3 samples
Source: `outputs/inspection/broken_channel3_indices.csv`. Root causes: `TCIR_LOCAL_PROVENANCE.md` §3.

| Rows | What happened | Existing mask (`cyclone_channel_masks.h5`) |
|---|---|---|
| 146, 147, 4026, 4033, 4034, 4257 | TCIR ch 3 is constant 0. The local min-max divided 0 by 0, so all 16,384 pixels are NaN. | status 2 (unavailable), spatial mask all False |
| 1941, 1942, 2249, 3526, 3529 | A TCIR fill row entered the min-max. Row 127 is +inf and rows 0–126 are **artefact zeros**. | status 2 (unavailable), spatial mask all False |

Re-checked today: all 11 already have `channel_status = 2` and 0 valid ch-3 pixels in the existing mask file. The finite-pixel rule classifies "non-finite stripe + one constant value" as unavailable, so **the artefact zeros are already masked**. `TCIR_LOCAL_PROVENANCE.md` §3 says the mask "would treat them as valid zeros". That sentence is **wrong** and should get a dated correction. Channels 0–2 of these samples are ok and are kept.

**Recommendation:** no new mask file is needed for the local set. Use the existing `channel_available` / `spatial_valid_mask`. Never feed a status-2 channel as zeros. Pass it as "missing" to the reliability / missing-modality path (patent p5 explicitly warns against zeros-as-observation). The images were not modified.

### 2.2 NIO set: same rule, applied before resizing
The derived NIO file (§3) classifies every channel on the **raw 201×201** TCIR field:
- Missing means non-finite, or |x| > 1e30 (the fill value).
- Missing pixels become NaN before the resize, so a fill value can never leak into neighbouring pixels (which was the cause of the local artefacts).

| Status | ch 0 IR | ch 1 WV | ch 2 VIS | ch 3 PMW |
|---|---|---|---|---|
| 0 ok | 3191 | 3202 | 2104 | 3197 |
| 1 partial | 13 | 2 | 151 | 6 |
| 2 unavailable (NaN, mask False) | 1 | 1 | 567 | 2 |
| 3 constant (kept as observed, flagged) | 0 | 0 | 383 | 0 |

Status 3 is new. It means a finite but constant channel. All 383 cases are VIS with the single value ≈ 2.5e-8, almost certainly night-time. VIS therefore carries no information in **950 of 3205 frames (30%)**. Whether to treat status 3 as unavailable is your decision, but treating VIS status 3 as unavailable is recommended. No NIO frame was dropped.

## 3. NIO training data (new files)

Produced by `src/preprocessing/prepare_nio_tcir.py` (new, tested). It reuses `tcir_io_inspection.read_info` (restricted unpickler), `tcir_resize_pipeline.PIPELINES[DEFAULT_BEST]` and `chronological_split.run` unchanged.

| File | Content |
|---|---|
| `data/processed/nio_tcir/nio_tcir_128.h5` (577 MB, gzip) | `images` (3205,128,128,4) float32 **in TCIR physical units**, `valid_mask`, `channel_status`, `valid_fraction_201`, `original_index` (TCIR row), `storm_id`, `time`, `lon`, `lat`, `vmax_kt`, `r35_4qavg`, `mslp_hpa` |
| `data/processed/nio_tcir/nio_tcir_labels.csv` | Per-row labels, IBTrACS SID, region (AS/BB), IMD ID, split, channel status, `dv24_kt`, `ri_24h_ge30kt` |
| `data/processed/nio_tcir/nio_tcir_labels.npy` | 8-column object array in the local label layout (input to the split) |
| `data/processed/nio_tcir/nio_tcir_split_chronological.csv` | Storm-disjoint chronological split |
| `outputs/inspection/nio_tcir/nio_tcir_preparation_report.json`, `chronological_split_report.json` | Full statistics, input hashes, leakage checks, train-only normalisation statistics |

**Selection.** TCIR `data_set == "IO"`: 3205 frames, 75 storms, 2003-05-08 to 2016-12-19. SH (330 storms) and CPAC (19) are excluded. All 75 IO IDs agree with the IBTrACS ATCF ID. Frames match IBTrACS within |Vmax − USA wind| ≤ 5 kt. All 3205 rows agree with `tcir_io_frame_matches.csv` on ID and time, with 0 mismatches. Regions: Bay of Bengal 1857, Arabian Sea 1310, other (WP/MM) 21, unmatched 17.

**Labels.** Labels come from TCIR `info` unchanged. Two columns are derived and nothing else:
- `dv24_kt` is the Vmax 24 h later minus Vmax now. It is set only where the same storm has a frame exactly 24 h later (2605 rows). Otherwise it is empty, never filled.
- `ri_24h_ge30kt` = dv24 ≥ 30 kt. This is the common RI threshold. The patent names RI but gives no threshold, so **the threshold is a decision for you**. It gives 139 frames in 17 storms.

**Why the local 0–255 min-max was not reproduced.** It discards absolute brightness temperature: a −80 °C and a −40 °C cloud top both become 0. It also turns any frame containing NaN into all-NaN (H4). The file keeps physical units. Normalisation statistics (mean/std per channel) are computed **from the train split only** and stored in the report, to be applied at load time. In-file, the units differ from the local set. Mixing the two sets would need the same convention for both (see the implementation plan, §4).

**Split** (reused `chronological_split.run`, target 70/15/15 by storm count):

| | Years | Storms | Frames | AS / BB frames | Vmax max | ≥64 kt frames | RI frames (storms) | All 4 channels ok |
|---|---|---|---|---|---|---|---|---|
| train | 2003–2012 | 54 | 2194 | 894 / 1278 | 145 | 194 | 93 (12) | 1383 |
| validation | 2013–2014 | 11 | 577 | 168 / 393 | 140 | 117 | 29 (3) | 410 |
| test | 2015–2016 | 10 | 434 | 248 / 186 | 130 | 70 | 17 (2) | 302 |

**Leakage checks (all pass):**
- No storm is in more than one split.
- No train storm ends after validation starts, and no validation storm ends after test starts.
- 0 co-located ID merges were needed.
- First-observation years strictly increase.
- The 4 IBTrACS SIDs behind the 67 NIO-located crossover samples in the local set do not occur in TCIR IO, so the two sets share no storm.

**Limitations:**
- The test set has 10 storms and only 2 RI storms. RI skill on test is anecdotal and must be reported with that caveat.
- The Arabian Sea test set covers 2 seasons.
- The split replaces the "not created" status in `NIO_EVALUATION_SPLIT.md`. That doc needs a dated addendum after approval.

## 4. Ready / missing / immediately implementable

| | Status |
|---|---|
| NIO images + labels + IDs + times + masks + split | **Ready** (pending approval) |
| Local ATLN/EPAC/WPAC set + masks + chronological split | Ready (existing). Not NIO, so suitable only for pre-training or diagnostics |
| IR, WV modalities | Ready |
| Microwave modality | Only as the PMW rain-rate product (decision) |
| 4th modality | Only as VIS, 30% unusable in NIO (decision) |
| SST, wind/environmental fields | **Missing.** Would need a new dataset (not downloaded, per instructions) |
| Per-modality observation age, geometry, contamination, sensor flags | **Missing** from the data. Coverage and availability are present |
| Intensity, Δ24 h, RI labels | Ready (RI threshold is a decision) |
| Track labels | lon/lat per frame ready. Forecast-track targets can be derived from future frames in the same way as dv24 |

## 5. Reproduce and test

```
python -m src.preprocessing.prepare_nio_tcir        # refuses to overwrite without --force
python -m pytest tests/test_prepare_nio_tcir.py     # 6 tests, synthetic data
python -m pytest                                    # full suite: 68 passed
```

## 6. Open approvals
1. The derived NIO files in §3, including the decision to keep physical units.
2. The modality naming (§1). The `config.yaml` names stay unchanged until you decide.
3. Treating VIS status 3 (constant) as unavailable.
4. The RI threshold (30 kt / 24 h).
5. A dated correction to `TCIR_LOCAL_PROVENANCE.md` §3 (masking statement) and an addendum to `NIO_EVALUATION_SPLIT.md`.
6. **Still outstanding:** the 8.63 GB (8.04 GiB; 8,631,131,863 bytes) ATLN archive is on disk without your explicit approval of that download. Keep it or delete it, as you decide.

### Status update 2026-11-27 (later the same day)
- Approval #5: the `TCIR_LOCAL_PROVENANCE.md` §3 correction is written. The existing masks were already correct for all 11 broken ch-3 samples (status 2, 0 valid ch-3 pixels), so no new mask file was needed. The `NIO_EVALUATION_SPLIT.md` rewrite is done.
- Approval #2: `cyclone-ai/config.yaml` channel names were corrected to the verified order (`CHANNEL_MAPPING_VERIFICATION.md`).
- Units: all docs now use decimal GB with byte counts. The "8.04 GB" in older docs is Drive's GiB figure for the same archive.
- The `nio_tcir_128.h5` size in §3 is 577 MB (577,416,092 bytes; 551 MiB).
