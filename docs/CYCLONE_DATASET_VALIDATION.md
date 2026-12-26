# Cyclone Dataset — Phase 2 Validation and Deduplication

Generated 2026-11-26. Inputs: `Cyclone_Images.h5` and `Cyclone_Labels h5.npy` (project root).
Both were opened read-only. Phase 1 report: `docs/CYCLONE_DATASET_INSPECTION.md`.

All column meanings below are **inferred from the values, not documented in the files**.
Nothing here names a column officially or creates a target.

---

## 1. Summary

| Check | Result |
|---|---|
| Originals unchanged | Yes. Size, mtime and SHA-256 identical before and after |
| Duplicate relationship | Rows 10538–21075 are exact copies of rows 0–10537 (image bytes **and** label row) |
| Unique image–label pairs | 10,538 |
| Image-only or label-only matches | 0 and 0 (no conflicts) |
| Processed copy verified byte-for-byte | Yes, 10,538 rows, 0 mismatches, 0 duplicates left |
| Image–label alignment | Supported by evidence (positional; no join key in the HDF5) |
| Labels contain intensity | Yes, continuous (cols 5 and 7). No categorical intensity column |
| Storm IDs and timestamps | Present and well formed for all 10,538 rows |
| Group split by storm | Created as a **proposal**, 0 storms shared between splits |
| Tests | 31 passed (19 new, 12 existing), 0 failed |

---

## 2. Duplicate verification

Rule: a row is a duplicate only if its image bytes **and** its label row are identical to an
earlier row. Floats are compared bit-exactly. Every hash match was re-checked by a direct byte
comparison before exclusion. The first occurrence is kept.

| Quantity | Value |
|---|---|
| Rows | 21,076 |
| Unique (image, label) pairs | 10,538 |
| Duplicate rows | 10,538 |
| Distinct images / distinct label rows | 10,538 / 10,538 |
| Same image, different labels | 0 |
| Same labels, different image | 0 |
| Row *i* + 10538 is a copy of row *i* for every *i* | True |
| Byte re-verification mismatches | 0 |

Whether the duplicated half was intentional is unknown. No sample was dropped silently: all
21,076 rows are listed in `outputs/inspection/duplicate_mapping.csv`.

### Mapping file columns

| Column | Meaning |
|---|---|
| `original_index` | Row in the original files (0–21075) |
| `retained_index` | Row in the processed files that holds this sample |
| `duplicate_status` | `retained_has_duplicates`, `unique`, or `duplicate_excluded` |
| `duplicate_source_index` | For excluded rows, the original row it duplicates |
| `label_col1`, `label_col4` | Storm ID and timestamp, for cross-checking |
| `image_blake2b_128`, `label_blake2b_128` | Content hashes |
| `nonfinite_channels` | Channels containing NaN/inf in that image |

Status counts: 10,538 `retained_has_duplicates`, 10,538 `duplicate_excluded`, 0 `unique`.

---

## 3. Processed dataset

| File | Contents |
|---|---|
| `data/processed/cyclone_images_unique.h5` | `/Images` (10538, 128, 128, 4) float32, plus `/original_index` |
| `data/processed/cyclone_labels_unique.npy` | (10538, 8) object array, same columns and values |

- Rows were copied byte-for-byte in original order. No resizing, normalisation, NaN/inf
  replacement, cleaning or channel renaming.
- HDF5 attributes record the source filenames, source SHA-256s, the duplicate rule and that
  the channel names are undocumented.
- Labels stay in the original storage format (pickled object array) so Python types
  (`str`, `float`) are preserved exactly. The only header difference is `fortran_order`
  (original `True`, processed `False`); values are identical. Load it with
  `src.inspect_cyclone_h5.load_object_npy`, which allows only numpy array types. A
  non-pickled typed copy can be added later if wanted.

SHA-256: images `624cb71c…a61a`, labels `237feacc…d6f7` (full values in
`deduplication_report.json`).

### Samples with non-finite values (retained, flagged, not removed)

All are in channel 3 only. Original indices: 146, 147, 1941, 1942, 2249, 3526, 3529, 4026,
4033, 4034, 4257 (11 samples). Their label rows are in `deduplication_report.json`.

---

## 4. Image–label alignment

The HDF5 has no ID or timestamp, so alignment can only be positional. Evidence from
consecutive-image correlation (channels 0–1, pixel stride 2) on the processed data:

| Measure | Value |
|---|---|
| Median correlation, consecutive images, same storm | 0.77 |
| Median correlation at the 484 storm boundaries (labels as stored) | 0.11 |
| Same, if labels were shifted by ±1, ±2, ±3 rows | 0.73–0.76 |
| Offset giving the lowest boundary correlation | **0** |
| Storm boundaries that are local correlation minima | 92% |
| Storm boundaries that are image breaks (r < 0.3) | 77% |

Labels shifted by any amount make the label boundaries stop matching the image breaks, so the
stored order is the aligned one. This is strong evidence, not proof.

Caveat: 655 image breaks exist, and 43% of them fall inside a storm. These coincide with time
gaps (see §6) and are expected, but they mean the check cannot rule out a local swap inside a
storm.

---

## 5. Label meanings (inferred) — `outputs/inspection/label_analysis.csv`

| Col | Inferred meaning | Kind | Key evidence | Confidence |
|---|---|---|---|---|
| 0 | Basin: ATLN / EPAC / WPAC | categorical metadata | 3 values; 100% consistent with ID suffix | high |
| 1 | Storm ID `YYYYNNB` | identifier | 100% pattern match; 485 IDs; all contiguous | high |
| 2 | Longitude, °E | position | −179.8…179.0; plausible per-basin ranges | high |
| 3 | Latitude, °N | position | 1.6…51.7; median track speed 17.7 km/h | high |
| 4 | Time `YYYYMMDDHH` (zone undocumented) | timestamp | 10,538/10,538 parse; 3-hourly hours only | high |
| 5 | Max sustained wind (units consistent with kt) | **continuous intensity** | integers 10–168; 80.5% multiples of 5; r = −0.96 with col 7 | medium-high |
| 6 | Wind-radius-like size (e.g. R34) | continuous size | 95% zero when col 5 < 34, 6–18% zero when ≥ 34 | medium |
| 7 | Min central pressure (units consistent with hPa) | **continuous intensity** | integers 879–1024; median falls monotonically with col 5 | medium-high |

**Conclusion:** the labels are continuous intensity values (col 5, col 7) plus track
metadata. There is no categorical intensity column, no rapid-intensification label and no
reliability label. Nothing was derived or added.

Hypothesis (unverified): the layout, basins, 2003–2016 range and 3-hourly sampling resemble
the TCIR benchmark info table (Chen et al., 2018). Confirm from the dataset source before
naming columns or choosing targets. This would not identify the image channels.

Wind distribution (col 5): p5 20, median 40, p95 115, max 168. 3,818 rows below 34, 104 rows
at 137 or above, so the high end is sparse.

---

## 6. Storm IDs and timestamps

| Check | Result |
|---|---|
| IDs matching `^\d{4}\d{2}[A-Z]$` | 100% |
| IDs in more than one basin | 0 |
| IDs whose rows are contiguous | 485 / 485 |
| Duplicate (ID, time) pairs | 0 |
| Non-increasing time steps within an ID | 0 |
| Timestamp range | 2003-01-11 18:00 to 2016-12-28 06:00 |
| Year in time minus year in ID | 0 for 10,517 rows; +1 for 21 (storms crossing New Year) |
| Same place and time under two IDs (≤ 100 km) | 0 pairs |
| Records per storm | min 1, median 18, max 86 |

Time steps within a storm: 3 h for 7,353 steps, 15 h for 1,652, 12 h for 365, and a long tail
up to 279 h. 22 steps imply translation speeds above 80 km/h (max 101 km/h); these are probably
across time gaps or extratropical transition and are flagged only.

Forecast-horizon feasibility (counts only, no targets created): an exact +6 h record exists for
4,885 samples, +12 h for 898, +24 h for 8,120. 442 samples show a 24 h rise of ≥ 30 in col 5;
that matches the usual RI definition only if col 5 is wind in kt.

**IDs are usable as a group key**, so a storm-grouped split was prepared.

---

## 7. Storm-grouped split (proposal, pending approval)

File: `data/processed/cyclone_split_by_storm.csv` (one row per processed sample:
`retained_index`, `original_index`, basin, storm ID, time, `split_group`, `split`).

Method: whole storms only; basin-stratified greedy fill to 70/15/15 row fractions; order set
by a seeded permutation (seed 20261126). Re-running with the same seed gives the same split.
Storms are never split, and storms that co-occur in place and time would be merged (none did).

| Split | Rows | Fraction | Storms | ATLN | EPAC | WPAC |
|---|---|---|---|---|---|---|
| train | 7,329 | 69.5% | 331 | 2,477 | 1,734 | 3,118 |
| validation | 1,590 | 15.1% | 77 | 546 | 374 | 670 |
| test | 1,619 | 15.4% | 77 | 549 | 397 | 673 |

Storms in more than one split: **0**.

Limitations:
- **Year imbalance.** 86% of rows are 2003–2008; 2009–2014 together have 374 rows. Validation
  has no 2009 rows; test has none from 2010, 2011 or 2013. The split is not stratified by year
  and is not a chronological hold-out.
- **Not a temporal split.** Different storms from the same season can be in train and test.
  If the evaluation must be strictly out-of-time, a year-based split is needed instead; that
  choice is yours.
- The split is proposed only. It is not yet the final evaluation split.

---

## 8. Validation tests

`python -m pytest -q` → **31 passed, 0 failed** (about 4 min, dominated by the existing
`test_train_models.py`).

New test files (existing tests untouched):

- `tests/test_deduplicate_cyclone_data.py` (7 tests): exact duplicate removal with NaN/inf
  preserved bit-for-bit; originals unchanged; same image with different label is **not** a
  duplicate; a one-ULP float label difference is detected; no-duplicate input keeps every row;
  refuses to overwrite outputs; image/label count mismatch stops before writing; out-of-order
  HDF5 reads.
- `tests/test_validate_labels.py` (12 tests): ID checks accept valid and reject 4 kinds of
  invalid IDs; split is deterministic and leak-free; co-located IDs are grouped; alignment
  check detects row shifts of 0, 1 and 2; outputs written and overwrite refused; split skipped
  when IDs are invalid.

Fixed during this phase:
- `track_checks` and `split_summary` crashed on unparseable timestamps. They now skip those
  rows; unparseable timestamps are still counted by `identifier_checks` and block the split.
- Two test fixtures produced invalid dates and a numpy-scalar label. The fixtures were
  corrected. The safe loader rejecting numpy scalars is deliberate and was left as is.

Warnings: one `RuntimeWarning: Mean of empty slice` from a synthetic alignment test (all-NaN
row); one joblib core-count warning from an existing test. Neither affects results.

---

## 9. Outputs

| Path | New in Phase 2 |
|---|---|
| `src/preprocessing/deduplicate_cyclone_data.py` | yes |
| `src/preprocessing/validate_labels.py` | yes |
| `data/processed/cyclone_images_unique.h5` | yes |
| `data/processed/cyclone_labels_unique.npy` | yes |
| `data/processed/cyclone_split_by_storm.csv` | yes (proposal) |
| `outputs/inspection/deduplication_report.json` | yes |
| `outputs/inspection/duplicate_mapping.csv` | yes |
| `outputs/inspection/label_analysis.csv` | yes |
| `outputs/inspection/label_validation.json` | yes (full detail behind §4–§7) |
| `tests/test_deduplicate_cyclone_data.py`, `tests/test_validate_labels.py` | yes |

Reproduce: `python -m src.preprocessing.deduplicate_cyclone_data` then
`python -m src.preprocessing.validate_labels`. Both refuse to overwrite unless `--force`.

---

## 10. Open items needing your decision or external confirmation

1. Confirm label column names and units (cols 5, 6, 7 especially) and the time zone.
2. Confirm channel identities and their 0–255 scaling. Still unverified against the patent's
   IR / WV / MW / environmental assignment.
3. Approve the storm-grouped split, or choose a year-based / chronological split instead.
4. Decide how to treat the 11 samples with broken channel 3 (currently kept and flagged).
5. The patent's 21,076-sample figure counts the duplicated half; only 10,538 are distinct.
6. Quality metadata, per-channel timestamps, SST/atmospheric inputs, RI and reliability labels
   are still absent (see Phase 1 §7).

---

## 11. Addendum (2026-11-26): chronological split and missing-channel masks

Two project-owner decisions recorded on 2026-11-26 supersede items 3 and 4 in §10.

### 11.1 Chronological storm-disjoint split (supersedes §7)

Script: `src/preprocessing/chronological_split.py`. Outputs:
`data/processed/cyclone_split_chronological.csv` and
`outputs/inspection/chronological_split_report.json`. Status: **created, pending approval**.
`data/processed/cyclone_split_by_storm.csv` (§7) is left in place, unmodified, and must not be used.

Method: every storm is assigned whole to one split. Storms are ordered by the calendar year of
their first observation: oldest years go to train, the middle years to validation, the newest
to test. The year cut is the one whose storm fractions are closest to 70/15/15 (squared error).
Ties are broken on row fractions. There is no random step, so the split is fully reproducible.
The split is only written if label column 1 passes every identifier check (it did: 485 IDs,
100% pattern match, contiguous, no backwards time steps, no ID in two basins).

| Split | First-obs. years | Storms | Rows | Row fraction | ATLN rows | EPAC rows | WPAC rows |
|---|---|---|---|---|---|---|---|
| train | 2003–2007 | 314 (64.7%) | 7,839 | 74.4% | 2,670 | 2,087 | 3,082 |
| validation | 2008–2011 | 85 (17.5%) | 1,345 | 12.8% | 657 | 417 | 271 |
| test | 2012–2016 | 86 (17.7%) | 1,354 | 12.8% | 245 | **1** | 1,108 |

Checks:
- Storm IDs in more than one split: 0. Merged groups in more than one split: 0.
- First-observation years strictly increase across splits: yes.
- No train storm ends after the first validation observation (2008-01-13 03:00), and no
  validation storm ends after the first test observation (2012-07-31 09:00).
- All 10,538 rows are present in the CSV.

Col 5 (wind-like, kt if the inferred meaning holds), median / p95 / max: train 40 / 115 / 155;
validation 40 / 90 / 135; test 45 / 120 / 168. Rows ≥ 64: 2,130 / 239 / 447. Rows ≥ 96:
864 / 43 / 190.

Limitations:
- **70/15/15 cannot be met exactly.** 2003–2007 holds 314 storms, so train is 64.7% of storms
  (74.4% of rows). The next-best cuts keep train at 2003–2007 and only move the
  validation/test boundary (2008–2010 / 2011–2016, or 2008–2012 / 2013–2016).
- **Basin shift in test.** Test has a single EPAC row (one storm) and is 82% WPAC. EPAC test
  metrics will not be meaningful, so per-basin results on test need to be reported with this caveat.
- **Intensity shift.** Validation contains few strong storms (43 rows ≥ 96) while test has
  190. Model selection on validation may under-represent the high-intensity range.

### 11.2 Missing-channel masks (supersedes §10 item 4)

Decision: samples with a broken channel 3 are **not deleted**. Valid channels are preserved,
channel 3 is marked unavailable, and channel-level and spatial masks are generated for
missing-modality and reliability evaluation.

Script: `src/preprocessing/missing_channel_masks.py`. Outputs:
`data/processed/cyclone_channel_masks.h5`, `outputs/inspection/broken_channel3_indices.csv`,
`outputs/inspection/missing_channel_report.json`. Image and label files are read only.

Rules (applied to every channel of every sample):
- pixel invalid = NaN or ±inf;
- channel **unavailable** = has non-finite pixels and all its finite pixels share one constant
  value (all-NaN, or a fill value plus a non-finite stripe); every pixel is marked invalid;
- channel **partial** = has non-finite pixels and finite pixels vary; only non-finite pixels
  are marked invalid.

Mask file: `channel_available` (N, C) bool, `channel_status` (N, C) uint8 (0 ok, 1 partial,
2 unavailable), `nonfinite_pixel_count` (N, C), `spatial_mask_index` (K,),
`spatial_valid_mask` (K, 128, 128, 4) bool (True = valid), `original_index`. Samples not listed
in `spatial_mask_index` are fully valid. The file records the source image SHA-256
(`624cb71c…a61a`, the deduplicated images).

Result (10,538 samples): channels 0–2 are `ok` for every sample. Channel 3 is `unavailable` for
**11** samples, `partial` for none. No channel was constant without also having non-finite
pixels.

| Retained idx | Storm | Time (raw) | Basin | Split | Pattern |
|---|---|---|---|---|---|
| 146 | 200305L | 2003072215 | ATLN | train | all NaN |
| 147 | 200305L | 2003072218 | ATLN | train | all NaN |
| 1941 | 200529L | 2005112909 | ATLN | train | 0 fill + row 127 +inf |
| 1942 | 200529L | 2005112912 | ATLN | train | 0 fill + row 127 +inf |
| 2249 | 200608L | 2006092106 | ATLN | train | 0 fill + row 127 +inf |
| 3526 | 201511L | 2015101115 | ATLN | test | 0 fill + row 127 +inf |
| 3529 | 201511L | 2015101215 | ATLN | test | 0 fill + row 127 +inf |
| 4026 | 200403E | 2004071800 | EPAC | train | all NaN |
| 4033 | 200403E | 2004071900 | EPAC | train | all NaN |
| 4034 | 200403E | 2004071903 | EPAC | train | all NaN |
| 4257 | 200411E | 2004090921 | EPAC | train | all NaN |

Train has 9 of these samples and test has 2, so missing-modality evaluation on test rests on
2 natural cases. Synthetic channel dropout will be needed for a broader evaluation.

Not done: deletion, imputation, zero-filling, editing of image values. NaN/inf remain in the
processed images, so loaders must apply the masks before use.

### 11.3 Tests

`python -m pytest -q` → **39 passed, 0 failed** (224.7 s). New files (existing tests untouched):
- `tests/test_missing_channel_masks.py` (4 tests): classification rules (ok, all-NaN,
  fill + inf stripe, partial); masks keep every sample and leave image values unchanged; fill
  values in an unavailable channel are marked invalid; CSV and report contents; overwrite
  refused without `--force`; row-count mismatch stops before writing.
- `tests/test_chronological_split.py` (4 tests): all year cuts are enumerated and ranked;
  split is storm-disjoint, chronological, keeps every row and is byte-identical on re-run;
  overwrite refused; no split is written when identifiers fail validation.

Warnings: the same two as in §8 (an empty-slice warning from a synthetic test and the joblib
core-count warning).

### 11.4 Original files

| File | Size (bytes) | Modified (IST) | SHA-256 now | Matches Phase 1/2 record |
|---|---|---|---|---|
| `Cyclone_Images.h5` | 5,524,948,992 | 2026-11-26 19:39:15 | `90b4c346…1c91` | yes |
| `Cyclone_Labels h5.npy` | 1,822,851 | 2026-11-26 19:39:15 | `81a327b1…ae85b` | yes |

### 11.5 Still open

1. Approve the chronological split (or choose one of the alternative year cuts).
2. `docs/CHANNEL_MAPPING_VERIFICATION.md` is referenced by the mask file attribute but has
   **not been written**. Channel identities remain unverified.
3. Items 1, 2, 5 and 6 in §10 are unchanged.

> **Update 2026-11-27:** item 2 is closed. `docs/CHANNEL_MAPPING_VERIFICATION.md` now exists, and the channel identities are verified at pixel level: ch 0 = IR, ch 1 = WV, ch 2 = VIS, ch 3 = PMW rain rate.
