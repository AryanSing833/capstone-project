# Cyclone Image Dataset Inspection

Generated 2026-11-26 by `python -I src/inspect_cyclone_h5.py` (read-only).
Machine-readable results are in `outputs/inspection/`.

| File | Contents |
|---|---|
| `dataset_summary.json` | Full results: HDF5 structure, channel and label statistics, duplicate structure, non-finite samples, alignment evidence, patent comparison |
| `channel_statistics.csv` | One row per image channel |
| `label_statistics.csv` | One row per label column |
| `file_inventory.csv` | Project root inventory, with SHA-256 for the two inspected files |
| `label_value_frequencies.csv` | Every unique value and its frequency, per label column (extra) |
| `sample_statistics.csv` | Per-sample, per-channel NaN/inf/zero/min/max/mean/std, hash, correlation with the previous sample (extra) |

The original files were not modified. Size and mtime were recorded before and after the run and matched (`originals_unchanged_during_run: true`).

| File | Bytes | SHA-256 |
|---|---|---|
| `Cyclone_Images.h5` | 5,524,948,992 | `90b4c346…f421c91` |
| `Cyclone_Labels h5.npy` | 1,822,851 | `81a327b1…f6ae85b` |

Note: the label file's actual name is `Cyclone_Labels h5.npy` (with a space), not `Cyclone_Labels_h5.npy`. `Patent.pdf` is in `Downloads/`, not in the project root.

---

## 1. Existing project (Task 1)

- The existing pipeline (`src/inspect_datasets.py`, `src/preprocessing/*`, `src/models/train_models.py`, `dashboard/`) covers the **North Indian Ocean** tabular sources only: IMD best track, IBTrACS NI and ADT-HURSAT. The models are scikit-learn baselines (`outputs/models/*.joblib`).
- No module read the HDF5 image file or the `.npy` labels. A single new module was added, `src/inspect_cyclone_h5.py`. It is read-only and does not duplicate `inspect_datasets.py`. No existing code, model or output was changed.
- `requirements.txt` does not list `h5py`. It is installed (3.14.0), but it should be added before any image pipeline work.

## 2. Image file structure (Task 2)

| Property | Value |
|---|---|
| HDF5 objects | One dataset, `/Images`. No groups. |
| Attributes | None (root and dataset) |
| Dimension labels or scales | None |
| Shape | `(21076, 128, 128, 4)`. Read as N × H × W × C from the shape alone. |
| Height × width | 128 × 128 |
| Channels | 4 |
| dtype | `float32` |
| Storage | Contiguous, uncompressed, not chunked. Fill value 0.0. |
| Value encoding | Every finite value is an **integer between 0 and 255**: 256 distinct levels per channel. The data is 8-bit quantised and stored as float. There are no units, scale factors or offsets. |

### Channel statistics (all 21,076 samples)

Percentiles come from a subsample of every 20th sample at pixel stride 2 (about 1.1 M values per channel). Every other figure comes from a full pass over the file.

| Ch | min | max | mean | std | p50 | zeros % | NaN | +inf | samples all-NaN |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 255 | 180.00 | 65.36 | 203 | 0.01 | 0 | 0 | 0 |
| 1 | 0 | 255 | 174.54 | 52.20 | 186 | 0.02 | 0 | 0 | 0 |
| 2 | 0 | 255 | 65.76 | 61.48 | 45 | 3.42 | 0 | 0 | 0 |
| 3 | 0 | 255 | 8.83 | 26.26 | 0 | **67.5** | 196,608 | 1,280 | 12 |

Cross-channel Pearson correlation (subsample):

|  | ch0 | ch1 | ch2 | ch3 |
|---|---|---|---|---|
| ch0 | 1 | 0.87 | −0.70 | −0.50 |
| ch1 | 0.87 | 1 | −0.56 | −0.46 |
| ch2 | −0.70 | −0.56 | 1 | 0.43 |
| ch3 | −0.50 | −0.46 | 0.43 | 1 |

No sample has two identical channels.

### Channel meaning

**The channels cannot be identified from the file.** It contains no channel names, attributes, dimension scales or companion metadata. The statistics show that channels 0 and 1 behave alike, channel 2 is anti-correlated with them, and channel 3 is sparse (mostly zero). None of this establishes what a channel physically is. This report does not assign names.

### Missing, corrupted and duplicate samples

- **Exact duplicates:** rows `10538–21075` are byte-identical copies of rows `0–10537`, in both the images and the labels (pair *i* ↔ *i* + 10538 for every *i*). The file holds **10,538 unique samples**. No other duplicates exist.
- **Non-finite values:** every NaN and inf is in **channel 3**. There are 22 rows, or 11 unique samples:
  - 6 unique samples where channel 3 is entirely NaN: indices 146, 147, 4026, 4033, 4034, 4257 (and their copies).
  - 5 unique samples where channel 3 is all 0 except row 127, which is +inf across all 128 columns: indices 1941, 1942, 2249, 3526, 3529 (and their copies). These look corrupted or fill-valued rather than real observations.
- Channels 0–2 have no NaN, no inf, no constant samples and no all-zero samples.
- No pixel location is NaN in every sample.

## 3. Label file structure (Task 3)

| Property | Value |
|---|---|
| Format | `.npy` v1.0, `dtype=object` (pickled), `fortran_order=True` |
| Shape | `(21076, 8)` |
| Loading | The file needs `allow_pickle`. Its pickle stream was checked first without being executed: it references only `numpy.dtype`, `numpy.ndarray` and `numpy.core.multiarray._reconstruct`. It was then loaded with a restricted unpickler that blocks every other global. |
| Column names | **None in the file** |
| Missing values | No `None`, NaN, inf or empty strings in any column |

Per-column findings. The "consistent with" column is an observation, **not** a confirmed meaning.

| Col | Type | Unique | Range / values | Consistent with (unconfirmed) |
|---|---|---|---|---|
| 0 | str (4 chars) | 3 | WPAC 8,922 · ATLN 7,144 · EPAC 5,010 | basin code |
| 1 | str (7 chars) | 485 | e.g. `200301L`. The suffix L/E/W matches col 0 for 100 % of rows. | storm ID `YYYYNN` + basin letter |
| 2 | float | 2,101 | −179.8 to 179.0. The ranges by col 0 fall inside the matching basin's longitudes. | longitude (°E) |
| 3 | float | 458 | 1.6 to 51.7, never negative | latitude (°N) |
| 4 | str (10 digits) | 7,077 | All parse as `YYYYMMDDHH`. Range 2003-01-11 18Z to 2016-12-28 06Z. Hours are 00, 03, …, 21. | time stamp (UTC not stated) |
| 5 | float | 75 | 10 to 168, all integers, 80.5 % multiples of 5 | maximum wind (kt?) |
| 6 | float | 399 | 0 to 375. Zero in 95 % of rows where col 5 < 34, and in 11 % of rows where col 5 ≥ 34. | wind-radius-like quantity (e.g. 34-kt radius?) |
| 7 | float | 136 | 879 to 1024, all integers. Correlation with col 5 is −0.96. | central pressure (hPa?) |

The labels are therefore **mixed**: three categorical or identifier columns (0, 1, 4) and five numeric columns. If col 5 or col 7 is confirmed as wind or pressure, the labels contain intensity information. The metadata the patent describes as absent does exist here, in candidate form: storm ID, time stamp and location. Each column's meaning still has to be confirmed from the dataset's provenance documentation.

Other observations:
- **Year distribution** (unique half): 2003–2008 account for about 86 % of samples. Coverage drops sharply after that: 2009 has 66 samples, 2011 has 22 and 2014 has 13. 2015 and 2016 have 588 and 557.
- **Temporal sampling** (unique half, within each storm ID): every storm is a contiguous block in time order, with no repeated or backwards time steps. The step is usually **3 h** (7,353 steps). Many gaps are irregular: 15 h (1,652), 12 h (365), and so on, up to a maximum of 279 h. Records per storm range from 1 to 86.
- 42 rows have a year in col 1 that differs from the year in col 4 by exactly one. These are storms that cross a year boundary, not errors.
- **No North Indian Ocean (NI) samples.** The dataset does not overlap the project's existing IMD / IBTrACS-NI pipeline.

## 4. Image–label alignment

- The row counts match: 21,076 and 21,076.
- **There is no explicit join key.** The HDF5 file holds no index, ID or time stamp, so correspondence can only be assumed **by position**.
- Indirect evidence supports positional alignment:
  - Consecutive images whose label rows share a storm ID have a median correlation of 0.75 (ch0), 0.79, 0.62 and 0.68.
  - At storm-ID boundaries the median drops to 0.12, 0.09, 0.10 and 0.03.
  - Duplicate images pair exactly with duplicate label rows (10,538 of 10,538).
- This is strong circumstantial evidence, not verification. It cannot rule out a constant offset within a storm.

## 5. Patent compatibility (Task 4)

Sources: Patent.pdf §D (Detailed Description), §G (Working Prototype) and §G (Existing Data).

| Item | Patent | Dataset | Status |
|---|---|---|---|
| Sample count | 21,076 | 21,076 rows, of which **10,538 are unique** | Partial mismatch |
| Image size | 128 × 128 | 128 × 128 | Match |
| Channel count | 4 | 4 | Match |
| dtype | float32 | float32, but holds integer values 0–255 with no units | dtype matches; physical units undocumented |
| Channel identities | IR, WV, MW, "satellite/environmental" | No channel metadata of any kind | **Not verifiable** |
| SST, atmospheric wind and environmental fields as modalities | Listed in §3 and §D | Not present as separate arrays | Missing |
| Observation-quality metadata *a_m* (age, coverage, viewing geometry, contamination, sensor flags, acquisition status) | Inputs to *q_m = Q_m(x_m, a_m)* | None | **Missing** |
| Per-modality observation time (staleness *a_m = t_pred − t_obs*) | Required for *q_age* | At most one time stamp per sample (col 4); none per channel | **Missing**. All four channels share one time, so staleness cannot differ between modalities. |
| Intensity labels, centre location, cyclone ID, times | §G says the HDF5 has none of these and that "no target labels nor temporal metadata" exist | The HDF5 alone has none. The `.npy` has candidate storm ID, time stamp, latitude/longitude, a wind-like value and a pressure-like value. | **Patent text inconsistent with the label file**. Reconcile after confirming semantics. |
| Rapid-intensification (RI) label | RI risk output | No explicit RI column | Missing. Derivable from col 5 only once it is confirmed as wind, and only where the 24 h window has no gaps. |
| Reliability and uncertainty labels | *L_reliability*, *L_uncertainty* | None | Missing. The patent allows pseudo-labels from controlled degradation. |
| Track output | Listed as an output | Candidate latitude/longitude (cols 2–3) | Available, unconfirmed |
| Temporal sequences for *h_t* | Temporal model | Time-ordered per storm, 3 h base step, irregular gaps | Usable with gap handling |
| Missing-modality cases | Modality- and channel-level missingness | Channel 3: 6 unique samples all-NaN and 5 unique samples with +inf rows | Present, but rare |
| Basin | Not specified | ATLN, EPAC, WPAC only | Mismatch with the project's NI focus |

No channel was renamed or reinterpreted to make it fit the patent.

## 6. Data quality problems

1. **50 % duplication.** The file is two stacked copies of the same 10,538 samples. A random split would leak test samples into training.
2. **The channel identities are undocumented.** The patent's IR/WV/MW/environmental assignment cannot be checked against the file.
3. **The label columns have no names.** Meanings and units (kt? hPa? which wind-radius quadrant?) are inferred, not documented. The time zone of col 4 is not stated.
4. **Channel 3 is corrupted** in 5 unique samples (a row of +inf with zeros everywhere else) and **missing** in 6 (all-NaN). It is also very sparse, with 67.5 % zeros overall.
5. **8-bit quantised data stored as float32.** The original physical values (for example brightness temperature) cannot be recovered without the source scaling.
6. **No per-modality quality metadata or acquisition time**, which the patent's *Q_m* and staleness terms need.
7. **Irregular temporal sampling** (3 h base step, gaps up to 279 h) and **uneven year coverage** (2009–2014 are sparse).
8. **Basin mismatch.** There are no NI storms, so these images cannot be joined to the existing IMD / IBTrACS-NI targets.
9. `h5py` is missing from `requirements.txt`. The labels need `allow_pickle` to load; use a restricted unpickler.

## 7. Missing information (needs input from the dataset owner or the Kaggle page)

- The channel names, the sensors and products behind them, and the 0–255 scaling (min and max per channel, or the inverse transform).
- The label column names, units and time zone. What col 6 represents.
- Whether the duplicate second half is intentional (an augmentation placeholder?) or an export error.
- Per-channel acquisition times and any quality or flag fields.
- How the image centre was chosen: is each image centred on the storm position in cols 2–3?

## 8. Recommended preprocessing (not executed — awaiting approval)

1. **Deduplicate by index**. Use rows `0–10537` and keep the mapping to the original indices. Do not edit the source files.
2. **Split by storm ID (col 1)**, and preferably by year, to prevent temporal leakage within a storm.
3. **Treat channel 3 NaN and +inf samples as explicit missing-modality cases.** Carry a mask and flag through the pipeline. Do not delete them, do not zero-fill silently, and do not impute pixels. This matches the patent's missing-modality and latent-reconstruction path.
4. **Keep the native 128 × 128 resolution.** Compute any scaling statistics on the training split only, after confirming what the channels and their scaling are.
5. **Build temporal sequences per storm**, using a time-delta feature and explicit gap handling. Set a maximum allowed gap. Derive RI targets only on windows with no gaps.
6. **Confirm the semantics of label columns 5, 6 and 7** before using any of them as a training target.
7. Add the observation-quality inputs that can actually be computed: the channel-missing flag, the fraction of non-finite or zero pixels, and the time since the previous sample. Document that the other inputs to *a_m* are unavailable.
8. Add `h5py` to `requirements.txt`. Read the HDF5 in sample chunks, because the file is contiguous and uncompressed.
9. Decide how to reconcile this multi-basin dataset with the NI-focused IMD pipeline. They cannot be merged by storm.

Nothing was resized, normalised, removed, relabelled or trained.
