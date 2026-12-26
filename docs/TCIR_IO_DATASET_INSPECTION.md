# TCIR `CPAC_IO_SH` Dataset Inspection

Date: 2026-11-27. Approved as option 1 on 2026-11-26.

Script: `src/preprocessing/tcir_io_inspection.py`, which uses `src/preprocessing/tcir_io_structure.py` for the HDF5 walk. Tests: `tests/test_tcir_io_inspection.py`.

Outputs, all in `outputs/inspection/`:
- `tcir_io_summary.json`
- `tcir_io_storms.csv`
- `tcir_io_channel_statistics.csv`
- `tcir_io_frame_matches.csv` (per-frame IO matches)
- `tcir_io_run.log`

Nothing was resized, normalised, merged, removed or imputed. All 7 inputs had the same size, mtime and sha256 before and after the run (`inputs_unchanged: true`).

## 1. Acquisition and integrity

| Item | Value |
|---|---|
| Source folder | https://drive.google.com/drive/folders/19Jo9iLi2b5qFoPan78SyojBxDHr-egJw (linked from github.com/BoyoChen/TCIR) |
| Download URL | `https://drive.usercontent.google.com/download?id=1nvDQvgcC5GlXIZuQNtSjL7tmRPunyOsG&export=download&confirm=t` |
| Archive | `data/external/tcir_io/archive/TCIR-CPAC_IO_SH.h5.tar.gz`, set to read-only |
| Size | 4,444,961,287 bytes, equal to the server `Content-Length`. Server `Last-Modified` 2024-09-15 |
| SHA-256 | `baaaa9653029dc6d2c85dcc558aebf6088abe5c1c8bbbb1778a0b12a66c08707`, recorded in `DOWNLOAD_SOURCE.txt` and `.sha256`. It was re-verified during the inspection run |
| Integrity | `gzip -t` OK. The tar listing (`tar -tvzf`, exit 0) shows one member: `TCIR-CPAC_IO_SH.h5`, 14,946,981,856 bytes, 2018-09-18, owner `boyochen/cllab` |
| Extracted | `data/external/tcir_io/extracted/TCIR-CPAC_IO_SH.h5`. The size equals the tar header. The archive was left unchanged |

No checksum is published upstream, so the SHA-256 identifies this copy. It does not prove that the copy matches the author's original.

## 2. HDF5 structure

| Path | Kind | Shape | Dtype | Notes |
|---|---|---|---|---|
| `/info` | group | – | – | pandas `fixed` frame (PyTables, `pandas_version 0.15.2`), 8 columns |
| `/info/axis0` | dataset | (8) | S9 | column names |
| `/info/axis1` | dataset | (23118) | int64 | row index 0…23117, contiguous |
| `/info/block0_items` / `block0_values` | dataset | (5) / (23118, 5) | S9 / float64 | `lon, lat, Vmax, R35_4qAVG, MSLP` |
| `/info/block1_items` / `block1_values` | dataset | (3) / VLARRAY (1) | S8 / object | `data_set, ID, time`, stored as one pickled numpy object array (protocol 2) |
| `/matrix` | dataset | (23118, 201, 201, 4) | float32 | no chunking, compression or attributes |

**Security:** before anything was decoded, the pickled string block was scanned opcode by opcode. Its only globals are `numpy.core.multiarray._reconstruct`, `numpy.ndarray` and `numpy.dtype`. It was decoded with the project's numpy-only unpickler, and PyTables was not used. A test confirms that any other global is refused.

The file stores no channel names, units or scaling attributes.

## 3. Samples and label schema

- **23,118 frames**, one `info` row per frame, aligned by row position.
- **8 label columns:** `data_set`, `ID`, `lon`, `lat`, `time` (`YYYYMMDDHH`), `Vmax` (kt), `R35_4qAVG` (nmi), `MSLP` (hPa).
- These are the same 8 fields, in the same order, as the 8 unnamed columns of the local label file.
- No NaN in any label column, and no unparseable time.
- No duplicate (`ID`, `time`) rows. Every `ID` matches `YYYYNN[A-Z]`.
- Hours are all eight 3-hourly synoptic hours (00–21 UTC).
- Longitude is 0–360° East. The local labels use −180 to 180.
- **424 unique storm IDs.**
- **4,132 SH rows have an ID year different from the time year**, for example `200401S` starting 2003-09-29. This looks consistent with a Southern Hemisphere season-year convention. It is not corrected here.

| `data_set` | Frames | Storms | ID suffix | Lat | Lon (°E) | Years present | Vmax (kt) | MSLP (hPa) |
|---|---|---|---|---|---|---|---|---|
| CPAC | 1,479 | 19 | C | 6.0 to 47.6 | 129.1–243.8 | 2003–06, 2008–10, 2013–15 | 15–140 | 900–1012 |
| **IO** | **3,205** | **75** | **I** | **0.7 to 28.5 N** | **46.0–103.5** | **2003–2016, every year** | **15–145** | **898–1010** |
| SH | 18,434 | 330 | S | −41.0 to −3.8 | 32.5–218.3 | 2003–2016 | 15–155 | 879–1010 |

**Every IO row is in the Northern Hemisphere.** The South Indian Ocean is contained in `SH`. So in this file, **IO means the North Indian Ocean.** §2 of `NIO_STORM_MATCHING_REPORT.md` confirms this storm by storm.

Further IO label checks:
- IO frames per year run from 131 (2009) to 322 (2013).
- The within-storm step is 3 h in 3,129 of the 3,130 gaps (one gap is 9 h).
- R35 runs 0–167.5 nmi, and is zero in 1,741 frames.

## 4. Image dimensions and channel statistics

The images are **201 × 201 × 4, float32**, and the values are physical, not 0–255. Statistics below are for the full 201 × 201 grid. The CSV also gives a centre 128 × 128 index window, which is analysis only and was not written anywhere.

| Ch | TCIR README name | IO min–max | IO mean | Fraction of whole-number values | Zero fraction | Physical reading (evidence, not assumption) |
|---|---|---|---|---|---|---|
| 0 | IR1 | 166.1–344.6 | 265.0 | 0.01 | 0 | Range of brightness temperature in K |
| 1 | WV | 122.6–268.8 | 235.2 | 0.01 | 0 | Range of water-vapour brightness temperature in K (colder than ch 0) |
| 2 | VIS | 2.5e-8 to 2.2 | 0.44 | 0 | 0 | Reflectance-like value. Missing at night (see §5) |
| 3 | PMW | about −1.7e-15 to 44.4 | 0.49 | 0.58 | 0.58 | Rain-rate-like value, mostly zero. The paper names CMORPH as the source |

IO physical signatures, with `n` = frames where that channel is OK:
- **Rank correlation of the central 21 × 21 mean with Vmax:** ch0 −0.55, ch1 −0.54, ch2 +0.06, ch3 +0.45.
  - Colder cloud tops and more rain go with stronger storms, as expected for IR, WV and rain.
- **Correlation of frame means:** ch0–ch1 0.96, ch0–ch3 −0.85, and ch2 with every other channel about 0.
- **Ch2 by local solar time:** the mean is 0.55 by day and 0.13 by night. 72.5% of night frames are not OK, against 0.4% by day.
  - This daylight dependence is the signature of a visible channel.
  - The other channels show no day/night difference.

Taken together, these support the README order IR1, WV, VIS, PMW. **The file itself does not state the order**, so it remains documented and physically consistent, not proven.

## 5. Missing and corrupted data

Status codes are the same as `missing_channel_masks.py`: 0 = all finite, 1 = partial, 2 = all non-finite.

| `data_set` | ch0 ok / partial / unavailable | ch1 | ch2 | ch3 |
|---|---|---|---|---|
| CPAC | 1285 / 194 / 0 | 1477 / 2 / 0 | 492 / 540 / 447 | 1464 / 15 / 0 |
| **IO** | **3191 / 13 / 1** | **3202 / 2 / 1** | **2487 / 357 / 361** | **3197 / 6 / 2** |
| SH | 16800 / 1610 / 24 | 18371 / 39 / 24 | 11277 / 4142 / 3015 | 18385 / 28 / 21 |

- **IO:**
  - 2,472 of 3,205 frames have all 4 channels OK.
  - Almost all the gaps are in ch 2 (VIS), and they are night-driven.
  - Ch 2 is constant across the frame in 589 IO frames (4,125 frames over all basins).
  - The constant value is not identified here; these frames are kept and flagged.
- **Finite fill values:** SH ch 3 contains about 134,670 pixels equal to **9.96921e36**, the netCDF default float fill. They are *finite*, so the non-finite test does not mark them missing. **They do not occur in IO.**
  - They distort the SH and ALL ch3 mean and std in the CSV, and they trigger a numpy warning in the SH correlation step.
  - Any reuse of SH must treat 9.96921e36 as missing.
- **Signed zero:** 91 IO ch3 pixels are tiny negatives (about −1e-15). This is floating-point residue, not corruption.
- **No frames or rows were removed.** The per-frame IO channel status is in `tcir_io_frame_matches.csv` (`ch0_status`…`ch3_status`).

## 6. Comparison with the local, TCIR-derived dataset

The local file holds ATLN, EPAC and WPAC, and the IO file holds CPAC, IO and SH. **No storm ID or (time, position) pair is shared**, with 0 co-located frames. So frame-to-frame identity cannot be tested with this file. The comparison below is distributional only.

| | Local (10,538 frames) | TCIR IO |
|---|---|---|
| Grid | 128 × 128 | 201 × 201 |
| Values | whole numbers 0–255 | physical floats |
| NaN | ch 3 only (11 frames) | all channels, mostly ch 2 |

### 6.1 Result with the verified geometry (rerun 2026-11-27; this is the result of record)

Every IO frame and channel was first put through the verified local pipeline (`TCIR_LOCAL_PROVENANCE.md` C3–C5):
**full 201 × 201 frame → cv2 `INTER_AREA` 201 → 200 → cv2 `INTER_LINEAR` 200 → 128 → per-frame, per-channel min-max to 0–255 (float32, multiply first), rounded.** There is no crop. Both sides are then on the same grid and in the same 0–255 encoding.

- Script: `src/preprocessing/tcir_io_channel_comparison.py` (new, read-only). It reuses `tcir_resize_pipeline.expected` and `tcir_io_inspection.quantile_comparison` unchanged.
- Output: `outputs/inspection/tcir_io_channel_comparison_fullframe.json` (generated 2026-11-27T08:51Z). 3,205 IO frames, 10,538 local frames, pixel stride 4 for the quantile sample, percentiles 1–99. `inputs_unchanged: true`.
- NaN handling: an IO channel with any NaN becomes all-NaN under the min-max step (hypothesis H4). Non-finite values are excluded from the quantiles on both sides.

Quantile–quantile R² (local channel i against TCIR IO channel j, full-frame geometry):

| local \ TCIR | 0 (IR1) | 1 (WV) | 2 (VIS) | 3 (PMW) |
|---|---|---|---|---|
| 0 | **0.995** | 0.966 | 0.900 | 0.142 |
| 1 | 0.988 | **0.998** | 0.916 | 0.212 |
| 2 | 0.703 | 0.743 | **0.863** | 0.564 |
| 3 | 0.170 | 0.235 | 0.259 | **0.999** |

- **The best TCIR match for every local channel is the same index** (0→0, 1→1, 2→2, 3→3). With the centre crop this held only for ch 1–3; ch 0 had matched TCIR ch 1 marginally better.
- Ch 3 (PMW): R² 0.999, zero fraction 0.676 local vs 0.667 IO.
- Ch 0 and ch 1 now separate: each matches its own index best (0.995 vs 0.966; 0.998 vs 0.988), but the margin is small, because both are IR-type brightness temperatures.
- Ch 2 (VIS) stays the weakest diagonal (0.863). This is expected: VIS depends on solar illumination, and the local file holds almost only daytime frames while IO VIS includes dawn and dusk frames.
- This is still distributional evidence across disjoint basins. The pixel-level proof of channel identity is C2 in `TCIR_LOCAL_PROVENANCE.md`.

### 6.2 Superseded: centre-crop result (kept for the record, not final)

The values below took the TCIR **centre 128 × 128 window** in physical units (`slice(36,164)` in `tcir_io_inspection.py`). That geometry is wrong: the local images are a full-frame shrink. These numbers are not to be quoted.

| local \ TCIR | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 0 | 0.954 | 0.960 | 0.792 | 0.204 |
| 1 | 0.962 | 0.990 | 0.795 | 0.290 |
| 2 | 0.791 | 0.785 | 0.806 | 0.703 |
| 3 | 0.207 | 0.275 | 0.192 | 0.970 |

Findings from the 2026-11-27 morning run (centre crop; the qualitative points still hold, the numbers do not):
- **Local ch 3 matches TCIR ch 3 (PMW) only** (R² 0.97 against 0.19–0.29 for the others), and both are mostly zero (local 0.68, TCIR IO 0.58).
- **Local ch 0 and ch 1 match TCIR ch 0 and ch 1 as a pair.** The two IR-type channels cannot be told apart by their distributions alone.
  - The local ch0–ch1 relation and the TCIR ch0–ch1 relation (correlation 0.67 locally against 0.96 in TCIR frame means) are not compared like for like, so the order *within* the pair is not proven.
- **Local ch 2 is the weakest match.** In TCIR, VIS is missing in 72.5% of night frames. Locally, ch 2 is never missing.
  - Only 33 local frames fall at night by local solar time, which suggests the local derivative mostly kept daytime frames.
  - That would fit a VIS channel, but it is not proof.
- **Scale direction.** Every best-fit slope is positive, so no channel is inverted.
  - The implied mapping for ch 0 is local 0 ↔ about 166 K and local 255 ↔ about 290 K.
  - For ch 3 it is local 0 ↔ about 0.2 and local 255 ↔ about 21.
  - These come from different basins. **They are not the local scaling recipe.**
- Signs of the core-vs-intensity correlation agree for ch 0, 1 and 3 (local −0.67, −0.65, +0.67; TCIR IO −0.55, −0.54, +0.45). Ch 2 differs (local +0.43, TCIR IO +0.06).

**Conclusion (updated 2026-11-27):**
- With the verified geometry, every local channel matches the TCIR channel with the same index best (§6.1).
- The scaling and the 201 → 128 transform are **determined** (`TCIR_LOCAL_PROVENANCE.md` C3–C5), from co-located frames in `TCIR-ATLN_EPAC_WPAC.h5.tar.gz` (8.63 GB; 8,631,131,863 bytes).
- The original conclusion ("transform not determined; download not done") is superseded.

## 7. Limitations

- Channel names come only from the TCIR README and paper, plus physical consistency. The file carries no metadata.
- There is no published upstream checksum.
- The local comparison is distributional only, across disjoint basins, with no shared frames.
- Constant VIS frames (589 in IO) were not characterised further.
- The SH fill value distorts SH and ALL ch-3 moments in the CSV. The IO rows are unaffected.

---

> **Correction 2026-11-27 (Option 3).** The local-versus-IO channel comparison above (the quantile R² table, line 122 onward) assumed that the local images are the **centre 128 × 128 window** of the 201 × 201 TCIR frame (`slice(36,164)` in `tcir_io_inspection.py`). **That assumption is wrong.**
>
> - The local images are a **full-frame shrink** of 201 → 128, followed by per-frame min-max to 0–255. See `TCIR_LOCAL_PROVENANCE.md`.
> - The R² values above are therefore approximate.
> - The qualitative channel correspondence still holds, and it is now confirmed at the pixel level on co-located ATLN/EPAC/WPAC frames.
> - The original text and the code are kept unchanged. The script has not been re-run with the corrected geometry.
>
> **Update 2026-11-27 (later the same day):** the comparison **has now been rerun** with the corrected geometry by a new script, `tcir_io_channel_comparison.py`. §6.1 holds the result of record; the centre-crop table is in §6.2 as superseded. `tcir_io_inspection.py` itself is unchanged, so `tcir_io_summary.json` still contains the old centre-crop numbers under `quantiles_local_vs_tcir_io_centre`; treat those as superseded.
