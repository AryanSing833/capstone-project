# Dataset Provenance: is `Cyclone_Images.h5` derived from TCIR?

Date: 2026-11-26. Read-only investigation. No data was downloaded, modified or deleted.

Sources checked:
- the local files (original HDF5 and labels, plus the deduplicated copies);
- `C:\Users\aryan\Downloads\cyclon\` (`cyclone-ai/README.md`, `cyclone-ai/config.yaml`, `untitled folder/explore_h5.py`);
- the TCIR GitHub README (github.com/BoyoChen/TCIR);
- the public TCIR Google Drive folder listing;
- the TCIR KDD 2018 paper (Chen et al., "Rotation-blended CNNs for Tropical Cyclone Intensity Regression").

## 1. Verdict

**The data is very likely a re-saved, cropped, rescaled subset of TCIR `ATLN_EPAC_WPAC`. This is strongly supported but not proven.** No file-level link exists. There is no TCIR file locally, and the local HDF5 has no attributes, a single dataset named `Images` and no `info` table. The match rests on content. Channel identities therefore remain **unconfirmed**. Under rule 8, nothing downstream may rely on the TCIR channel order until the check in §5 is done.

**An Indian Ocean companion file exists:** `TCIR-CPAC_IO_SH.h5.tar.gz`, 4.44 GB (4.14 GiB). **It is not confirmed that "IO" means the North Indian Ocean.**

> **Update 2026-11-27 (supersedes the sentence above and §5 step 3):** the companion file was downloaded and inspected (`TCIR_IO_DATASET_INSPECTION.md`). **"IO" is the North Indian Ocean**: all 3,205 IO frames are north of the equator, and all 75 storms map one-to-one to IBTrACS NI storms with 75/75 ATCF IDs agreeing (`NIO_STORM_MATCHING_REPORT.md`). The provenance verdict above is **unchanged**: the IO file shares no storms with the local file, which has no NIO-native storms, so it cannot prove the local crop, scaling or channel order. That proof still needs co-located frames from `TCIR-ATLN_EPAC_WPAC` (8.63 GB / 8.04 GiB, not downloaded at the time of this update). The IO channel distributions are consistent with the local channels (for example ch 3 R² 0.97, see `TCIR_IO_PATENT_COMPATIBILITY.md`), but this is indirect evidence only.

## 2. Local file fingerprint

| Property | Value |
|---|---|
| HDF5 structure | one dataset `/Images`, (21076, 128, 128, 4) float32; no chunking, no compression, no filters; no file or dataset attributes; userblock 0 |
| Values | every finite value is a whole number in 0–255 |
| Labels | 8 columns: basin, ID, lon, lat, `YYYYMMDDHH`, wind, radius-like value, pressure |
| Basins | `ATLN` 150 storms, `EPAC` 103, `WPAC` 232 (485 in total; 10,538 distinct samples) |
| Hours | only 00, 03, …, 21 UTC (all eight 3-hourly synoptic hours) |
| Within-storm step | 3 h in 7,353 of the gaps; the rest are 6–54 h (gaps from subsampling) |
| Years | 2003–2016; 2003–2008 have 923–1,980 samples a year, 2009–2014 have 13–110, 2015–2016 have 557–588 |
| Col 6 | 0–375; 4,391 zeros; no NaN |
| Col 5 (wind) | 10–168 kt; not all values are multiples of 5 |

Nothing local names the origin. The `cyclone-ai` README and config only point at a copy of `Cyclone_Images.h5` in `Downloads\cyclon\untitled folder\`. `explore_h5.py` only plots the 4 channels of frame 0.

## 3. Comparison with TCIR (public description)

| Aspect | TCIR (README / paper) | Local data | Match |
|---|---|---|---|
| Basins in the first file | file name `TCIR-ATLN_EPAC_WPAC` | codes `ATLN`, `EPAC`, `WPAC` exactly | **Yes**, including the unusual 4-letter codes |
| Years | labels 2003–2016 (README); CMORPH 2003–2016 (paper) | 2003-01-11 to 2016-12-28 | **Yes** |
| Cadence | GridSat every 3 h | 3-hourly synoptic hours only | **Yes** |
| Label content | intensity (Vmax, kt); size (mean of 4-quadrant R35, nmi); MSLP; centre location | col 5 wind, col 6 radius-like 0–375, col 7 pressure, cols 2–3 lon/lat | **Yes** in content and order. Col 6 = R35 is consistent: zero for the many weak frames |
| Label source | JTWC for WP; HURDAT2 for EP and AL (paper) | col 5 equals IBTrACS `USA_WIND` exactly on 67 audited WP rows | Consistent |
| Channels | 4: IR1, WV, VIS, PMW (in that order) | 4 | Count matches. Order: see §4 |
| Grid | N × 201 × 201 × 4, a 7° radius | N × 128 × 128 × 4 | **No.** Probably a crop or resample. Not verified |
| Values | not stated in the README; the paper's figure is "scaled to [0, 256)" for display | whole numbers 0–255 | Consistent with a rescaled derivative |
| Size | paper Table 1: WP 379 TCs, EP 247, AL 235; 47,916 frames | 232 / 103 / 150 storms; 10,538 distinct frames | **A subset** (about 56% of storms, about 22% of frames). The released file may be larger than the paper's table |
| HDF5 layout | `matrix` dataset plus an `info` group (pandas) | only `Images`, no `info`; labels in a separate pickled `.npy` | **No.** The file was re-saved by a third party |

The uneven year distribution (very few samples for 2009–2014) and the gaps within storms show that the local file is a **non-uniform subset**, not the full TCIR file. How it was subsampled is unknown.

## 4. Channel order: indirect evidence only

Test: 1,505 deduplicated samples (every 7th row, all channels finite), split by local solar hour from label lon and time.

| Ch | Mean, day (09–15 LST) | Mean, night (21–03 LST) | Zero-pixel fraction | Rank corr. of centre mean with wind | Behaviour fits TCIR channel |
|---|---|---|---|---|---|
| 0 | 177.2 | 205.7 | 0.000 | −0.66 | IR1 (cold, high cloud tops ↔ strong storms) |
| 1 | 173.4 | 195.3 | 0.000 | −0.64 | WV; correlates 0.67 with ch 0 |
| 2 | 74.9 | 59.2 | 0.033 | +0.44 | VIS (brighter by day) |
| 3 | 9.3 | 5.9 | **0.674** | +0.66 | PMW / rain rate (mostly zero; more rain ↔ stronger) |

Caveats:
- Only **6 night samples** were available, so the day/night contrast for ch 2 is weak evidence.
- The direction of the scaling (whether a higher value means colder) is not documented.

The pattern fits **ch0 = IR1, ch1 = WV, ch2 = VIS, ch3 = PMW**. That is the TCIR order.

**Conflict:** `cyclone-ai/config.yaml` labels ch 2 as "Microwave (MW)" and ch 3 as "Additional / Environmental". Its README's "MISSING MICROWAVE" scenario zeroes ch 2. This disagrees with both the TCIR order and the statistics above. It looks like an assumption, not a source. The broken channel in 11 samples (ch 3) would be PMW under the TCIR order, which fits PMW being the least complete source.

Status: **unverified** (2026-11-26). **Superseded 2026-11-27: verified, see `docs/CHANNEL_MAPPING_VERIFICATION.md`.** The channel names in `docs/CHANNEL_MAPPING_VERIFICATION.md` must not be changed on this evidence alone.

## 5. Indian Ocean companion file

The public Drive folder `TCIR` lists exactly three files, all modified 15 Sep 2024:

| File | Size |
|---|---|
| `TCIR-ATLN_EPAC_WPAC.h5.tar.gz` | 8.63 GB (8.04 GiB as shown by Drive; 8,631,131,863 bytes on disk) |
| `TCIR-CPAC_IO_SH.h5.tar.gz` | 4.44 GB (4.14 GiB as shown by Drive; 4,444,961,287 bytes on disk) |
| `TCIR-ALL_2017.h5.tar.gz` | about 868 MB (828.1 MiB as shown by Drive; not downloaded) |

> **Units note 2026-11-27:** Google Drive reports sizes in binary units (GiB/MiB) but labels them "GB/MB". All project docs now use **decimal GB (10⁹ bytes)**, with the byte count where it matters. The "8.04 GB" and "8.6 GB" figures that appeared in different docs are the **same** ATLN archive: 8.04 GiB = 8.63 GB.

- The README lists "Indian Ocean" and "Southern Hemisphere" as **separate regions**, and warns that SH storms rotate the other way. This suggests IO = North Indian Ocean and SH = all southern storms, including the South Indian Ocean. **It is not stated explicitly.**
- The IO label source is not stated. The paper names JTWC only for WP. JTWC best tracks would match the existing col 5, but this must be checked.
- `TCIR-ALL_2017` is probably 2017 data for every basin (it would include NIO storms such as Mora and Ockhi). This is not verified.

### What a download would settle (needs approval; about 4.44 GB compressed, 14.95 GB extracted)

1. Download `TCIR-CPAC_IO_SH.h5.tar.gz` into a new, empty, isolated directory and record its sha256. Extract it there. Run nothing from inside it.
2. Read the `info` table and check:
   - the basin codes;
   - whether IO storm IDs and positions fall in the AS or BB (0–30°N, 40–100°E) and match IBTrACS NI SIDs (same time, ≤ 100 km);
   - storm counts against the 128 NIO-native storms in `nio_storms_in_image_period.csv`;
   - wind against IBTrACS `USA_WIND` and IMD.
3. **Channel confirmation (also settles §4):** take the 201 × 201 TCIR frames whose `ID` and time match local samples, crop or resample them to 128 × 128, and compare them per channel with the local images. An exact or rank-identical match proves the source and the channel order. This could also be done with the 8.63 GB `ATLN_EPAC_WPAC` file, but the IO file is smaller and is the one actually needed.
4. Any NIO import must follow the existing rules: the same matching, deduplication and missing-channel masks, no imputation, and no change to the architecture. The 201 → 128 transform must be found from step 3, not assumed.

## 6. Limitations

- The provenance is inferred from content. There is no checksum, citation or file-level link to TCIR.
- The 201 → 128 transform and the value scaling are unknown.
- The meaning of IO and the IO label source are inferred from the README wording only.
- The channel-order evidence is statistical and rests on a small night sample.

---

> **Correction 2026-11-27 (Option 3). This note supersedes §1's "strongly supported but not proven", the Grid row of §3 ("Probably a crop or resample. Not verified"), §4, and the §5/§6 statement that "the 201 → 128 transform and the value scaling are unknown". The original text above is kept unchanged.**
>
> - Provenance is now **confirmed**. All 10,538 unique local samples match TCIR `ATLN_EPAC_WPAC` frames by ID and time, with identical labels.
> - Local channel *i* = TCIR channel *i*, confirmed at the pixel level.
> - The 201 → 128 transform is a **full-frame shrink, not a crop**: area 201 → 200, then bilinear 200 → 128. It is followed by per-frame, per-channel min-max to 0–255, rounded.
> - The reproduction gives 98.29% exact pixels and a maximum error of 1 grey level, apart from one channel with 2. The NaN and inf patterns match in 42,152 / 42,152 channels.
> - Still open: the exact library, the cause of the ±1 rounding-tie residual, NaN behaviour, and the subset selection.
> - Full details, with confirmed results and hypotheses kept separate: `TCIR_LOCAL_PROVENANCE.md`.
