# NIO Image–Track Matching

Date: 2026-11-26. Script: `src/preprocessing/nio_coverage_audit.py`. Per-sample detail:
`outputs/inspection/nio_located_samples.csv`. Per-storm detail:
`outputs/inspection/nio_storms_in_image_period.csv`.

## 1. Sources

| Source | File | Content used | Period |
|---|---|---|---|
| Image labels | `data/processed/cyclone_labels_unique.npy` | lon, lat, `YYYYMMDDHH`, col 5 wind | 2003–2016 |
| IBTrACS NI v04r01 | `ibtracs.NI.list.v04r01.csv` | SID, BASIN, SUBBASIN, LAT/LON, WMO/USA wind, DIST2LAND | 1842–present |
| IMD best track | `outputs/processed/imd_best_track.csv` (normalised from `78b4b0_Best_Tracks__Data__1982-2026_.xlsx`) | storm ID, basin, time, position, wind, grade | 1982–2025 |
| ADT-HURSAT (NCEI 0307249 v1.1) | `0307249.1.1.tar.gz`, read in memory | ADT time, position, wind, satellite | 4,852 storm files |

ADT-HURSAT contains **ADT intensity histories derived from HURSAT IR imagery, not images**.
It can corroborate time, position and intensity, but it cannot supply image channels.

## 2. Matching rule

- **Track match:** same timestamp, nearest fix within 100 km of the label position. The
  sub-basin is taken from the IBTrACS fix. Nothing is inferred from file names or ID
  suffixes.
- **ADT match:** the ADT record nearest in time for the linked IBTrACS SID, within 30 minutes.
  The ADT longitude sign was checked per storm, and east-positive matched in every case.
- **Unmatched fields are left empty.** No ID or observation is created.

## 3. Results for image samples

| | Rows |
|---|---|
| Deduplicated image samples | 10,538 |
| Matched to an IBTrACS NI fix (any sub-basin) | 192 |
| Of which in AS or BB | **67** (AS 15, BB 52) |
| Matched to an IMD best-track fix | 8 |

Per storm (NIO rows only):

| Label ID → IBTrACS SID | NIO rows | Max IBTrACS distance (km) | IMD rows matched (≤ 100 km) | ADT rows matched (≤ 30 min) | ADT distance median / max (km) | Satellites (ADT) |
|---|---|---|---|---|---|---|
| 200323W → 2003295N09101 | 16 | 31.7 | 1 (IMD `2003_5.0_UNNAMED`, 70 km) | 0 | – | – |
| 200429W → 2004319N10134 (Muifa) | 1 | 0.0 | 0 | 0 | – | – |
| 200624W → 2006329N06150 (Durian) | 14 | 11.1 | 0 | 14 | 0.0 / 11.1 | MTS-1 |
| 201330W → 2013305N07141 | 36 | 64.5 | 7 (IMD `2013_7.0_--`, 0–74 km) | 36 | 0.0 / 125.6 | MTS-1, MET-10 |

Findings:

- **Label-to-IBTrACS agreement is exact.** On all 67 NIO rows, col 5 equals IBTrACS
  `USA_WIND` (JTWC) exactly, with a mean absolute difference of 0. The position and
  timestamp match every row, so these image-label pairs can be reliably located.
- **IMD agreement is weak, as expected for remnants.** IMD tracks these systems only
  intermittently, as depressions (grade D, 25 kt). Only 8 of 67 rows have an IMD fix. IMD
  wind is 25 kt where JTWC has 25–30 kt.
- **ADT corroborates 50 of 67 rows.** For Durian and 201330W, the ADT positions agree within
  about 0 km (median) and the satellites are MTS-1/MET-10, the operational geostationary
  sensors over the region. 2003 and 2004 rows have no ADT record within 30 minutes.
- Five NIO rows have IBTrACS `DIST2LAND = 0`, meaning over land at that fix.

**Conclusion:** the matching method is reliable. The 67 NIO-located samples are genuinely in
the NIO, but they belong to West-Pacific-origin storms in their weak decaying phase, so they
are not NIO cyclones in the operational sense. **No NIO-native cyclone observation in IBTrACS
or IMD has a matching satellite image in this dataset.**

## 4. Coverage of the reference sources for the 128 missing storms

- IBTrACS NI: all 128, with 4,530 three-hourly NIO fixes.
- ADT-HURSAT: 126 of 128 (no file for `2004125N11074` or `2011160N18070`).
- IMD best track: covers the NIO for the whole period, giving operational labels.

So **labels and track metadata for an NIO evaluation set already exist locally; only the
images are missing.**

## 5. Satellites over the NIO in the image period (from ADT records of NIO storms)

| Years | Satellites recorded |
|---|---|
| 2003–2005 | GOES-9, MET-7, GMS-5, MET-8 |
| 2005–2013 | MTS-1 (dominant), MET-7/8/9 |
| 2011–2014 | MTS-2, MET-9/10 |
| 2015–2016 | Himawari-8, MET-10 |

These are the platforms any IR/WV acquisition would have to draw on. Indian geostationary
imagers (Kalpana-1, INSAT-3A, and INSAT-3D from 2013) also observed the region in this period,
but none appears as a source in the ADT records above.

## 6. NIO image acquisition plan (compatible with the patent's four-channel specification)

No data has been downloaded. Each step needs your approval.

1. **Identify the current image source.** Confirm whether `Cyclone_Images.h5` is TCIR (see
   `NIO_DATASET_COVERAGE.md` §6). If it is, obtain the companion IO file and check that its
   storms are North Indian Ocean, its 4 channels match, and its labels use the same 8
   columns. This is the most compatible route.
2. **Otherwise, reproduce the processing on an alternative source.**
   - HURSAT-B1 (NCEI) for IR/WV over the storm-centred grid.
   - A passive-microwave source for the MW channel.
   - Regrid to 128 × 128 at the same resolution and the 0–255 scaling as the current
     images.
   - The exact channel recipe needs `docs/CHANNEL_MAPPING_VERIFICATION.md`, which is not
     yet written.
3. **Target list.** Use the 128 NIO-native IBTrACS SIDs in `nio_storms_in_image_period.csv`.
   Prioritise the 52 storms reaching ≥ 34 kt. Sample at the label's 3-hourly cadence.
4. **Labels.** Use IBTrACS `USA_WIND`, which matches col 5, and the USA position. Keep IMD
   wind and grade as a second, operational reference for NIO reporting. Never fill missing
   values.
5. **Verification on import.** Apply the same matching rule as here (same time, ≤ 100 km)
   to IBTrACS, IMD and ADT. Apply the same deduplication and missing-channel masks. Keep the
   four channels and mark any that are absent as unavailable, not imputed.
6. **Extension.** If 2003–2016 proves too few for a test set, extend the year range (IBTrACS,
   IMD and ADT already cover 1982–2024). This changes the dataset period and is your decision.
