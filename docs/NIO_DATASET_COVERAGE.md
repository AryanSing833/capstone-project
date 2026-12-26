# North Indian Ocean (NIO) Dataset Coverage

Date: 2026-11-26. Scope update from the project owner: the final prototype **must be
evaluated on North Indian Ocean tropical cyclones (Arabian Sea and Bay of Bengal)**. The patent
architecture is unchanged.

Script: `src/preprocessing/nio_coverage_audit.py` (read-only).
Outputs: `outputs/inspection/nio_coverage_report.json`, `nio_located_samples.csv`,
`nio_storms_in_image_period.csv`. All inputs were unchanged by the run (`inputs_unchanged: true`).

## 1. Verdict

**The image dataset contains no North Indian Ocean cyclones.** It holds 67 deduplicated
image samples that lie geographically in the NIO, but all of them are the dying stages of
4 West Pacific storms that drifted west into the NIO. None of the 128 NIO-native cyclones
of 2003–2016 has an image. The current images therefore **cannot serve as an NIO evaluation
set**, and per the scope update Atlantic/Pacific storms will not be substituted.

## 2. Basins and storm IDs in the image labels

Basin identifiers (label column 0): `ATLN`, `EPAC`, `WPAC` only. No `IO`, `NI`, `NIO`, `BOB`,
`ARB`, `AS` or `BB` code occurs. Storm IDs: 485, suffixes `L` 150, `E` 103, `W` 232.

| Basin label | Distinct samples | Storms | Longitude range | Latitude range | Years |
|---|---|---|---|---|---|
| ATLN | 3,572 | 150 | −106.7 to −3.8 | 8.8 to 51.7 | 2003–2016 |
| EPAC | 2,505 | 103 | −179.8 to −86.5 | 8.4 to 31.5 | 2003–2014 |
| WPAC | 4,461 | 232 | 58.3 to 179.0 | 1.6 to 48.2 | 2003–2016 |
| **NIO** | **0** | **0** | | | |

(The original 21,076-row file has exactly double these counts, consistent with the duplicate
second half.)

## 3. Geographic check (not from file names)

Each sample's own time and position were matched to IBTrACS NI (same timestamp, ≤ 100 km),
and the sub-basin was taken from the matched IBTrACS fix.

| | Samples | Storms | Years | Col 5 wind (kt) |
|---|---|---|---|---|
| Matched to any IBTrACS NI fix (incl. sub-basin MM, Malay/Thai) | 192 | 4 | | |
| **Arabian Sea (AS)** | **15** | 1 | 2013 | 15–20 |
| **Bay of Bengal (BB)** | **52** | 4 | 2003, 2004, 2006, 2013 | 15–35 (median 25) |
| NIO total (AS + BB) | 67 | 4 | | 15–35 |

The 4 storms:

| Label ID | IBTrACS SID | Name | Genesis basin | NIO samples (AS / BB) | NIO period |
|---|---|---|---|---|---|
| 200323W | 2003295N09101 | UNNAMED | WP | 0 / 16 | 2003-10-25 00 to 10-28 12 |
| 200429W | 2004319N10134 | MUIFA | WP | 0 / 1 | 2004-11-26 00 |
| 200624W | 2006329N06150 | DURIAN | WP | 0 / 14 | 2006-12-06 06 to 12-09 12 |
| 201330W | 2013305N07141 | UNNAMED | WP | 15 / 21 | 2013-11-10 03 to 11-20 12 |

All four formed in the West Pacific. In the NIO they are depressions or remnants (max 35 kt),
so no NIO cyclonic storm (≥ 34 kt sustained by IMD grading) of NIO origin is present.

## 4. What exists in the NIO, 2003–2016 (IBTrACS NI)

The image period is 2003-01-11 to 2016-12-28. IBTrACS NI has **132 storms with AS or BB fixes**
in that period. Of these, **4 have images** (the crossovers above) and **128 have none**:

| Group | Storms with no images | Reach ≥ 34 kt (WMO) | Reach ≥ 64 kt (WMO) | 3-hourly NIO fixes |
|---|---|---|---|---|
| Visiting the Arabian Sea | 54 | 23 | 6 | 2,189 |
| Visiting the Bay of Bengal | 95 | 36 | 12 | 3,184 |
| All (genesis AS 33, BB 91, other 4) | 128 | 52 | 17 | 4,530 |

(A storm that visits both sub-basins is counted in both rows.)

Notable missing storms: Gonu 2007 (AS, 127 kt), Chapala 2015 (AS, 115), Phailin 2013 (BB, 115),
Sidr 2007 (BB, 115), Nilofar 2014 (AS, 110), Giri 2010 (BB, 105), Mala 2006 (BB, 100),
Hudhud 2014 (BB, 100), Megh 2015 (AS, 95), Nargis 2008 (BB, 90), Phet 2010 (AS, 85).

Storms per season (genesis sub-basin):

| Season | 2003 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AS | 1 | 5 | 2 | 1 | 2 | 2 | 3 | 2 | 3 | 2 | 1 | 2 | 6 | 1 |
| BB | 5 | 5 | 12 | 11 | 4 | 8 | 5 | 5 | 7 | 3 | 7 | 6 | 6 | 7 |

## 5. Exact missing satellite data

To build an NIO evaluation set consistent with the current dataset, the following are
missing:

- **Storm-centred satellite images for the 128 NIO-native storms of 2003–2016.** The
  minimum useful set is the 52 storms reaching ≥ 34 kt (23 AS-visiting, 36 BB-visiting).
- **At least 4,530 three-hourly image times** over the NIO segments of those tracks.
- **The same four channels, grid and scaling as `Cyclone_Images.h5`**: 128 × 128 pixels,
  4 channels, values 0–255, NaN/inf for missing data. Channel identities are still
  unverified (see `docs/CYCLONE_DATASET_VALIDATION.md` §10–11), so the exact source channels
  must be confirmed before acquisition.
- **Labels in the same 8-column layout**: basin, storm ID, lon, lat, `YYYYMMDDHH`, wind,
  radius-like value, pressure. Col 5 was confirmed in this audit to equal IBTrACS `USA_WIND`
  (JTWC) exactly on all 67 NIO-located rows.

The acquisition plan is in `docs/NIO_IMAGE_TRACK_MATCHING.md` §6.

## 6. Lead on the image source (unverified on 2026-11-26; **verified 2026-11-27, see §8**)

The label layout (basin codes `ATLN`/`EPAC`/`WPAC`, ID like `200301L`, lon, lat, time, Vmax,
a 0–375 radius-like value, MSLP), the period 2003–2016 and the four channels are consistent
with the public **TCIR** dataset (Chen et al., 2018). As far as I recall, TCIR is distributed
as two files: one for ATLN/EPAC/WPAC, and a second for CPAC/IO/SH that includes an
Indian Ocean subset, with channels IR1, WV, VIS and passive microwave. **This is not
verified.** It is not confirmed that the local file is TCIR, that the second file exists in
the same format, or that its IO subset is North (not South) Indian Ocean. If confirmed, it
would be the most compatible NIO image source and would also settle the channel mapping.

## 7. Not done

No NIO subset was extracted: there are no verified NIO-native samples to extract. No data was
modified, no split was created and no model was trained.

---

## 8. Update 2026-11-27: TCIR IO provenance verified (supersedes §6 and §7)

The §1 verdict still holds **for the original local images**: they contain no NIO-native storm.
The lead in §6 is now **verified**, and an NIO dataset exists.

| Point raised in §6 | Status | Evidence |
|---|---|---|
| The local file is TCIR | **Verified.** All 10,538 unique local samples match TCIR `ATLN_EPAC_WPAC` frames by storm ID and time, with identical labels | `TCIR_LOCAL_PROVENANCE.md` C1 |
| A second TCIR file exists in the same format | **Verified.** `TCIR-CPAC_IO_SH.h5` was downloaded from the TCIR-linked Drive folder: 4.44 GB archive (4,444,961,287 bytes, SHA-256 `baaaa965…c08707`), 14.95 GB extracted, same `matrix` + `info` layout | `TCIR_IO_DATASET_INSPECTION.md` §1–3 |
| Its IO subset is the **North** Indian Ocean | **Verified.** All 3,205 IO frames lie at 0.7–28.5° N, 46.0–103.5° E. South Indian Ocean storms are in `SH`. All 75 IO storms map one-to-one to IBTrACS NI storms, 75/75 ATCF IDs agree | `TCIR_IO_DATASET_INSPECTION.md` §3, `NIO_STORM_MATCHING_REPORT.md` |
| IO intensity source | JTWC: `Vmax` equals IBTrACS `USA_WIND` in 99.84% of frames, the same source as the local col 5 | `TCIR_IO_PATENT_COMPATIBILITY.md` row 11 |
| Channels IR1, WV, VIS, PMW | **Verified** index order (pixel-level on co-located frames). The names are documentary, from the TCIR README | `CHANNEL_MAPPING_VERIFICATION.md` |

Coverage of the 128 NIO-native storms of §4: TCIR IO holds **75 storms, 3,205 frames, every year
2003–2016**, Bay of Bengal 1,857 frames and Arabian Sea 1,310 frames (plus 21 MM/WP and 17
unmatched). The remaining IBTrACS NI storms of §4 are not in TCIR; they are mostly short-lived
depressions.

The NIO dataset was prepared in `data/processed/nio_tcir/` (`FINAL_DATA_PREPARATION_REPORT.md` §3)
and split chronologically (`NIO_EVALUATION_SPLIT.md`). §5's "exact missing satellite data" is
therefore met for those 75 storms. §5's requirement of 0–255 scaling no longer applies: the NIO
file keeps physical units with train-split normalisation, documented in the preparation report.
