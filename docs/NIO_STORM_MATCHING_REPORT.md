# NIO Storm Matching Report: TCIR `IO` subset

Date: 2026-11-27.

Script: `src/preprocessing/tcir_io_inspection.py`.

Detail files:
- `outputs/inspection/tcir_io_frame_matches.csv` (one row per IO frame);
- `outputs/inspection/tcir_io_storms.csv` (IO rows carry the matching columns);
- `outputs/inspection/tcir_io_summary.json` → `nio_verification`.

The matching rule is the same as in `NIO_IMAGE_TRACK_MATCHING.md`:
- the same timestamp and the nearest fix within 100 km;
- the sub-basin comes from the matched IBTrACS fix;
- nothing is inferred from file names;
- unmatched fields are left empty.

The reference sources are IBTrACS NI v04r01 and the IMD best track (`outputs/processed/imd_best_track.csv`).

## 1. Verdict

**The TCIR `IO` subset is a genuine North Indian Ocean image set.**
- It holds 75 storms and 3,205 frames (2003–2016), with 1,310 Arabian Sea frames and 1,857 Bay of Bengal frames.
- Every storm maps to exactly one IBTrACS NI storm.
- Its intensity label is JTWC (`USA_WIND`), exactly as for the local dataset.
- It covers 50 of the 52 NIO-native storms of 2003–2016 that reached ≥ 34 kt, and all 17 that reached ≥ 64 kt.

## 2. Identity checks (75 storms)

| Check | Result |
|---|---|
| Frames matched to an IBTrACS NI fix | **3,188 / 3,205** (17 unmatched) |
| Storms matched | **75 / 75**, each to **one** SID (no storm splits across SIDs) |
| ID check: TCIR `YYYYNNI` → JTWC ATCF `IONNYYYY` against IBTrACS `USA_ATCF_ID` | **75 / 75 agree** |
| TCIR times within the IBTrACS storm life | 75 / 75 |
| Position distance (km) | median 11.1, 95th percentile 59.4, max 99.9 |
| Genesis (IBTrACS first fix) | NI 73 (AS 25, BB 48). WP basin, MM sub-basin 2 |
| Matched to an IMD best-track fix | 1,419 frames, 68 / 75 storms |
| IBTrACS `DIST2LAND = 0` (over land) | 343 frames |

The 17 unmatched frames come from 6 storms: 200301I (7), 200404I (5), NILOFAR 201404I (2), 200504I, 200507I and NILAM 201202I (1 each). All of them fall inside the storm's IBTrACS life, but no NI fix at the same timestamp lies within 100 km. They are kept and labelled `Unmatched`, with no values filled in.

## 3. Regional separation (from the IBTrACS sub-basin of each matched frame)

| Region | Frames | Storms with frames there | Frames, all 4 channels OK | Frames with Vmax ≥ 64 kt |
|---|---|---|---|---|
| **Arabian Sea (AS)** | **1,310** | **34** | 969 | 147 |
| **Bay of Bengal (BB)** | **1,857** | **49** | 1,471 | 234 |
| Other: IBTrACS WP/MM (Andaman–Gulf of Thailand edge) | 21 | 2 (JAL 2010: 7; LEHAR 2013: 14) | 17 | 0 |
| Unmatched | 17 | 6 | 15 | 0 |

- A storm that visits both sub-basins is counted in both rows. For example, VARDAH 2016 has 49 AS and 52 BB frames.
- **Intensity spread (all IO frames):**
  - ≤ 33 kt: 1,537 frames;
  - 34–63 kt: 1,287 frames;
  - ≥ 64 kt: 381 frames.

## 4. Intensity, date and location agreement

| TCIR `Vmax` against | Frames | Exact | Mean signed diff (kt) | Max abs diff (kt) |
|---|---|---|---|---|
| **IBTrACS `USA_WIND` (JTWC, 1-min)** | 3,188 | **99.84 %** | +0.00 | 5 |
| IBTrACS `WMO_WIND` (IMD, 3-min) | 1,807 | 16.9 % | +7.3 | 48 |
| IMD best track `wind_kt` | 1,414 | 17.0 % | +8.0 | 48 |

- The 5 JTWC differences are 2–5 kt:
  - 201402I at 2014-06-13 03 UTC (23 vs 25 kt);
  - 201504I CHAPALA at 2015-10-28 09 (40 vs 35), 10-28 21 (48 vs 45) and 11-03 03 (63 vs 60);
  - 201605I VARDAH at 2016-12-11 21 (80 vs 85).
  - TCIR values that are not multiples of 5 suggest interpolation between best-track times.
- **The TCIR `Vmax` is a JTWC 1-minute wind.** It is systematically higher than IMD's 3-minute operational wind, by about 8 kt on average. The IMD comparison therefore measures the difference between agencies, not a labelling error.
  - Any NIO result must say which agency's intensity it uses.
- Dates and locations agree by construction of the match. Every matched frame is at the same timestamp, and 95% are within 59 km.

## 5. Coverage of the NIO storms missing from the local images

The reference is `outputs/inspection/nio_storms_in_image_period.csv`: 128 NIO-native IBTrACS storms of 2003–2016 with no local images.

| | Reference | In TCIR IO |
|---|---|---|
| All storms | 128 | **75** |
| Genesis AS / BB / MM | 33 / 91 / 4 | 25 / 48 / 2 |
| Reaching ≥ 34 kt (WMO) | 52 | **50** |
| Reaching ≥ 64 kt (WMO) | 17 | **17** |

- **Missing storms of ≥ 34 kt:** `2005260N20091` (2005, UNNAMED) and `2011167N22089` (2011, UNNAMED). The other 51 missing storms are below 34 kt (depressions).
- **Present:** all 11 named storms flagged earlier: Gonu 2007, Chapala 2015, Phailin 2013, Sidr 2007, Nilofar 2014, Giri 2010, Mala 2006, Hudhud 2014, Megh 2015, Nargis 2008 and Phet 2010. Their TCIR peak Vmax equals the IBTrACS `USA_WIND` peak.
- No TCIR IO storm is outside the reference list.

## 6. What this enables (not done)

- A storm-disjoint, chronological NIO evaluation set with separate AS and BB statistics now looks feasible.
- Arabian Sea storm counts remain small: 34 storms in total, 1–6 per season.
- **No split was created and nothing was merged.** Doing either needs approval, and also needs the patent-compatibility decisions in `TCIR_IO_PATENT_COMPATIBILITY.md`.

## 7. Limitations

- IBTrACS sub-basins are used as the regional authority. The IMD basin codes (`BOB`/`ARB`) are recorded but not used for the separation.
- The 100 km and same-time rule can miss frames near the ends of a track (17 frames).
- The 2 storms that formed in the MM sub-basin are WP-basin geneses in IBTrACS. Whether they count as NIO cyclones is a project decision.
