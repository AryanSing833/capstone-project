# NIO Evaluation Split

Date: 2026-11-27. Status: **created and in use.** It replaces the 2026-11-26 version of this file,
which said "not created". That was correct for the original local images, which hold no NIO-native
storms. It stopped being correct once the TCIR `IO` subset was verified and prepared
(`docs/NIO_DATASET_COVERAGE.md` §8, `docs/TCIR_IO_DATASET_INSPECTION.md`).

## 1. Rule

- The split is storm-disjoint and chronological, and uses only the TCIR `IO` subset (North Indian
  Ocean, verified against IBTrACS NI).
- Groups are storms (`split_group`, e.g. `200301I`). Each storm is assigned by its first-observation
  year, so a storm never spans two partitions.
- Oldest seasons go to train, the middle seasons to validation and the newest to test. The cut is
  at season boundaries and was chosen from storm counts. 70/15/15 was not forced.
- No random or image-level assignment is used.

Files (prepared NIO data, read-only):

- `data/processed/nio_tcir/nio_tcir_split_chronological.csv` (3,205 rows, one per frame)
- the `split` column of `data/processed/nio_tcir/nio_tcir_labels.csv`
- report: `outputs/inspection/nio_tcir/chronological_split_report.json`

## 2. The split

| Partition | Seasons | Storms | Frames | Vmax min / median / max (kt) | Frames ≥ 34 kt | Frames ≥ 64 kt | Frames with a 24 h label | RI positives (Δ24 h ≥ 30 kt) |
|---|---|---|---|---|---|---|---|---|
| Train | 2003–2012 | **54** | **2,194** | 15 / 33 / 145 | 1,059 | 194 | 1,762 | 93 |
| Validation | 2013–2014 | **11** | **577** | 15 / 38 / 140 | 350 | 117 | 489 | 29 |
| Test | 2015–2016 | **10** | **434** | 20 / 38 / 130 | 259 | 70 | 354 | 17 |
| Total | 2003–2016 | 75 | 3,205 | | 1,668 | 381 | 2,605 | 139 |

Frames are 3-hourly. A frame has no 24 h label when the storm has no fix 24 h later, mostly in the
last day of each track. Those labels stay missing; they are not filled.

## 3. By sub-basin

The sub-basin is taken per frame from the matched IBTrACS NI fix. A storm that crosses from one
sub-basin to the other is counted in both rows, so storm counts in a partition do not add up to
its total.

| Partition | Sub-basin | Storms | Frames | Vmax median / max (kt) | ≥ 34 kt | ≥ 64 kt | 24 h labels | RI positives |
|---|---|---|---|---|---|---|---|---|
| Train | Arabian Sea | 24 | 894 | 30 / 145 | 371 | 70 | 714 | 31 |
| Train | Bay of Bengal | 36 | 1,278 | 35 / 140 | 679 | 124 | 1,029 | 62 |
| Train | Other (MM) / unmatched | 1 / 5 | 7 / 15 | | 0 / 9 | 0 | 7 / 12 | 0 |
| Validation | Arabian Sea | 4 | 168 | 35 / 115 | 87 | 24 | 141 | 9 |
| Validation | Bay of Bengal | 8 | 393 | 45 / 140 | 261 | 93 | 332 | 20 |
| Validation | Other (MM) / unmatched | 1 / 1 | 14 / 2 | | 0 / 2 | 0 | 14 / 2 | 0 |
| Test | Arabian Sea | 6 | 248 | 36.5 / 130 | 146 | 53 | 200 | 17 |
| Test | Bay of Bengal | 5 | 186 | 38 / 80 | 113 | 17 | 154 | **0** |

"MM" is the IBTrACS Malay/Thai sub-basin. "Unmatched" frames had no IBTrACS NI fix within the
matching tolerance. Both kinds stay in their storm's partition; they are reported here and not
dropped.

## 4. Caveats that must accompany any result on this split

1. **The test set is small:** 10 storms in 2 seasons. One storm can move the metrics noticeably.
   Results are reported per storm as well as pooled.
2. **The Arabian Sea test set is 6 storms.** Arabian Sea results carry wide uncertainty.
3. **The Bay of Bengal test set has no RI event** (0 of 154 labelled frames). Bay of Bengal RI
   detection cannot be measured on this split. Only the false-alarm rate can.
4. **There are only 17 RI positives in the test set**, all in the Arabian Sea. RI skill scores are
   indicative, not conclusive.
5. **VIS (ch2) is often missing.** It is unavailable (status 2) or constant (status 3) in 728 of
   2,194 train frames, 139 of 577 validation frames and 83 of 434 test frames. The model must and
   does handle this explicitly through the availability masks. Missing VIS is never imputed.
6. **The RI threshold of 30 kt in 24 h is a draft choice** (`docs/PATENT_IMPLEMENTATION_PLAN.md`).

## 5. Superseded content

The 2026-11-26 version reported that the original local images contain only 67 NIO-located
samples, all from 4 West Pacific crossover storms. That finding still holds for those images
(`docs/NIO_DATASET_COVERAGE.md` §1–3). Those 67 samples are **not** part of this split and are not
NIO evaluation data.
