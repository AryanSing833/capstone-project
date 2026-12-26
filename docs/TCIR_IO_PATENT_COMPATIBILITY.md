# TCIR `IO` subset: compatibility with the patent input specification

Date: 2026-11-27.

The patent's input specification is: **128 × 128 × 4, float32**, with the modalities **IR**, **WV**, **Microwave** and **satellite/environmental observation**.

The patent architecture is unchanged. This document lists the gaps only. Nothing was converted.

## 1. Gap table

| # | Aspect | Patent | TCIR `IO` (as downloaded) | Local `Cyclone_Images.h5` | Gap | Severity |
|---|---|---|---|---|---|---|
| 1 | Grid | 128 × 128 | **201 × 201** (0.07°, a 7° radius according to the README) | 128 × 128 | Needs a resample. The local 201 → 128 transform is **verified** (2026-11-27): full-frame area 201 → 200, then bilinear 200 → 128, no crop (`TCIR_LOCAL_PROVENANCE.md` C3–C4). Applied to IO in `data/processed/nio_tcir/nio_tcir_128.h5` | **Resolved** |
| 2 | Dtype | float32 | float32 | float32 | None | – |
| 3 | Channels | 4 | 4 | 4 | None in count | – |
| 4 | Value scale | not specified | physical: about 166–345 K (ch 0), about 123–269 K (ch 1), 0–2.2 (ch 2), 0–44 (ch 3) | whole numbers 0–255 | The local rescaling is **verified** (2026-11-27): per-frame, per-channel min-max to 0–255 after the resize, rounded (`TCIR_LOCAL_PROVENANCE.md` C5). The NIO file keeps physical units with train-split normalisation instead (`FINAL_DATA_PREPARATION_REPORT.md` §3); joint use with the local file needs one convention | **Resolved** (transform known). Joint use is a convention choice, not a blocker |
| 5 | IR | required | ch 0, IR1 (documented, physically consistent) | ch 0 (consistent) | None, if the documented order holds | Low |
| 6 | WV | required | ch 1, WV (documented, physically consistent) | ch 1 (consistent) | As above. Ch 0 and ch 1 are not separable by distribution | Low |
| 7 | Microwave | required | ch 3, "PMW". The paper says CMORPH precipitation rate: a **blended PMW + IR rain-rate product**, not raw microwave brightness temperature | ch 3 (distribution matches TCIR ch 3, R² 0.97) | The patent's "Microwave" would be served by a derived rain-rate field. Its **index is 3, not 2** | **Decision needed** |
| 8 | Satellite/environmental | required | ch 2, VIS: a satellite observation, **not** an environmental field. It is missing at night (IO: 361 unavailable, 357 partial, 589 constant frames) | ch 2 (weakest match; never missing) | VIS fits "satellite observation" but not "environmental". It has a structural day/night gap | **Decision needed** |
| 9 | Channel naming in existing code | – | – | `cyclone-ai/config.yaml` called ch 2 "Microwave" and ch 3 "Additional/Environmental" | Conflicted with TCIR ch 2 = VIS and ch 3 = PMW. **Corrected 2026-11-27** to the verified order (`CHANNEL_MAPPING_VERIFICATION.md`) | **Resolved** |
| 10 | Missingness | modality and channel-level masking | NaN (partial and full), mostly VIS at night. IO has no finite fill values. SH has a finite fill of 9.96921e36 in ch 3 | NaN or +inf in ch 3 (11 frames) | IO fits the existing 0/1/2 mask scheme. SH would need the fill value treated as missing. The current mask code only flags non-finite values | Medium (SH only) |
| 11 | Labels | intensity target | `Vmax` = JTWC 1-min (99.84% equal to `USA_WIND`) | col 5 = JTWC (`USA_WIND`) | Consistent with local. **Differs from IMD by about +8 kt on average** | Reporting decision |
| 12 | Label schema | – | named columns; lon 0–360; basin `IO`; IDs `YYYYNNI` | unnamed 8 columns; lon −180 to 180; `ATLN`/`EPAC`/`WPAC` | Same fields and order, different encoding. A mapping is needed, not new data | Low |
| 13 | Per-modality observation time and quality metadata | needed for staleness and quality terms | none | none | Same gap as the local data | Existing gap |
| 14 | Size and storage | – | 14.95 GB (14,946,981,856 bytes), contiguous (unchunked), 23,118 frames (IO 3,205) | 21,076 frames | Random access is fine. IO frames are contiguous (rows 1479–4683) | Low |
| 15 | Provenance link to local | – | same producer and format family | no shared frames with this file | Co-location proof done on `TCIR-ATLN_EPAC_WPAC` (8.63 GB archive) | **Closed** (`TCIR_LOCAL_PROVENANCE.md` C1) |

## 2. What is compatible now

- The dtype, the channel count, the 3-hourly cadence and the label fields all match.
- The intensity source is JTWC, the same as the local labels.
- The missingness types fit the existing channel-status and mask design.
- The first two channels behave like IR and WV.

## 3. Decisions needed before any NIO dataset is built

Recommendations only. None has been carried out.

1. **Spatial and scale reconciliation.** Choose one:
   - (a) Download `TCIR-ATLN_EPAC_WPAC` and recover the exact 201 → 128 and float → 0–255 transform from co-located frames, then apply it to IO. This keeps one consistent input space.
   - (b) Evaluate on IO in TCIR's native form, using a documented transform that you approve. This is not comparable with models trained on the local file.
   - **Recommended: (a).** It is the only option that is verifiable.
2. **Modality mapping to the patent slots**, with no change to the architecture:
   - Option A: IR = ch 0, WV = ch 1, Microwave = ch 3 (rain rate), satellite observation = ch 2 (VIS).
   - Either way, the VIS night gap must be handled as missing-modality data through masks, not imputed.
3. **Correct the `cyclone-ai` channel labels**, or record them as superseded, once you approve the mapping.
4. **Intensity reference for NIO reporting:** JTWC (consistent with training) as the primary. IMD would be a secondary, with its 1-min vs 3-min caveat.
5. **SH fill value:** if SH is ever used, treat 9.96921e36 as missing.

**No file was resized, normalised, merged or relabelled. No split was made and no model was trained.**

---

## Addendum 2026-11-27: reassessment after the transform was recovered (Option 3)

The patent architecture is unchanged: 128 × 128 × 4, float32, with the modalities IR, WV, Microwave and satellite/environmental. The text above is kept as written. This addendum updates the gap table only. **Nothing was converted, merged or relabelled.**

| # (above) | Aspect | Status now | Basis |
|---|---|---|---|
| 1 | Grid 201 → 128 | **No longer unknown.** The verified pipeline is area 201 → 200, then bilinear 200 → 128, as a full-frame shrink. Applying it to IO would put IO frames on the same grid as the local file. | `TCIR_LOCAL_PROVENANCE.md` C3–C4 |
| 4 | Value scale | **No longer unknown.** Values are min-max per frame and per channel to 0–255, so **absolute physical units are not kept**: each frame's coldest and warmest pixels become 0 and 255. This is a property of the existing training data, not something introduced here. | C5 |
| 5–6 | IR, WV | Local ch 0 = TCIR ch 0 and ch 1 = ch 1, confirmed at the pixel level. The names IR1 and WV are documentary, from the TCIR README. | C2 |
| 7 | Microwave | Local ch 3 = TCIR ch 3, confirmed. Its content is a rain-rate field (PMW+IR blend, according to the TCIR paper), not raw microwave brightness temperature. Whether that fills the patent's "Microwave" slot is **still your decision**. | C2 |
| 8 | Satellite/environmental | Local ch 2 = TCIR ch 2 (VIS), confirmed. It is a satellite observation, **not an environmental field**. **Still your decision.** | C2 |
| 9 | `cyclone-ai/config.yaml` names | The conflict is **confirmed**. The config calls ch 2 "Microwave" and ch 3 "Additional/Environmental", but the data are ch 2 = VIS and ch 3 = PMW rain rate. Not changed. | C2 |
| 10 | Missingness | **New limitation.** In 5 local samples, channel 3 holds an artefact: row 127 is +inf and rows 0–126 are all 0, caused by a TCIR fill row entering the min-max step. The current mask scheme flags only the inf row, so the zeros would count as valid. A further 6 samples are all NaN, from a constant TCIR channel. For IO, NaN anywhere in a frame would make the **whole channel** NaN under the reproduced pipeline (hypothesis H4). | §3 of the provenance doc |
| 15 | Provenance link | **Closed.** The co-location proof was done on the ATLN/EPAC/WPAC frames. | C1 |

**Revised decisions, which are recommendations only:**
1. **Spatial and scale reconciliation:** option (a) from §3 is now feasible. Apply the verified pipeline to IO. This would produce a new derived file and needs your approval first. The ±1 tie residual (about 1.7% of pixels) is far below inter-frame variation, but it should be documented as a known limitation of any reconstruction.
2. **Modality mapping:** unchanged. Option A (IR = 0, WV = 1, Microwave = 3, satellite observation = 2) is consistent with the confirmed channel identity and keeps the architecture intact.
3. **The 5 fill-artefact channel-3 samples:** decide whether to mark them as unavailable in a *new* mask file. The current mask file would not be overwritten.
4. **The 8.63 GB ATLN download:** it is already on disk. Explicit approval of it is still outstanding.

---

## Update 2026-11-27 (status of the gap table)

- Rows 1 and 4 (grid and value scale) are now marked **Resolved / verified** in the table above. The
  transform was recovered from co-located frames and reproduced on every local sample
  (`TCIR_LOCAL_PROVENANCE.md` C3–C5). The earlier "transform unknown / Blocking" wording is
  withdrawn.
- Row 9 (`cyclone-ai/config.yaml` names) was corrected on 2026-11-27. See
  `CHANNEL_MAPPING_VERIFICATION.md`.
- Row 10 (missingness): the 5 fill-artefact channel-3 samples are **already** marked unavailable
  with 0 valid pixels in the existing mask file. See the dated correction in
  `TCIR_LOCAL_PROVENANCE.md` §3.
- The modality mapping used by the implementation is Option A: IR = ch 0, WV = ch 1,
  Microwave slot = ch 3 (PMW rain rate), satellite-observation slot = ch 2 (VIS). VIS is a
  satellite observation, **not** an environmental field. No environmental field exists in TCIR.
- Units: all sizes in the project docs are now decimal (1 GB = 10⁹ bytes), with the byte count
  where it matters. Google Drive's "8.04 GB" and "4.14 GB" are binary GiB.
