# Channel mapping verification

Date: 2026-11-27. Status: **verified.**

This file is referenced by the `channel_names` attribute of `data/processed/cyclone_channel_masks.h5`
("unverified; see docs/CHANNEL_MAPPING_VERIFICATION.md"). That attribute was written on 2026-11-26,
before this verification. The mask file is not rewritten. This document is the current answer.

## 1. Verified mapping

| Index | Name | Content | Patent modality slot used by the implementation | Notes |
|---|---|---|---|---|
| **ch 0** | **IR** (IR1) | Infrared brightness temperature, K | Infrared | Always present except 1 NIO frame |
| **ch 1** | **WV** | Water-vapour brightness temperature, K | Water vapour | Always present except 1 NIO frame |
| **ch 2** | **VIS** | Visible reflectance (satellite observation) | Satellite observation (4th slot) | Needs daylight: unavailable or constant at night. **Not environmental data** |
| **ch 3** | **PMW rain rate** | Passive-microwave-derived rain rate (CMORPH, a PMW + IR blend according to the TCIR paper), mm/h-like | Microwave | Derived product, not raw microwave brightness temperature |

The same order holds for the local `Cyclone_Images.h5` set, the TCIR `ATLN_EPAC_WPAC` and
`CPAC_IO_SH` files, and the derived NIO file `data/processed/nio_tcir/nio_tcir_128.h5`.

**No channel is an environmental field.** TCIR has no SST, shear, moisture or ocean heat content.
The patent's environmental inputs are therefore absent, and the implementation does not
fabricate them (see `PATENT_IMPLEMENTATION_PLAN.md` and `RMPS_IMPLEMENTATION_NOTES.md`).

## 2. Evidence

| # | Evidence | Kind | Result | Source |
|---|---|---|---|---|
| E1 | Index identity: local channel *i* = TCIR channel *i* | Pixel-level, co-located frames (30 pairs, mean exact-pixel fraction of the 4 × 4 reconstruction matrix) | Diagonal 0.983 / 0.986 / 0.968 / 0.998; off-diagonal ≤ 0.025 | `TCIR_LOCAL_PROVENANCE.md` C2 |
| E2 | Full transform reproduced on every local sample | Pixel-level, 10,538 pairs | 98.29% exact pixels, max error 1 grey level (one channel 2); NaN/inf pattern equal in 42,152 / 42,152 channels | `TCIR_LOCAL_PROVENANCE.md` C4, C6 |
| E3 | Distributional match, local vs TCIR IO with the verified full-frame geometry | Quantile–quantile R², disjoint basins | Diagonal 0.995 / 0.998 / 0.863 / 0.999; each local channel's best match is its own index | `TCIR_IO_DATASET_INSPECTION.md` §6.1 |
| E4 | Physical behaviour (TCIR IO) | Statistics | ch 0/1: K-range values, colder ↔ stronger (ρ −0.55 / −0.54); ch 2: mean 0.55 day vs 0.13 night, 72.5% of night frames not ok; ch 3: 58% zeros, more rain ↔ stronger (ρ +0.45) | `TCIR_IO_DATASET_INSPECTION.md` §4 |
| E5 | Names | Documentary | TCIR README and Chen et al. (2018) list the channels as IR1, WV, VIS, PMW in that order | github.com/BoyoChen/TCIR |

What is proven and what is documentary:
- **Proven:** the index correspondence between the local file and TCIR (E1, E2), and the physical
  character of each channel (E4).
- **Documentary:** the names themselves. TCIR stores no channel names. They come from the TCIR
  README and paper (E5) and are consistent with E4.

## 3. Superseded labels

| Where | Old label | Status |
|---|---|---|
| `cyclone-ai/config.yaml` (separate repo, `Downloads\cyclon\cyclone-ai`) | ch 2 "Microwave (MW)", ch 3 "Additional / Environmental (CH3)" | **Corrected 2026-11-27** to IR1 / WV / VIS / PMW rain rate |
| `cyclone-ai` code and README: `data/preprocessing.py` docstring, `utils/visualization.py` `CHANNEL_NAMES`, `utils/degradation.py` "MISSING_MICROWAVE" (zeroes ch 2), `models/modality_encoder.py` (`x_mw = ch 2`), `README.md`, `dashboard/app.py` | Same wrong order | **Not changed** (outside the requested scope). Under the verified order, the "MISSING MICROWAVE" scenario there actually removes VIS. That project should not be cited for channel semantics |
| `cyclone_channel_masks.h5` attribute `channel_names` | "unverified" | Kept as written on 2026-11-26; superseded by this document |
| `DATASET_PROVENANCE_TCIR.md` §4 | "Status: unverified" | Superseded by its 2026-11-27 correction note and by this document |

## 4. Rules that follow

1. Do not call VIS (ch 2) environmental data.
2. Do not call ch 3 raw microwave. "PMW rain rate" or "microwave-derived rain rate" is accurate.
3. VIS missingness is structural (night). It is handled through availability masks, never by
   imputation or zero-filling.
4. Channel availability is taken from `channel_status` / `channel_available`, not from
   `np.isfinite` alone (see the correction in `TCIR_LOCAL_PROVENANCE.md` §3).
