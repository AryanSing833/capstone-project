"""The modality inputs of the RMPS model, stated explicitly.

There are four present modalities, one per channel of `nio_tcir_128.h5`. The model has exactly one
encoder per present modality.

The two absent patent modalities (SST, and atmospheric wind / environmental fields; p4) are listed here so that
they are never silently assumed. No tensor, zero placeholder or encoder exists for them. They cannot be passed
to the model.

Channel identities: local channel i = TCIR channel i (TCIR_LOCAL_PROVENANCE C2). Names follow the TCIR README.
How channels 2 and 3 map to the patent's modality names is an open project-owner decision
(FINAL_DATA_PREPARATION_REPORT §1). Until it is made, their ``mapping_status`` is ``unresolved``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Modality:
    key: str
    channel: int | None
    data_description: str
    patent_modality: str
    mapping_status: str  # "consistent" | "unresolved" | "absent"
    evidence: str


MODALITIES: tuple[Modality, ...] = (
    Modality("ir", 0, "TCIR IR1 brightness temperature (K)", "infrared (IR) imagery (p4, p15)", "consistent",
             "TCIR README order; local i = TCIR i (C2)"),
    Modality("wv", 1, "TCIR WV brightness temperature (K)", "water-vapour (WV) imagery (p4, p15)", "consistent",
             "TCIR README order; local i = TCIR i (C2)"),
    Modality("vis", 2, "TCIR VIS reflectance (unavailable or constant at night)",
             "p15 'satellite/environmental observation channel'", "unresolved",
             "VIS is a satellite observation, not an environmental field"),
    Modality("pmw", 3, "TCIR PMW rain rate (passive-microwave + IR blend)", "p4 'microwave observations', p15 'MW'",
             "unresolved", "rain-rate product derived from microwave data, not raw microwave brightness temperature"),
)

ABSENT_MODALITIES: tuple[Modality, ...] = (
    Modality("sst", None, "not in TCIR or the prepared data", "sea-surface temperature (p4)", "absent",
             "no data; never represented by zeros"),
    Modality("env", None, "not in TCIR or the prepared data",
             "atmospheric wind and environmental fields (p4)", "absent",
             "no data; never represented by zeros; physical-consistency terms (p9) are therefore unavailable"),
)

PRESENT_KEYS: tuple[str, ...] = tuple(m.key for m in MODALITIES)
ABSENT_KEYS: tuple[str, ...] = tuple(m.key for m in ABSENT_MODALITIES)
N_MODALITIES = len(MODALITIES)


def check_modality_axis(n: int) -> None:
    if n != N_MODALITIES:
        raise ValueError(f"expected {N_MODALITIES} modalities {PRESENT_KEYS}, got {n}. Absent modalities "
                         f"{list(ABSENT_KEYS)} have no input and must not be padded with zeros.")
