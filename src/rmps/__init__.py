"""RMPS: reliability-aware multimodal prediction system, implementing Patent.pdf.

Modules:
- config:        configuration; every field is tagged patent / choice / decision / interpretation / data_limitation.
- modalities:    the four present modality inputs and the two absent patent modalities (SST, environmental).
- stages:        the eight core stages (formulas 1-8).
- model:         the stages wired per frame, plus the prediction heads.
- losses:        the six loss terms of L (p12).
- degradation:   controlled degradation, one modality per sample (p12, p15).
- pseudo_labels: reliability pseudo-labels (p12).
- training:      a single loss computation for one batch. No training loop is run anywhere in this package.
- dataset:       read-only NIO TCIR sequences.

Importing this package does not import torch; the submodules do.
"""
