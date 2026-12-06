# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Experimental paired off/on flow components.

This package is intentionally isolated from the existing single-lane flow
pipeline. Nothing under ``flow/paired`` is imported by the current training or
export entry points unless a future experiment wires it in explicitly.
"""

from models.flow.paired.data import PairedBigGABA, PairedDataConfig, PairedSimData
from models.flow.paired.losses import (
    cross_lane_residual_balance_loss,
    paired_difference_consistency_loss,
    paired_keep_loss,
    paired_rectified_flow_matching_loss,
)
from models.flow.paired.models import (
    PairedConditionalRectifiedFlow,
    PairedFlowCondition,
    PairedResidualAutoencoder,
    PairedResidualDecoder,
    PairedStyleEncoder,
    paired_difference,
    sample_paired_rectified_flow,
)

__all__ = [
    "PairedBigGABA",
    "PairedConditionalRectifiedFlow",
    "PairedDataConfig",
    "PairedFlowCondition",
    "PairedResidualAutoencoder",
    "PairedResidualDecoder",
    "PairedSimData",
    "PairedStyleEncoder",
    "cross_lane_residual_balance_loss",
    "paired_difference",
    "paired_difference_consistency_loss",
    "paired_keep_loss",
    "paired_rectified_flow_matching_loss",
    "sample_paired_rectified_flow",
]
