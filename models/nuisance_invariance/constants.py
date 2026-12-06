# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stable names shared by the nuisance-invariance command-line tools."""

MODEL_ARCHITECTURE = "caeq_fc_5_6_tanh_tanh_0.2_384_2_sigmoid_sigmoid_-1.0"
ARMS = ("clean_erm", "randomized_erm", "counterfactual_invariant")
SUPPORTED_ARMS = (*ARMS, "standard_noisy_erm")
