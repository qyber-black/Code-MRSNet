# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the measured LCModel fit-residual comparator, queued after the axis runs."""

from models.cyclegan.GAN_check.analysis import run_clean_core_residual as residual
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """Residual_outer cells and analysis."""
  return residual.steps()
