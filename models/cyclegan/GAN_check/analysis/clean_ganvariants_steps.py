# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the three retrained CycleGAN generators (run_clean_core_ganvariants), after the label-fix run."""

from models.cyclegan.GAN_check.analysis import run_clean_core_ganvariants as variants
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """Pilot, generators, banks, FCNN and CAEQ fits, and the analysis."""
  return variants.steps()
