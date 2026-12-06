# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the low-pass overlay run (run_clean_core_overlay_lp)."""

from models.cyclegan.GAN_check.analysis import run_clean_core_overlay_lp as lp
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """Pilot, selection, generators, banks, fits, analysis, slopes, in vivo and the simulation test."""
  return lp.steps()
