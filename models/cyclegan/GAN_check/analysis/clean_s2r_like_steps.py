# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the sim2real-setup run (run_clean_s2r_like), queued after the CAEQ checks."""

from models.cyclegan.GAN_check.analysis import run_clean_s2r_like as s2r
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """Simulation fits, calibration, augmented fits of passing quantifiers, analysis."""
  return s2r.steps()
