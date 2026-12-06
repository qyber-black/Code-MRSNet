# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the CAEQ ON-texture dose (run_clean_core_ondose), queued after the water-band run."""

from models.cyclegan.GAN_check.analysis import run_clean_core_ondose as ondose
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """ON-dose CAEQ fits and their analysis."""
  return ondose.steps()
