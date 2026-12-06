# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the 1-10 Hz linewidth final run (run_clean_final_lw), queued after the CAEQ checks."""

from models.cyclegan.GAN_check.analysis import run_clean_final_lw as lw
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """Fits, analysis and in vivo; generators and banks are built by the start script."""
  return lw.steps()
