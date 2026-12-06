# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the 1-10 Hz final run, version 2 (run_clean_final_lw_v2): the v3 selected configurations."""

from models.cyclegan.GAN_check.analysis import run_clean_final_lw_v2 as lw2
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """Fits, analysis and in vivo; generators and banks are built by the start script."""
  return lw2.steps()
