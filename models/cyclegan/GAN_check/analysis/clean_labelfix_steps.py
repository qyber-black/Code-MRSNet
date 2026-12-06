# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the label-corrected GAN_e arm (run_clean_core_labelfix), queued after the 100K stage."""

from models.cyclegan.GAN_check.analysis import run_clean_core_labelfix as labelfix
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """GAN_e_relabel fits and their analysis."""
  return labelfix.steps()
