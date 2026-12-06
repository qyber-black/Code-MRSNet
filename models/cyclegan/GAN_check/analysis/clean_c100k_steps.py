# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the 100K FCNN Simulation, Paste_e and GAN_e comparison (run_clean_final_c100k)."""

from models.cyclegan.GAN_check.analysis import run_clean_final_c100k as c100k
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """Paste_e_100K and GAN_e_100K fits, their analysis and GABA slopes."""
  return c100k.steps()
