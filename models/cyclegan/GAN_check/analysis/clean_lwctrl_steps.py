# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the row-matched linewidth control (run_clean_core_lwctrl)."""

from models.cyclegan.GAN_check.analysis import run_clean_core_lwctrl as lwctrl
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """Simulation_LW fits, their analysis and GABA slopes."""
  return lwctrl.steps()
