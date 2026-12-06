# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the row-shuffle CycleGAN control (run_clean_core_shuffle), queued after the 100K comparison."""

from models.cyclegan.GAN_check.analysis import run_clean_core_shuffle as shuffle
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """GAN_e_shuffled fits, their analysis and slopes."""
  return shuffle.steps()
