# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the paired Paste arm (run_clean_core_paired), queued after the axis runs."""

from models.cyclegan.GAN_check.analysis import run_clean_core_paired as paired
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """Paste_pair fits and their analysis."""
  return paired.steps()
