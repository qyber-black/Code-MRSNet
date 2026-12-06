# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scheduler steps of the water-band training candidates (run_clean_core_waterband), queued after the channel runs."""

from models.cyclegan.GAN_check.analysis import run_clean_core_waterband as waterband
from models.cyclegan.GAN_check.analysis.clean_rerun_steps import MARKER, ROOT, accepted  # noqa: F401


def steps():
  """Water-band fits and their analysis."""
  return waterband.steps()
